use ccb::calibration::VwapPanelChart;
use ccb::calibration::price_cage_mm_panel::*;

#[derive(Clone, Copy)]
struct Affine;
impl PriceCageMmQuoteEvaluatorV17 for Affine {
    fn validate(
        &self,
        _row: &PriceCageMmRowV17,
        _domain: &[PriceCageMmCoordinateV17],
    ) -> Result<(), PriceCageMmPanelErrorV17> {
        Ok(())
    }
    fn evaluate(
        &self,
        request: &PriceCageMmEvaluationRequestV17<'_>,
        work: &mut PriceCageMmWorkV17,
    ) -> Result<PriceCageMmRowJetV17, PriceCageMmPanelErrorV17> {
        work.charge(0, 1)?;
        let slope = if request.row.id.contains("flat") {
            0.0
        } else {
            1.0
        };
        let native_quote = request.physical_x[0] + slope;
        Ok(PriceCageMmRowJetV17 {
            native_quote,
            quote_derivatives: request
                .columns
                .iter()
                .map(|&j| PriceCageMmTangentV17::Smooth(if j == 0 { slope } else { 0.0 }))
                .collect(),
            dirty_cash: Some(native_quote),
            liquidity_cash: None,
        })
    }
}

fn config() -> PriceCageMmFitConfigV17 {
    PriceCageMmFitConfigV17 {
        coordinates: vec![PriceCageMmCoordinateV17 {
            id: "x".into(),
            initial_x: 0.0,
            physical_bounds: (-10.0, 10.0),
            scale_x: 1.0,
            prior_center_x: 0.0,
            prior_precision: 0.0,
            chart: VwapPanelChart::Identity,
        }],
        huber_delta: None,
        max_iterations: 20,
        max_trials_per_iteration: 8,
        initial_damping: 1e-2,
        gradient_tolerance: 1e-10,
        step_tolerance: 1e-12,
        singular_absolute_tolerance: 1e-12,
        singular_relative_tolerance: 1e-10,
        max_condition: 1e8,
        standardized_quote_tolerance: 1e-8,
        backward_tolerance: 1e-7,
        validate_refinement: false,
        work_limits: PriceCageMmWorkLimitsV17 {
            max_calls: 10_000,
            max_backend_work: 10_000,
            max_total: 20_000,
        },
    }
}

fn row(id: &str, lane: PriceCageMmQuoteLaneV17, target: f64) -> PriceCageMmRowV17 {
    PriceCageMmRowV17 {
        id: id.into(),
        observation_id: "obs".into(),
        lane,
        target,
        scale: 1.0,
        weight: 1.0,
        price_cage: (0.0, 10.0),
        quote_band: None,
        stale: false,
        limit_hit: false,
    }
}

#[test]
fn object_safe_joint_fit_and_permutation_are_deterministic() {
    let evaluator = Affine;
    let rows = vec![
        row("mid", PriceCageMmQuoteLaneV17::Mid, 1.0),
        row("bid", PriceCageMmQuoteLaneV17::Bid, 1.0),
        row("ask", PriceCageMmQuoteLaneV17::Ask, 1.0),
    ];
    let prepared = prepare_price_cage_mm_panel_v17(&rows, &config(), &evaluator).unwrap();
    let mut work = PriceCageMmWorkV17::new(config().work_limits);
    let fit = calibrate_price_cage_mm_panel_v17(&prepared, &mut work).unwrap();
    assert!(fit.converged);
    assert!((fit.physical_fit[0]).abs() < 1e-8);
    let mut reversed = rows.clone();
    reversed.reverse();
    let prepared2 = prepare_price_cage_mm_panel_v17(&reversed, &config(), &evaluator).unwrap();
    let mut work2 = PriceCageMmWorkV17::new(config().work_limits);
    let fit2 = calibrate_price_cage_mm_panel_v17(&prepared2, &mut work2).unwrap();
    assert_eq!(fit.evaluation.objective, fit2.evaluation.objective);
}

#[test]
fn work_budget_is_checked_and_latched() {
    let mut work = PriceCageMmWorkV17::new(PriceCageMmWorkLimitsV17 {
        max_calls: 1,
        max_backend_work: 1,
        max_total: 1,
    });
    assert!(work.charge(1, 0).is_ok());
    assert!(work.charge(1, 0).is_err());
    assert!(work.exhausted());
    assert!(work.charge(0, 0).is_err());
}

#[test]
fn frozen_huber_spectrum_and_pinned_columns_are_gated() {
    let evaluator = Affine;
    let mut cfg = config();
    cfg.coordinates[0].physical_bounds = (0.0, 0.0);
    let rows = vec![row("flat", PriceCageMmQuoteLaneV17::Mid, 0.0)];
    let prepared = prepare_price_cage_mm_panel_v17(&rows, &cfg, &evaluator).unwrap();
    let mut work = PriceCageMmWorkV17::new(cfg.work_limits);
    let fit = calibrate_price_cage_mm_panel_v17(&prepared, &mut work).unwrap();
    let risk = checked_price_cage_mm_quote_risk_v17(
        &prepared,
        &fit,
        &PriceCageMmRiskConfigV17 {
            method: PriceCageMmRiskMethodV17::WeightedProjection,
            standardized_quote_tolerance: 1e-8,
            singular_absolute_tolerance: 1e-12,
            singular_relative_tolerance: 1e-10,
            max_condition: 1e8,
            backward_tolerance: 1e-7,
        },
    )
    .unwrap();
    assert_eq!(
        risk.availability,
        PriceCageMmRiskAvailabilityV17::NoFreeCoordinates
    );
}

#[test]
fn cage_boundary_and_interval_risk_are_reported_without_clipping() {
    let evaluator = Affine;
    let mut cfg = config();
    let mut cage_row = row("mid", PriceCageMmQuoteLaneV17::Mid, 1.0);
    cage_row.price_cage = (1.0, 2.0);
    let prepared = prepare_price_cage_mm_panel_v17(&[cage_row], &cfg, &evaluator).unwrap();
    let mut work = PriceCageMmWorkV17::new(cfg.work_limits);
    let fit = calibrate_price_cage_mm_panel_v17(&prepared, &mut work).unwrap();
    assert_eq!(
        fit.active_quote_cage_sides[0],
        Some(PriceCageMmActiveSideV17::Lower)
    );

    cfg.coordinates[0].initial_x = 0.0;
    let interior = prepare_price_cage_mm_panel_v17(
        &[row("bid", PriceCageMmQuoteLaneV17::Bid, 0.0)],
        &cfg,
        &evaluator,
    )
    .unwrap();
    let mut work = PriceCageMmWorkV17::new(cfg.work_limits);
    let fit = calibrate_price_cage_mm_panel_v17(&interior, &mut work).unwrap();
    let risk = checked_price_cage_mm_quote_risk_v17(
        &interior,
        &fit,
        &PriceCageMmRiskConfigV17 {
            method: PriceCageMmRiskMethodV17::IntervalActiveSet,
            standardized_quote_tolerance: 1e-8,
            singular_absolute_tolerance: 1e-12,
            singular_relative_tolerance: 1e-10,
            max_condition: 1e8,
            backward_tolerance: 1e-7,
        },
    )
    .unwrap();
    assert_eq!(risk.availability, PriceCageMmRiskAvailabilityV17::Available);
    assert!(matches!(
        risk.lane_major[0].value,
        PriceCageMmRiskValueV17::Interval { lower, upper } if lower <= upper
    ));
}

#[test]
fn basis_keeps_price_stages_when_debt_strip_is_unavailable() {
    let evaluator = Affine;
    let rows = [row("mid", PriceCageMmQuoteLaneV17::Mid, 1.0)];
    let cfg = config();
    let prepared = prepare_price_cage_mm_panel_v17(&rows, &cfg, &evaluator).unwrap();
    let mut work = PriceCageMmWorkV17::new(cfg.work_limits);
    let fit = calibrate_price_cage_mm_panel_v17(&prepared, &mut work).unwrap();
    let basis = attribute_price_cage_mm_basis_v17(
        &prepared,
        &fit,
        "mid",
        Some(&PriceCageMmDebtStripV17 {
            times: vec![1.0],
            discounted_promised_cash: vec![0.0],
            bracket: (0.0, 1.0),
            root_tolerance: 1e-10,
        }),
        &mut work,
    )
    .unwrap();
    assert_eq!(basis.stages.len(), 7);
    assert!(matches!(
        basis.spread_basis,
        Some(PriceCageMmSpreadBasisV17::Unavailable { .. })
    ));
}
