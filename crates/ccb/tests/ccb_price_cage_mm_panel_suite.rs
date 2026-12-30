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

fn risk(method: PriceCageMmRiskMethodV17) -> PriceCageMmRiskConfigV17 {
    PriceCageMmRiskConfigV17 {
        method,
        standardized_quote_tolerance: 1e-8,
        singular_absolute_tolerance: 1e-12,
        singular_relative_tolerance: 1e-10,
        max_condition: 1e8,
        backward_tolerance: 1e-10,
    }
}

fn mid(id: &str, target: f64, weight: f64) -> PriceCageMmRowV17 {
    let mut r = row(id, PriceCageMmQuoteLaneV17::Mid, target);
    r.observation_id = id.into();
    r.weight = weight;
    r
}

#[test]
fn public_report_shapes_prices_status_and_derivatives_are_verified_independently() {
    let cfg = config();
    let p = prepare_price_cage_mm_panel_v17(&[mid("a", 1.0, 1.0)], &cfg, &Affine).unwrap();
    let mut work = PriceCageMmWorkV17::new(cfg.work_limits);
    let fit = calibrate_price_cage_mm_panel_v17(&p, &mut work).unwrap();
    let controls = risk(PriceCageMmRiskMethodV17::ExactSquareIft);
    for change in 0..21 {
        let mut bad = fit.clone();
        match change {
            0 => bad.evaluation.rows.clear(),
            1 => bad.evaluation.rows[0].quote_derivatives.clear(),
            2 => bad.evaluation.rows[0].quote_derivatives[0] = PriceCageMmTangentV17::Smooth(42.0),
            3 => bad.evaluation.rows[0].native_quote = 5.0,
            4 => bad.physical_fit.clear(),
            5 => bad.standardized_residuals.clear(),
            6 => bad.active_coordinate_bounds.clear(),
            7 => bad.evaluation.row_ids[0] = "b".into(),
            8 => bad.termination = PriceCageMmTerminationV17::NoDescent,
            9 => bad.model_bands[0].mid = 25.0,
            10 => bad.evaluation.physical_x[0] = 0.1,
            11 => bad.evaluation.standardized_residuals[0] = 0.1,
            12 => bad.evaluation.rows[0].dirty_cash = Some(2.0),
            13 => bad.evaluation.rows[0].liquidity_cash = Some(0.0),
            14 => bad.active_quote_cage_sides.clear(),
            15 => bad.active_band_sides[0] = Some(PriceCageMmActiveSideV17::Upper),
            16 => bad.data_rank = 0,
            17 => bad.robust_effective_singular_values[0] = 25.0,
            18 => bad.robust_effective_condition = None,
            19 => bad.converged = false,
            _ => {
                bad.work = PriceCageMmWorkV17::new(cfg.work_limits);
                bad.evaluation.rows[0].quote_derivatives[0] = PriceCageMmTangentV17::Smooth(42.0);
            }
        }
        assert!(
            checked_price_cage_mm_quote_risk_v17(&p, &bad, &controls).is_err(),
            "risk {change}"
        );
        assert!(
            attribute_price_cage_mm_basis_v17(&p, &bad, "a", None, &mut work).is_err(),
            "basis {change}"
        );
    }
}

#[test]
fn projected_and_frozen_huber_quote_risk_obey_weighted_normal_equations() {
    use PriceCageMmRiskMethodV17::*;
    for (method, mut rows, expected) in [
        (
            WeightedProjection,
            [mid("b", 1.0, 3.0), mid("a", 1.0, 1.0)],
            [0.75, 0.25],
        ),
        (
            FrozenHuberGaussNewton { ridge: 0.0 },
            [mid("a", 0.5, 1.0), mid("b", 1.5, 1.0)],
            [0.5, 0.5],
        ),
        (
            FrozenHuberGaussNewton { ridge: 0.6 },
            [mid("a", 0.5, 1.0), mid("b", 1.5, 1.0)],
            [0.2, 0.2],
        ),
    ] {
        let mut cfg = config();
        cfg.huber_delta = Some(0.1);
        let mut controls = risk(method);
        controls.standardized_quote_tolerance = 1.0;
        for reverse in [false, true] {
            if reverse {
                rows.reverse();
            }
            let p = prepare_price_cage_mm_panel_v17(&rows, &cfg, &Affine).unwrap();
            let fit = calibrate_price_cage_mm_panel_v17(
                &p,
                &mut PriceCageMmWorkV17::new(cfg.work_limits),
            )
            .unwrap();
            let r = checked_price_cage_mm_quote_risk_v17(&p, &fit, &controls).unwrap();
            assert_eq!(r.availability, PriceCageMmRiskAvailabilityV17::Available);
            assert!(r.scaled_backward_residual.unwrap() < 1e-12);
            assert_eq!(r.lane_major.len(), 2);
            for (i, s) in r.lane_major.iter().enumerate() {
                let PriceCageMmRiskValueV17::Point(x) = s.value else {
                    panic!("expected a point")
                };
                assert_eq!(s.row_id, rows[i].id);
                assert!((x - expected[if reverse { 1 - i } else { i }]).abs() < 1e-13);
            }
        }
    }
}

#[test]
fn diagnostic_price_cage_and_residual_do_not_block_exact_information() {
    let mut cfg = config();
    cfg.huber_delta = Some(1.0);
    let mut diagnostic = mid("diagnostic", 3.0, 0.0);
    diagnostic.price_cage = (1.0, 5.0);
    let p =
        prepare_price_cage_mm_panel_v17(&[mid("a", 1.0, 1.0), diagnostic], &cfg, &Affine).unwrap();
    let fit = calibrate_price_cage_mm_panel_v17(&p, &mut PriceCageMmWorkV17::new(cfg.work_limits))
        .unwrap();
    let r = checked_price_cage_mm_quote_risk_v17(
        &p,
        &fit,
        &risk(PriceCageMmRiskMethodV17::ExactSquareIft),
    )
    .unwrap();
    assert_eq!(r.availability, PriceCageMmRiskAvailabilityV17::Available);
    assert_eq!(r.lane_major.len(), 1);
    assert_eq!(r.lane_major[0].row_id, "a");
    assert_eq!(r.lane_major[0].value, PriceCageMmRiskValueV17::Point(1.0));
}

struct Probe {
    seen: std::cell::RefCell<Vec<PriceCageMmFidelityV17>>,
    scale: f64,
    tangent: PriceCageMmTangentV17,
}
impl PriceCageMmQuoteEvaluatorV17 for Probe {
    fn validate(
        &self,
        _: &PriceCageMmRowV17,
        _: &[PriceCageMmCoordinateV17],
    ) -> Result<(), PriceCageMmPanelErrorV17> {
        ql_ad::TapeScope::try_with_active(|t| t.input(2.0));
        Ok(())
    }
    fn evaluate(
        &self,
        req: &PriceCageMmEvaluationRequestV17<'_>,
        work: &mut PriceCageMmWorkV17,
    ) -> Result<PriceCageMmRowJetV17, PriceCageMmPanelErrorV17> {
        ql_ad::TapeScope::try_with_active(|t| t.input(3.0));
        self.seen.borrow_mut().push(req.fidelity);
        let mut jet = Affine.evaluate(req, work)?;
        jet.native_quote *= self.scale;
        jet.dirty_cash = Some(jet.native_quote);
        jet.quote_derivatives.fill(self.tangent.clone());
        Ok(jet)
    }
}

#[test]
fn refined_fidelity_trial_tape_and_configured_work_are_honored() {
    let _guard = ql_ad::TapeScope::guard();
    let before = ql_ad::TapeScope::with_active(|t| t.len());
    let mut cfg = config();
    cfg.validate_refinement = true;
    let mut e = Probe {
        seen: Default::default(),
        scale: 1.0,
        tangent: PriceCageMmTangentV17::Smooth(1.0),
    };
    let rows = [mid("a", 1.0, 1.0)];
    let p = prepare_price_cage_mm_panel_v17(&rows, &cfg, &e).unwrap();
    let mut w = PriceCageMmWorkV17::new(cfg.work_limits);
    calibrate_price_cage_mm_panel_v17(&p, &mut w).unwrap();
    assert_eq!(
        *e.seen.borrow(),
        [PriceCageMmFidelityV17::Fit, PriceCageMmFidelityV17::Refined]
    );
    assert_eq!(w.used(), [2, 2]);
    assert_eq!(ql_ad::TapeScope::with_active(|t| t.len()), before);
    cfg.work_limits.max_calls = 1;
    let p = prepare_price_cage_mm_panel_v17(&rows, &cfg, &e).unwrap();
    let mut w = PriceCageMmWorkV17::new(config().work_limits);
    assert!(matches!(
        calibrate_price_cage_mm_panel_v17(&p, &mut w),
        Err(PriceCageMmPanelErrorV17::WorkLimit)
    ));
    assert_eq!(w.used(), [1, 1]);
    assert!(w.exhausted());
    for tangent in [
        PriceCageMmTangentV17::Smooth(f64::NAN),
        PriceCageMmTangentV17::OneSided {
            left: f64::INFINITY,
            right: 1.0,
        },
    ] {
        e.tangent = tangent;
        let p = prepare_price_cage_mm_panel_v17(&rows, &cfg, &e).unwrap();
        let mut w = PriceCageMmWorkV17::new(config().work_limits);
        assert!(evaluate_price_cage_mm_panel_v17(&p, &[0.0], &mut w).is_err());
        assert_eq!(ql_ad::TapeScope::with_active(|t| t.len()), before);
    }
}

#[test]
fn tiny_price_units_keep_cage_interior_and_absolute_rank_is_enforced() {
    let cfg = config();
    let e = Probe {
        seen: Default::default(),
        scale: 1e-25,
        tangent: PriceCageMmTangentV17::Smooth(1e-25),
    };
    for scale in [1.0, 1e-25] {
        let mut r = mid("a", 1e-25, 1.0);
        r.price_cage = (0.0, 2e-25);
        r.scale = scale;
        let p = prepare_price_cage_mm_panel_v17(&[r], &cfg, &e).unwrap();
        let mut w = PriceCageMmWorkV17::new(cfg.work_limits);
        let f = calibrate_price_cage_mm_panel_v17(&p, &mut w).unwrap();
        assert_eq!(f.active_quote_cage_sides, [None]);
        assert_eq!(f.data_rank, usize::from(scale == 1e-25));
        assert_eq!(f.robust_effective_rank, f.data_rank);
        let strip = PriceCageMmDebtStripV17 {
            times: vec![1.0],
            discounted_promised_cash: vec![1e-25],
            bracket: (0.0, 1.0),
            root_tolerance: 1e-6,
        };
        let basis = attribute_price_cage_mm_basis_v17(&p, &f, "a", Some(&strip), &mut w).unwrap();
        let Some(PriceCageMmSpreadBasisV17::Available { stages, .. }) = basis.spread_basis else {
            panic!("missing endpoint")
        };
        assert_eq!(stages, [0.0; 7]);
    }
}

#[test]
fn tiny_jacobian_preserves_marquardt_diagonal_scaling() {
    let mut cfg = config();
    cfg.initial_damping = 1.0;
    cfg.max_iterations = 1;
    let e = Probe {
        seen: Default::default(),
        scale: 1e-4,
        tangent: PriceCageMmTangentV17::Smooth(1e-4),
    };
    let p = prepare_price_cage_mm_panel_v17(&[mid("a", 1e-3, 1.0)], &cfg, &e).unwrap();
    let f = calibrate_price_cage_mm_panel_v17(&p, &mut PriceCageMmWorkV17::new(cfg.work_limits))
        .unwrap();
    assert!(
        (f.physical_fit[0] - 4.5).abs() < 1e-10,
        "{:?}",
        f.physical_fit
    );
}

#[test]
fn exact_mid_with_large_finite_lane_weights_keeps_zero_loss_and_unit_response() {
    let cfg = config();
    let mut r = mid("mid", 1.0, 1e200);
    r.quote_band = Some(PriceCageMmBandV17 {
        bid: 0.9,
        mid: 1.0,
        ask: 1.1,
        bid_weight: 1.0,
        mid_weight: 1e200,
        ask_weight: 1.0,
    });
    let p = prepare_price_cage_mm_panel_v17(&[r], &cfg, &Affine).unwrap();
    let f = calibrate_price_cage_mm_panel_v17(&p, &mut PriceCageMmWorkV17::new(cfg.work_limits))
        .unwrap();
    assert_eq!(f.objective, 0.0);
    let r = checked_price_cage_mm_quote_risk_v17(
        &p,
        &f,
        &risk(PriceCageMmRiskMethodV17::ExactSquareIft),
    )
    .unwrap();
    let PriceCageMmRiskValueV17::Point(v) = r.lane_major[0].value else {
        panic!("expected a point")
    };
    assert!((v - 1.0).abs() < 1e-14);
}

#[test]
fn charged_work_and_tape_survive_a_backend_error_during_an_lm_trial() {
    struct Fails;
    impl PriceCageMmQuoteEvaluatorV17 for Fails {
        fn validate(
            &self,
            _: &PriceCageMmRowV17,
            _: &[PriceCageMmCoordinateV17],
        ) -> Result<(), PriceCageMmPanelErrorV17> {
            Ok(())
        }
        fn evaluate(
            &self,
            req: &PriceCageMmEvaluationRequestV17<'_>,
            work: &mut PriceCageMmWorkV17,
        ) -> Result<PriceCageMmRowJetV17, PriceCageMmPanelErrorV17> {
            ql_ad::TapeScope::with_active(|t| t.input(3.0));
            let jet = Affine.evaluate(req, work)?;
            if req.physical_x[0] != 0.0 {
                Err(PriceCageMmPanelErrorV17::Unsupported("trial".into()))
            } else {
                Ok(jet)
            }
        }
    }
    let _guard = ql_ad::TapeScope::guard();
    let before = ql_ad::TapeScope::with_active(|t| t.len());
    let cfg = config();
    let p = prepare_price_cage_mm_panel_v17(&[mid("a", 2.0, 1.0)], &cfg, &Fails).unwrap();
    let mut w = PriceCageMmWorkV17::new(cfg.work_limits);
    assert!(matches!(
        calibrate_price_cage_mm_panel_v17(&p, &mut w),
        Err(PriceCageMmPanelErrorV17::Unsupported(_))
    ));
    assert_eq!(w.used(), [2, 2]);
    assert_eq!(ql_ad::TapeScope::with_active(|t| t.len()), before);
}
