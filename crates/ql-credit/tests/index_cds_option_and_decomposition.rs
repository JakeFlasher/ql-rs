use ql_ad::{Dual, Dual2, Real, TapeScope, TapeVar};
use ql_credit::{
    CreditIndexDecompositionMethod, CreditIndexTrade, DatedCds, DatedCdsPricingSpec, DatedIndexCds,
    DatedIndexCdsOption, IndexBasisTarget, IndexCdsConstituent, IndexCdsCoupon, IndexCdsError,
    IndexCdsOptionType, IndexCdsOptionVolModel, IntegralCdsEngine, ProtectionSide,
    SurvivalProbabilityCurve, decompose_credit_index_sensitivities,
};
use ql_curves::{FlatForwardCurve, YieldTermStructure};
use ql_time::{
    BitsetCalendar, BusinessDayConvention, Date, DateGenerationRule, DayCounter, Period, Schedule,
    ScheduleBuilder,
};

fn d(y: i32, m: u8, day: u8) -> Date {
    Date::from_ymd(y, m, day).expect("valid date")
}

fn imm_schedule(start: Date, end: Date) -> Schedule {
    let cal = BitsetCalendar::weekends_only();
    ScheduleBuilder::new(start, end, Period::Months(3), cal.into())
        .convention(BusinessDayConvention::Following)
        .termination_convention(BusinessDayConvention::Unadjusted)
        .rule(DateGenerationRule::TwentiethImm)
        .build()
}

fn flat_credit<T: Real>(ref_date: Date, h: T) -> SurvivalProbabilityCurve<T> {
    SurvivalProbabilityCurve::try_new(ref_date, vec![1.0, 3.0, 5.0, 7.0], vec![h, h, h, h])
        .expect("valid flat survival curve")
}

fn term_credit<T: Real>(
    ref_date: Date,
    pillars: Vec<f64>,
    rates: Vec<T>,
) -> SurvivalProbabilityCurve<T> {
    SurvivalProbabilityCurve::try_new(ref_date, pillars, rates).expect("valid term survival curve")
}

fn single_index(start: Date, end: Date, alpha: f64) -> DatedIndexCds {
    DatedIndexCds::new(
        ProtectionSide::Buyer,
        1_000_000.0,
        0.01,
        start,
        vec![IndexCdsCoupon {
            accrual_start: start,
            accrual_end: end,
            payment_date: end,
            accrual_fraction: alpha,
        }],
        vec![IndexCdsConstituent::new("Solo", 1.0, 0.40, false).unwrap()],
        true,
        true,
    )
    .unwrap()
}

fn make_hetero_basket<T: Real>(
    as_of: Date,
    mat: Date,
    side: ProtectionSide,
    notional: T,
    coupon: T,
    with_default: bool,
) -> (DatedIndexCds<T>, Vec<SurvivalProbabilityCurve<T>>) {
    let cal = BitsetCalendar::weekends_only();
    let sched = imm_schedule(as_of, mat);
    let constituents = vec![
        IndexCdsConstituent::new("NameA", 0.25, T::from_f64(0.40), false).unwrap(),
        IndexCdsConstituent::new("NameB", 0.25, T::from_f64(0.35), false).unwrap(),
        IndexCdsConstituent::new("NameC", 0.20, T::from_f64(0.45), with_default).unwrap(),
        IndexCdsConstituent::new("NameD", 0.15, T::from_f64(0.30), false).unwrap(),
        IndexCdsConstituent::new("NameE", 0.15, T::from_f64(0.50), false).unwrap(),
    ];
    let cds = DatedIndexCds::from_schedule(
        side,
        notional,
        coupon,
        &sched,
        &cal,
        BusinessDayConvention::Following,
        &DayCounter::Act360,
        as_of,
        constituents,
        true,
        true,
    )
    .expect("valid index CDS");
    let curves = vec![
        term_credit(
            as_of,
            vec![1.0, 3.0, 5.0],
            vec![T::from_f64(0.010), T::from_f64(0.014), T::from_f64(0.018)],
        ),
        term_credit(
            as_of,
            vec![1.0, 3.0, 5.0],
            vec![T::from_f64(0.020), T::from_f64(0.024), T::from_f64(0.028)],
        ),
        term_credit(
            as_of,
            vec![1.0, 3.0, 5.0],
            vec![T::from_f64(0.035), T::from_f64(0.040), T::from_f64(0.045)],
        ),
        term_credit(
            as_of,
            vec![1.0, 3.0, 5.0],
            vec![T::from_f64(0.012), T::from_f64(0.016), T::from_f64(0.022)],
        ),
        term_credit(
            as_of,
            vec![1.0, 3.0, 5.0],
            vec![T::from_f64(0.015), T::from_f64(0.019), T::from_f64(0.021)],
        ),
    ];
    (cds, curves)
}

// =============================================================================
// 1. DatedIndexCds Core Valuation, Settled Defaults, Fair Spread & ISDA Parity
// =============================================================================

#[test]
fn index_cds_homogeneous_matches_market_and_single_name_isda_engine() {
    let as_of = d(2025, 3, 20);
    let mat = d(2030, 3, 20);
    let dc = DayCounter::Act365Fixed;
    let cal = BitsetCalendar::null_calendar();
    let sched = ScheduleBuilder::new(as_of, mat, Period::Months(3), cal.clone().into())
        .convention(BusinessDayConvention::Unadjusted)
        .termination_convention(BusinessDayConvention::Unadjusted)
        .rule(DateGenerationRule::Forward)
        .build();
    let disc = FlatForwardCurve::with_day_counter(as_of, 0.038, dc.clone());
    let crv = term_credit(as_of, vec![1.0, 3.0, 5.0], vec![0.015, 0.020, 0.025]);
    let notional = 10_000_000.0;
    let coupon = 0.0100;
    let rec = 0.40;

    // 4-name homogeneous basket vs market curve.
    let constituents: Vec<_> = (0..4)
        .map(|i| IndexCdsConstituent::new(format!("N{i}"), 0.25, rec, false).unwrap())
        .collect();
    let idx = DatedIndexCds::from_schedule(
        ProtectionSide::Buyer,
        notional,
        coupon,
        &sched,
        &cal,
        BusinessDayConvention::Unadjusted,
        &DayCounter::Act360,
        as_of,
        constituents,
        true,
        true,
    )
    .unwrap();
    let curves = vec![crv.clone(); 4];
    let intr = idx.price_intrinsic(as_of, &disc, &curves, &dc).unwrap();
    let mkt = idx.price_market(as_of, &disc, &crv, rec, &dc).unwrap();

    assert!((intr.npv - mkt.npv).abs() < 1e-10);
    assert!((intr.protection_leg_npv - mkt.protection_leg_npv).abs() < 1e-10);
    assert!((intr.premium_leg_npv - mkt.premium_leg_npv).abs() < 1e-10);
    assert!((intr.risky_annuity - mkt.risky_annuity).abs() < 1e-13);
    assert!((intr.fair_spread.unwrap() - mkt.fair_spread.unwrap()).abs() < 1e-14);
    assert!((intr.surviving_notional_factor - 1.0).abs() < 1e-15);

    // Fair spread reprices NPV to 0 and Buyer == -Seller.
    let mut par_idx = idx.clone();
    par_idx.running_coupon = intr.fair_spread.unwrap();
    let par_val = par_idx.price_intrinsic(as_of, &disc, &curves, &dc).unwrap();
    assert!(par_val.npv.abs() < 1e-8);

    let mut seller = idx.clone();
    seller.side = ProtectionSide::Seller;
    let sell_val = seller.price_intrinsic(as_of, &disc, &curves, &dc).unwrap();
    assert!((sell_val.npv + intr.npv).abs() < 1e-10);
    assert!((sell_val.fair_spread.unwrap() - intr.fair_spread.unwrap()).abs() < 1e-14);

    // Single-name M=1 parity with continuous IntegralCdsEngine (1-day step) and exact closed-form integral.
    let single_const = vec![IndexCdsConstituent::new("Single", 1.0, rec, false).unwrap()];
    let single_idx = DatedIndexCds::from_schedule(
        ProtectionSide::Buyer,
        notional,
        coupon,
        &sched,
        &cal,
        BusinessDayConvention::Unadjusted,
        &DayCounter::Act365Fixed,
        as_of,
        single_const,
        true,
        true,
    )
    .unwrap();
    let single_val = single_idx
        .price_intrinsic(as_of, &disc, std::slice::from_ref(&crv), &dc)
        .unwrap();
    let dated_cds = DatedCds::try_new_with_day_counters(
        &sched,
        &cal,
        BusinessDayConvention::Unadjusted,
        as_of,
        as_of,
        as_of,
        false,
        DayCounter::Act365Fixed,
        None,
        None,
    )
    .unwrap();
    let spec = DatedCdsPricingSpec::standard(as_of, ProtectionSide::Buyer, notional, coupon, rec);
    let int_1d = IntegralCdsEngine::new(Period::Days(1))
        .price(&dated_cds, &spec, &disc, &dc, &crv, &dc)
        .unwrap();
    let int_7d = IntegralCdsEngine::new(Period::Days(7))
        .price(&dated_cds, &spec, &disc, &dc, &crv, &dc)
        .unwrap();
    // IntegralCdsEngine uses right-endpoint Riemann stepping (O(dt) bias); 1-day converges linearly to exact continuous integral.
    let err_1d = (single_val.npv - int_1d.npv).abs();
    let err_7d = (single_val.npv - int_7d.npv).abs();
    assert!(err_1d < 50.0, "err_1d={err_1d}");
    assert!(
        err_1d < 0.25 * err_7d,
        "expected linear O(dt) convergence: err_1d={err_1d} err_7d={err_7d}"
    );
    assert!((single_val.fair_spread.unwrap() - int_1d.fair_spread.unwrap()).abs() < 1e-5);

    // Exact closed-form continuous protection leg on flat hazard & flat rate:
    //   N * (1 - R) * (h / (r + h)) * (1 - exp(-(r + h) * T)).
    let flat_h = 0.022;
    let flat_crv = flat_credit(as_of, flat_h);
    let flat_val = single_idx
        .price_intrinsic(as_of, &disc, std::slice::from_ref(&flat_crv), &dc)
        .unwrap();
    let t_mat = dc.year_fraction(as_of, mat, None, None);
    let exact_prot = notional
        * (1.0 - rec)
        * (flat_h / (0.038 + flat_h))
        * (1.0 - (-(0.038 + flat_h) * t_mat).exp());
    assert!((flat_val.protection_leg_npv - exact_prot).abs() < 1e-8);
}

#[test]
fn index_cds_retains_adjacent_hazard_pillars_after_rebasing() {
    let c = Dual2::<1>::from_value;
    let as_of = d(2025, 3, 20);
    let end = as_of.add_days(730);
    let dc = DayCounter::Act365Fixed;
    let discount = FlatForwardCurve::new(as_of, c(0.0));
    let index = DatedIndexCds::new(
        ProtectionSide::Buyer,
        c(1.0),
        c(0.01),
        as_of,
        vec![IndexCdsCoupon {
            accrual_start: as_of,
            accrual_end: end,
            payment_date: end,
            accrual_fraction: 2.0,
        }],
        vec![IndexCdsConstituent::new("Single", 1.0, c(0.4), false).unwrap()],
        true,
        true,
    )
    .unwrap();
    for lag in [0, 365] {
        let reference = as_of.add_days(-lag);
        let left = 1.0 + f64::from(lag) / 365.0;
        let right = left.next_up();
        let curve = term_credit(
            reference,
            vec![left, right, left + 1.0],
            vec![c(0.0), Dual2::variable(1.0, 0) / (right - left), c(0.0)],
        );
        let value = index
            .price_intrinsic(as_of, &discount, &[curve], &dc)
            .unwrap();
        let survival = (-1.0_f64).exp();
        let protection = value.protection_leg_npv;
        assert!((protection.val - 0.6 * (1.0 - survival)).abs() < 1e-15);
        assert!((protection.d1[0] - 0.6 * survival).abs() < 1e-15);
        assert!((protection.d2[0][0] + 0.6 * survival).abs() < 1e-15);
        assert!((value.accrual_on_default_npv.val - 0.01 * (1.0 - survival)).abs() < 1e-15);
    }
}

#[test]
fn index_cds_settled_defaults_reduce_surviving_notional_and_aod_flags_behave_consistently() {
    let as_of = d(2025, 3, 20);
    let mat = d(2030, 3, 20);
    let dc = DayCounter::Act365Fixed;
    let disc = FlatForwardCurve::with_day_counter(as_of, 0.035, dc.clone());
    let (mut cds, curves) =
        make_hetero_basket(as_of, mat, ProtectionSide::Buyer, 10_000_000.0, 0.01, true);

    assert!((cds.surviving_notional_factor() - 0.80).abs() < 1e-15);
    let val = cds.price_intrinsic(as_of, &disc, &curves, &dc).unwrap();
    assert!((val.surviving_notional_factor - 0.80).abs() < 1e-15);
    assert!(val.accrual_on_default_npv > 0.0);

    // Turning off accrual-on-default zeroes AoD and strictly increases fair spread.
    let mut no_aod = cds.clone();
    no_aod.settles_accrual = false;
    let val_no_aod = no_aod.price_intrinsic(as_of, &disc, &curves, &dc).unwrap();
    assert_eq!(val_no_aod.accrual_on_default_npv, 0.0);
    assert!(val_no_aod.fair_spread.unwrap() > val.fair_spread.unwrap());

    // Paying at coupon date instead of default time discounts protection more heavily -> lower protection PV.
    let mut at_end = cds.clone();
    at_end.pays_at_default_time = false;
    let val_end = at_end.price_intrinsic(as_of, &disc, &curves, &dc).unwrap();
    assert!(val_end.protection_leg_npv < val.protection_leg_npv);

    // All constituents defaulted -> 0 surviving notional, 0 NPV, fair_spread == None.
    for c in &mut cds.constituents {
        c.settled_default = true;
    }
    assert_eq!(cds.surviving_notional_factor(), 0.0);
    let dead = cds.price_intrinsic(as_of, &disc, &curves, &dc).unwrap();
    assert_eq!(dead.npv, 0.0);
    assert_eq!(dead.fair_spread, None);
    let err = cds
        .calibrate_basis_to_target(
            as_of,
            &disc,
            &curves,
            &dc,
            IndexBasisTarget::MarketSpread(0.01),
        )
        .unwrap_err();
    assert_eq!(err, IndexCdsError::ZeroSurvivingNotional);
}

// =============================================================================
// 2. Intrinsic-to-Market Basis Calibration + Exact 1D IFT AD (Dual / Dual2 / Tape)
// =============================================================================

#[test]
fn basis_calibration_reprices_market_npv_and_spread_with_exact_survival_power() {
    let as_of = d(2025, 3, 20);
    let mat = d(2030, 3, 20);
    let dc = DayCounter::Act365Fixed;
    let disc = FlatForwardCurve::with_day_counter(as_of, 0.04, dc.clone());
    let (cds, curves) =
        make_hetero_basket(as_of, mat, ProtectionSide::Buyer, 10_000_000.0, 0.01, true);
    let mkt_curve = flat_credit(as_of, 0.025);

    // 1. Calibrate to market index curve NPV.
    let cal_npv = cds
        .calibrate_basis_to_market_curve(as_of, &disc, &curves, &mkt_curve, 0.40, &dc)
        .unwrap();
    let mkt = cal_npv.market_valuation.unwrap();
    assert!(cal_npv.hazard_multiplier > 0.0);
    assert!(cal_npv.calibration_residual.abs() < 1e-12 * 10_000_000.0);
    assert!((cal_npv.adjusted_valuation.npv - mkt.npv).abs() < 1e-7);

    // Verify Q_i^adj(0, t) == Q_i(0, t)^beta to machine precision across all constituents & times.
    let beta = cal_npv.hazard_multiplier;
    for (orig, adj) in curves.iter().zip(&cal_npv.adjusted_curves) {
        for &t in &[0.5, 1.5, 3.0, 5.0] {
            let q_orig = orig.survival_probability(t);
            let q_adj = adj.survival_probability(t);
            assert!(
                (q_adj - q_orig.powf(beta)).abs() < 1e-14,
                "Q_adj={q_adj} vs Q^beta={}",
                q_orig.powf(beta)
            );
        }
    }

    // 2. Calibrate to explicit target market spread.
    let target_spread = 0.0165;
    let cal_spd = cds
        .calibrate_basis_to_target(
            as_of,
            &disc,
            &curves,
            &dc,
            IndexBasisTarget::MarketSpread(target_spread),
        )
        .unwrap();
    assert!(cal_spd.calibration_residual.abs() < 1e-12);
    assert!((cal_spd.adjusted_valuation.fair_spread.unwrap() - target_spread).abs() < 1e-12);

    // 3. When target equals intrinsic fair spread, beta == 1.0 identically.
    let intr_spd = cal_spd.intrinsic_valuation.fair_spread.unwrap();
    let cal_id = cds
        .calibrate_basis_to_target(
            as_of,
            &disc,
            &curves,
            &dc,
            IndexBasisTarget::MarketSpread(intr_spd),
        )
        .unwrap();
    assert!((cal_id.hazard_multiplier - 1.0).abs() < 1e-13);
    assert!(cal_id.basis_spread.abs() < 1e-14);
}

#[test]
fn basis_calibration_exact_ift_ad_dual_dual2_and_tapevar_match_finite_differences() {
    let as_of = d(2025, 3, 20);
    let mat = d(2030, 3, 20);
    let dc = DayCounter::Act365Fixed;

    let eval_f64 = |s_mkt: f64, h0: f64, r_disc: f64| -> (f64, f64) {
        let disc = FlatForwardCurve::with_day_counter(as_of, r_disc, dc.clone());
        let (cds, mut curves) =
            make_hetero_basket(as_of, mat, ProtectionSide::Buyer, 10_000_000.0, 0.01, true);
        curves[0].hazard_rates[1] = h0;
        let cal = cds
            .calibrate_basis_to_target(
                as_of,
                &disc,
                &curves,
                &dc,
                IndexBasisTarget::MarketSpread(s_mkt),
            )
            .unwrap();
        (cal.hazard_multiplier, cal.adjusted_valuation.npv)
    };

    let (s0, h0, r0) = (0.0155, 0.014, 0.04);
    let eps = 1e-6;
    let (b0, npv0) = eval_f64(s0, h0, r0);
    let (bs_p, ns_p) = eval_f64(s0 + eps, h0, r0);
    let (bs_m, ns_m) = eval_f64(s0 - eps, h0, r0);
    let (bh_p, nh_p) = eval_f64(s0, h0 + eps, r0);
    let (bh_m, nh_m) = eval_f64(s0, h0 - eps, r0);
    let (br_p, nr_p) = eval_f64(s0, h0, r0 + eps);
    let (br_m, nr_m) = eval_f64(s0, h0, r0 - eps);
    let (bsh_pp, _) = eval_f64(s0 + eps, h0 + eps, r0);
    let (bsh_pm, _) = eval_f64(s0 + eps, h0 - eps, r0);
    let (bsh_mp, _) = eval_f64(s0 - eps, h0 + eps, r0);
    let (bsh_mm, _) = eval_f64(s0 - eps, h0 - eps, r0);

    let fd_db_ds = (bs_p - bs_m) / (2.0 * eps);
    let fd_db_dh = (bh_p - bh_m) / (2.0 * eps);
    let fd_db_dr = (br_p - br_m) / (2.0 * eps);
    let fd_dn_ds = (ns_p - ns_m) / (2.0 * eps);
    let fd_dn_dh = (nh_p - nh_m) / (2.0 * eps);
    let fd_dn_dr = (nr_p - nr_m) / (2.0 * eps);
    let fd_d2b_ds2 = (bs_p - 2.0 * b0 + bs_m) / (eps * eps);
    let fd_d2b_dh2 = (bh_p - 2.0 * b0 + bh_m) / (eps * eps);
    let fd_d2b_dsdh = (bsh_pp - bsh_pm - bsh_mp + bsh_mm) / (4.0 * eps * eps);

    // 1. Forward-mode Dual<3>
    let s_d = Dual::<3>::variable(s0, 0);
    let h_d = Dual::<3>::variable(h0, 1);
    let r_d = Dual::<3>::variable(r0, 2);
    let disc_d = FlatForwardCurve::with_day_counter(as_of, r_d, dc.clone());
    let (cds_d, mut curves_d) = make_hetero_basket(
        as_of,
        mat,
        ProtectionSide::Buyer,
        Dual::<3>::from_f64(10_000_000.0),
        Dual::<3>::from_f64(0.01),
        true,
    );
    curves_d[0].hazard_rates[1] = h_d;
    let cal_d = cds_d
        .calibrate_basis_to_target(
            as_of,
            &disc_d,
            &curves_d,
            &dc,
            IndexBasisTarget::MarketSpread(s_d),
        )
        .unwrap();
    assert!((cal_d.hazard_multiplier.val - b0).abs() < 1e-13);
    assert!((cal_d.hazard_multiplier.d[0] - fd_db_ds).abs() / fd_db_ds.abs() < 1e-6);
    assert!((cal_d.hazard_multiplier.d[1] - fd_db_dh).abs() / fd_db_dh.abs() < 1e-6);
    assert!((cal_d.hazard_multiplier.d[2] - fd_db_dr).abs() / fd_db_dr.abs().max(1e-6) < 1e-5);
    assert!((cal_d.adjusted_valuation.npv.d[0] - fd_dn_ds).abs() / fd_dn_ds.abs() < 1e-6);
    assert!((cal_d.adjusted_valuation.npv.d[1] - fd_dn_dh).abs() / fd_dn_dh.abs().max(1.0) < 1e-5);
    assert!((cal_d.adjusted_valuation.npv.d[2] - fd_dn_dr).abs() / fd_dn_dr.abs().max(1.0) < 1e-5);

    // 2. Second-order Dual2<2> (exact Hessian including mixed partial d^2 beta / (ds dh)!)
    let s_d2 = Dual2::<2>::variable(s0, 0);
    let h_d2 = Dual2::<2>::variable(h0, 1);
    let disc_d2 = FlatForwardCurve::with_day_counter(as_of, Dual2::<2>::from_f64(r0), dc.clone());
    let (cds_d2, mut curves_d2) = make_hetero_basket(
        as_of,
        mat,
        ProtectionSide::Buyer,
        Dual2::<2>::from_f64(10_000_000.0),
        Dual2::<2>::from_f64(0.01),
        true,
    );
    curves_d2[0].hazard_rates[1] = h_d2;
    let cal_d2 = cds_d2
        .calibrate_basis_to_target(
            as_of,
            &disc_d2,
            &curves_d2,
            &dc,
            IndexBasisTarget::MarketSpread(s_d2),
        )
        .unwrap();
    let b_d2 = cal_d2.hazard_multiplier;
    assert!((b_d2.d1[0] - fd_db_ds).abs() / fd_db_ds.abs() < 1e-6);
    assert!((b_d2.d1[1] - fd_db_dh).abs() / fd_db_dh.abs() < 1e-6);
    assert!(
        (b_d2.d2[0][0] - fd_d2b_ds2).abs() / fd_d2b_ds2.abs().max(1.0) < 1e-4,
        "d2b/ds2 ad={} fd={}",
        b_d2.d2[0][0],
        fd_d2b_ds2
    );
    assert!(
        (b_d2.d2[1][1] - fd_d2b_dh2).abs() / fd_d2b_dh2.abs().max(1.0) < 1e-4,
        "d2b/dh2 ad={} fd={}",
        b_d2.d2[1][1],
        fd_d2b_dh2
    );
    assert!(
        (b_d2.d2[0][1] - fd_d2b_dsdh).abs() / fd_d2b_dsdh.abs().max(1.0) < 1e-4,
        "d2b/dsdh ad={} fd={}",
        b_d2.d2[0][1],
        fd_d2b_dsdh
    );

    // 3. Reverse-mode TapeVar + rollback_on_err hygiene + tape.clear()
    let guard = TapeScope::guard_with_capacity(65_536);
    let (s_t, h_t, r_t) = TapeScope::with_active(|t| (t.input(s0), t.input(h0), t.input(r0)));
    let disc_t = FlatForwardCurve::with_day_counter(as_of, r_t, dc.clone());
    let (cds_t, mut curves_t) = make_hetero_basket(
        as_of,
        mat,
        ProtectionSide::Buyer,
        TapeVar::from_f64(10_000_000.0),
        TapeVar::from_f64(0.01),
        true,
    );
    curves_t[0].hazard_rates[1] = h_t;

    // Trigger an error and verify TapeScope::rollback_on_err keeps tape len unchanged.
    let len_before_err = TapeScope::with_active(|t| t.len());
    let bad = cds_t.calibrate_basis_to_target(
        as_of,
        &disc_t,
        &curves_t,
        &dc,
        IndexBasisTarget::MarketSpread(TapeVar::from_f64(-0.01)),
    );
    assert!(bad.is_err());
    let len_after_err = TapeScope::with_active(|t| t.len());
    assert_eq!(len_before_err, len_after_err);

    let cal_t = cds_t
        .calibrate_basis_to_target(
            as_of,
            &disc_t,
            &curves_t,
            &dc,
            IndexBasisTarget::MarketSpread(s_t),
        )
        .unwrap();
    let adj_b = TapeScope::gradient_from(cal_t.hazard_multiplier);
    assert!((adj_b.gradient(s_t) - fd_db_ds).abs() / fd_db_ds.abs() < 1e-6);
    assert!((adj_b.gradient(h_t) - fd_db_dh).abs() / fd_db_dh.abs() < 1e-6);
    assert!((adj_b.gradient(r_t) - fd_db_dr).abs() / fd_db_dr.abs().max(1e-6) < 1e-5);

    let adj_n = TapeScope::gradient_from(cal_t.adjusted_valuation.npv);
    assert!((cal_t.adjusted_valuation.npv.val - npv0).abs() < 1e-8);
    assert!((adj_n.gradient(s_t) - fd_dn_ds).abs() / fd_dn_ds.abs() < 1e-6);
    assert!((adj_n.gradient(h_t) - fd_dn_dh).abs() / fd_dn_dh.abs().max(1.0) < 1e-5);
    assert!((adj_n.gradient(r_t) - fd_dn_dr).abs() / fd_dn_dr.abs().max(1.0) < 1e-5);

    if let Some(mut tape) = guard.stop() {
        tape.clear();
    }
}

// =============================================================================
// 3. DatedIndexCdsOption: FEP, Payer-Receiver Parity, Implied Vol + IFT AD
// =============================================================================

#[test]
fn index_cds_option_fep_exact_formula_and_payer_receiver_parity() {
    let as_of = d(2025, 3, 20);
    let expiry = d(2025, 9, 20);
    let mat = d(2030, 3, 20);
    let dc = DayCounter::Act365Fixed;
    let disc = FlatForwardCurve::with_day_counter(as_of, 0.042, dc.clone());
    let (cds, curves) =
        make_hetero_basket(as_of, mat, ProtectionSide::Buyer, 25_000_000.0, 0.01, true);

    // Independent manual FEP calculation: P(0, T_e) * sum_{i not in D} w_i (1 - R_i) (1 - Q_i(0, T_e)).
    let t_e = dc.year_fraction(as_of, expiry, None, None);
    let p_te = disc.discount_factor(t_e);
    let expected_unit_fep: f64 = p_te
        * cds
            .constituents
            .iter()
            .zip(&curves)
            .filter(|(c, _)| !c.settled_default)
            .map(|(c, crv)| {
                c.weight * (1.0 - c.recovery_rate) * (1.0 - crv.survival_probability(t_e))
            })
            .sum::<f64>();

    for &include_fep in &[true, false] {
        for &model in &[
            IndexCdsOptionVolModel::BlackLognormal,
            IndexCdsOptionVolModel::BachelierNormal,
        ] {
            let vol = if model == IndexCdsOptionVolModel::BlackLognormal {
                0.42
            } else {
                0.0045
            };
            for &strike in &[0.0080, 0.0130, 0.0190] {
                let payer = DatedIndexCdsOption::new(
                    IndexCdsOptionType::Payer,
                    expiry,
                    strike,
                    cds.clone(),
                    include_fep,
                )
                .unwrap();
                let rec = DatedIndexCdsOption::new(
                    IndexCdsOptionType::Receiver,
                    expiry,
                    strike,
                    cds.clone(),
                    include_fep,
                )
                .unwrap();

                let vp = payer.price(as_of, &disc, &curves, vol, model, &dc).unwrap();
                let vr = rec.price(as_of, &disc, &curves, vol, model, &dc).unwrap();

                if include_fep {
                    assert!((vp.unit_fep - expected_unit_fep).abs() < 1e-14);
                    assert!(
                        (vp.fep_adjusted_forward_spread
                            - (vp.forward_spread + vp.fep_pv / vp.forward_rpv01))
                            .abs()
                            < 1e-14
                    );
                } else {
                    assert_eq!(vp.unit_fep, 0.0);
                    assert!((vp.fep_adjusted_forward_spread - vp.forward_spread).abs() < 1e-15);
                }

                // Exact payer-receiver parity: V_payer(K) - V_rec(K) == RPV01(0; T_e, T_m) * (S_fwd^FEP - K).
                let parity_rhs = vp.forward_rpv01 * (vp.fep_adjusted_forward_spread - strike);
                assert!(
                    ((vp.npv - vr.npv) - parity_rhs).abs() < 1e-9,
                    "parity failed: lhs={} rhs={}",
                    vp.npv - vr.npv,
                    parity_rhs
                );
                assert!((vp.vega - vr.vega).abs() < 1e-9);
            }
        }
    }

    // Zero-vol intrinsic limit & T_e == 0 limit.
    let payer_itm =
        DatedIndexCdsOption::new(IndexCdsOptionType::Payer, expiry, 0.007, cds.clone(), true)
            .unwrap();
    let v0 = payer_itm
        .price(
            as_of,
            &disc,
            &curves,
            0.0,
            IndexCdsOptionVolModel::BlackLognormal,
            &dc,
        )
        .unwrap();
    assert!((v0.npv - v0.forward_rpv01 * (v0.fep_adjusted_forward_spread - 0.007)).abs() < 1e-10);

    let at_exp =
        DatedIndexCdsOption::new(IndexCdsOptionType::Payer, as_of, 0.007, cds, true).unwrap();
    let ve = at_exp
        .price(
            as_of,
            &disc,
            &curves,
            0.40,
            IndexCdsOptionVolModel::BlackLognormal,
            &dc,
        )
        .unwrap();
    assert_eq!(ve.unit_fep, 0.0);
    assert!((ve.npv - ve.forward_rpv01 * (ve.forward_spread - 0.007)).abs() < 1e-10);
}

#[test]
fn index_cds_option_implied_vol_roundtrip_bounds_and_exact_ift_ad() {
    let as_of = d(2025, 3, 20);
    let expiry = d(2025, 9, 20);
    let mat = d(2030, 3, 20);
    let dc = DayCounter::Act365Fixed;
    let disc = FlatForwardCurve::with_day_counter(as_of, 0.04, dc.clone());
    let (cds, curves) =
        make_hetero_basket(as_of, mat, ProtectionSide::Buyer, 10_000_000.0, 0.01, false);

    // Round-trip both Black & Bachelier across Payer & Receiver, and check arbitrage rejection.
    for &(model, true_vol) in &[
        (IndexCdsOptionVolModel::BlackLognormal, 0.45),
        (IndexCdsOptionVolModel::BachelierNormal, 0.0052),
    ] {
        for &opt_type in &[IndexCdsOptionType::Payer, IndexCdsOptionType::Receiver] {
            let opt =
                DatedIndexCdsOption::new(opt_type, expiry, 0.0125, cds.clone(), true).unwrap();
            let val = opt
                .price(as_of, &disc, &curves, true_vol, model, &dc)
                .unwrap();
            let iv = opt
                .implied_volatility(as_of, &disc, &curves, val.npv, model, &dc)
                .unwrap();
            assert!((iv - true_vol).abs() < 1e-12, "iv={iv} vs {true_vol}");

            // Below intrinsic -> ArbitrageViolation.
            let bad_low = opt.implied_volatility(as_of, &disc, &curves, 0.0, model, &dc);
            assert!(matches!(bad_low, Err(IndexCdsError::ArbitrageViolation(_))));
        }
    }

    // Exact Dual / Dual2 / TapeVar AD of implied volatility wrt target_npv and strike_spread.
    let model = IndexCdsOptionVolModel::BlackLognormal;
    let k0 = 0.0130;
    let opt0 =
        DatedIndexCdsOption::new(IndexCdsOptionType::Payer, expiry, k0, cds.clone(), true).unwrap();
    let v_true = 0.42;
    let p0 = opt0
        .price(as_of, &disc, &curves, v_true, model, &dc)
        .unwrap()
        .npv;

    let iv_f64 = |p: f64, k: f64| -> f64 {
        let o = DatedIndexCdsOption::new(IndexCdsOptionType::Payer, expiry, k, cds.clone(), true)
            .unwrap();
        o.implied_volatility(as_of, &disc, &curves, p, model, &dc)
            .unwrap()
    };
    let (ep, ek) = (1e-1, 1e-6);
    let fd_p = (iv_f64(p0 + ep, k0) - iv_f64(p0 - ep, k0)) / (2.0 * ep);
    let fd_k = (iv_f64(p0, k0 + ek) - iv_f64(p0, k0 - ek)) / (2.0 * ek);
    let fd_pp = (iv_f64(p0 + ep, k0) - 2.0 * v_true + iv_f64(p0 - ep, k0)) / (ep * ep);
    let fd_kk = (iv_f64(p0, k0 + ek) - 2.0 * v_true + iv_f64(p0, k0 - ek)) / (ek * ek);

    // Dual2<2>
    let p_d2 = Dual2::<2>::variable(p0, 0);
    let k_d2 = Dual2::<2>::variable(k0, 1);
    let disc_d2 = FlatForwardCurve::with_day_counter(as_of, Dual2::<2>::from_f64(0.04), dc.clone());
    let (cds_d2, curves_d2) = make_hetero_basket(
        as_of,
        mat,
        ProtectionSide::Buyer,
        Dual2::<2>::from_f64(10_000_000.0),
        Dual2::<2>::from_f64(0.01),
        false,
    );
    let opt_d2 =
        DatedIndexCdsOption::new(IndexCdsOptionType::Payer, expiry, k_d2, cds_d2, true).unwrap();
    let iv_d2 = opt_d2
        .implied_volatility(as_of, &disc_d2, &curves_d2, p_d2, model, &dc)
        .unwrap();
    assert!((iv_d2.val - v_true).abs() < 1e-12);
    assert!((iv_d2.d1[0] - fd_p).abs() / fd_p.abs() < 1e-6);
    assert!((iv_d2.d1[1] - fd_k).abs() / fd_k.abs() < 1e-6);
    assert!((iv_d2.d2[0][0] - fd_pp).abs() / fd_pp.abs().max(1e-8) < 1e-3);
    assert!((iv_d2.d2[1][1] - fd_kk).abs() / fd_kk.abs().max(1.0) < 1e-3);

    // TapeVar with tape.clear()
    let guard = TapeScope::guard_with_capacity(65_536);
    let (p_t, k_t) = TapeScope::with_active(|t| (t.input(p0), t.input(k0)));
    let disc_t = FlatForwardCurve::with_day_counter(as_of, TapeVar::from_f64(0.04), dc.clone());
    let (cds_t, curves_t) = make_hetero_basket(
        as_of,
        mat,
        ProtectionSide::Buyer,
        TapeVar::from_f64(10_000_000.0),
        TapeVar::from_f64(0.01),
        false,
    );
    let opt_t =
        DatedIndexCdsOption::new(IndexCdsOptionType::Payer, expiry, k_t, cds_t, true).unwrap();
    let iv_t = opt_t
        .implied_volatility(as_of, &disc_t, &curves_t, p_t, model, &dc)
        .unwrap();
    let adj = TapeScope::gradient_from(iv_t);
    assert!((adj.gradient(p_t) - fd_p).abs() / fd_p.abs() < 1e-6);
    assert!((adj.gradient(k_t) - fd_k).abs() / fd_k.abs() < 1e-6);
    if let Some(mut tape) = guard.stop() {
        tape.clear();
    }
}

// =============================================================================
// 4. Credit Index CS01 & Jump-to-Default (JTD) Sensitivity Decomposition
// =============================================================================

#[test]
fn decompose_index_cds_and_option_cs01_conservation_pillar_accuracy_and_jtd() {
    let as_of = d(2025, 3, 20);
    let expiry = d(2025, 9, 20);
    let mat = d(2030, 3, 20);
    let dc = DayCounter::Act365Fixed;
    let disc = FlatForwardCurve::with_day_counter(as_of, 0.04, dc.clone());
    let (cds, curves) =
        make_hetero_basket(as_of, mat, ProtectionSide::Buyer, 10_000_000.0, 0.01, true);
    let mkt_curve = term_credit(as_of, vec![1.0, 3.0, 5.0], vec![0.016, 0.020, 0.024]);

    // 1. ExactConstituentAd for IndexCds: exact pillar CS01s match FD bumps & exact JTD conservation.
    let decomp = decompose_credit_index_sensitivities(
        CreditIndexTrade::IndexCds(&cds),
        as_of,
        &disc,
        &curves,
        None,
        CreditIndexDecompositionMethod::ExactConstituentAd,
        &dc,
    )
    .unwrap();
    assert!(decomp.cs01_conservation_error < 1e-12);
    assert_eq!(decomp.constituents[2].total_cs01, 0.0);
    assert_eq!(decomp.constituents[2].jump_to_default, 0.0);

    let eps = 1e-6;
    for (i, c) in cds.constituents.iter().enumerate() {
        if c.settled_default {
            continue;
        }
        for (p, &ad_cs01) in decomp.constituents[i].pillar_cs01.iter().enumerate() {
            let mut up = curves.clone();
            let mut dn = curves.clone();
            up[i].hazard_rates[p] += eps;
            dn[i].hazard_rates[p] -= eps;
            let v_up = cds.price_intrinsic(as_of, &disc, &up, &dc).unwrap().npv;
            let v_dn = cds.price_intrinsic(as_of, &disc, &dn, &dc).unwrap().npv;
            let fd_cs01 = 1e-4 * (v_up - v_dn) / (2.0 * eps);
            assert!(
                (ad_cs01 - fd_cs01).abs() < 1e-5,
                "CDS pillar ({i},{p}) ad={ad_cs01} fd={fd_cs01}"
            );
        }
    }

    // Exact CDS JTD sum identity: sum_i JTD_i == N * sum_{i not in D} w_i (1 - R_i) - V_index.
    let expected_total_jtd = cds.notional
        * cds
            .constituents
            .iter()
            .filter(|c| !c.settled_default)
            .map(|c| c.weight * (1.0 - c.recovery_rate))
            .sum::<f64>()
        - decomp.trade_npv;
    assert!((decomp.total_jump_to_default - expected_total_jtd).abs() < 1e-6);

    // 2. ORE allocation methods with market index curve: exact CS01 conservation & sum(weights) == 1.
    for &method in &[
        CreditIndexDecompositionMethod::NotionalWeighted,
        CreditIndexDecompositionMethod::LossWeighted,
        CreditIndexDecompositionMethod::DeltaWeighted,
    ] {
        let d_mkt = decompose_credit_index_sensitivities(
            CreditIndexTrade::IndexCds(&cds),
            as_of,
            &disc,
            &curves,
            Some((&mkt_curve, 0.40)),
            method,
            &dc,
        )
        .unwrap();
        assert!(d_mkt.cs01_conservation_error < 1e-11);
        let w_sum: f64 = d_mkt
            .constituents
            .iter()
            .map(|c| c.decomposition_weight)
            .sum();
        assert!((w_sum - 1.0).abs() < 1e-14);
        assert_eq!(d_mkt.constituents[2].decomposition_weight, 0.0);
        assert_eq!(d_mkt.constituents[2].total_cs01, 0.0);
    }

    // 3. Index CDS Option (Payer & Receiver) CS01 pillar accuracy + JTD signs.
    let payer_opt =
        DatedIndexCdsOption::new(IndexCdsOptionType::Payer, expiry, 0.0135, cds.clone(), true)
            .unwrap();
    let rec_opt = DatedIndexCdsOption::new(
        IndexCdsOptionType::Receiver,
        expiry,
        0.0135,
        cds.clone(),
        true,
    )
    .unwrap();

    let d_pay = decompose_credit_index_sensitivities(
        CreditIndexTrade::IndexCdsOption {
            option: &payer_opt,
            volatility: 0.40,
            vol_model: IndexCdsOptionVolModel::BlackLognormal,
        },
        as_of,
        &disc,
        &curves,
        None,
        CreditIndexDecompositionMethod::ExactConstituentAd,
        &dc,
    )
    .unwrap();
    let d_rec = decompose_credit_index_sensitivities(
        CreditIndexTrade::IndexCdsOption {
            option: &rec_opt,
            volatility: 0.40,
            vol_model: IndexCdsOptionVolModel::BlackLognormal,
        },
        as_of,
        &disc,
        &curves,
        None,
        CreditIndexDecompositionMethod::ExactConstituentAd,
        &dc,
    )
    .unwrap();
    assert!(d_pay.cs01_conservation_error < 1e-11);
    assert!(d_rec.cs01_conservation_error < 1e-11);

    // Check option pillar CS01s against FD on NameA & NameB.
    for i in [0usize, 1usize] {
        for (p, &ad_cs01) in d_pay.constituents[i].pillar_cs01.iter().enumerate() {
            let mut up = curves.clone();
            let mut dn = curves.clone();
            up[i].hazard_rates[p] += eps;
            dn[i].hazard_rates[p] -= eps;
            let v_up = payer_opt
                .price(
                    as_of,
                    &disc,
                    &up,
                    0.40,
                    IndexCdsOptionVolModel::BlackLognormal,
                    &dc,
                )
                .unwrap()
                .npv;
            let v_dn = payer_opt
                .price(
                    as_of,
                    &disc,
                    &dn,
                    0.40,
                    IndexCdsOptionVolModel::BlackLognormal,
                    &dc,
                )
                .unwrap()
                .npv;
            let fd_cs01 = 1e-4 * (v_up - v_dn) / (2.0 * eps);
            assert!(
                (ad_cs01 - fd_cs01).abs() < 1e-4,
                "Option pillar ({i},{p}) ad={ad_cs01} fd={fd_cs01}"
            );
        }
        // Payer option gains on default (FEP + spread widening), receiver loses.
        assert!(d_pay.constituents[i].jump_to_default > 0.0);
        assert!(d_rec.constituents[i].jump_to_default < 0.0);
    }

    // Single-surviving-name option JTD edge case (does not panic or divide by zero).
    let single_cds = single_index(as_of, mat, 5.0);
    let solo_opt =
        DatedIndexCdsOption::new(IndexCdsOptionType::Payer, expiry, 0.012, single_cds, true)
            .unwrap()
            .with_realized_fep(0.05)
            .unwrap();
    let solo_decomp = decompose_credit_index_sensitivities(
        CreditIndexTrade::IndexCdsOption {
            option: &solo_opt,
            volatility: 0.004,
            vol_model: IndexCdsOptionVolModel::BachelierNormal,
        },
        as_of,
        &disc,
        &curves[..1],
        None,
        CreditIndexDecompositionMethod::ExactConstituentAd,
        &dc,
    )
    .unwrap();
    let expected_solo_post = 1_000_000.0
        * disc.discount_factor(dc.year_fraction(as_of, expiry, None, None))
        * (0.05 + 0.60);
    assert!(
        (solo_decomp.constituents[0].jump_to_default
            - (expected_solo_post - solo_decomp.trade_npv))
            .abs()
            < 1e-8
    );

    // Mid-coupon IndexCds JTD includes accrued-on-default deduction for Protection Buyer.
    let mid_as_of = d(2025, 2, 15);
    let mid_disc = FlatForwardCurve::with_day_counter(mid_as_of, 0.03, dc.clone());
    let mid_curves: Vec<_> = [0.012, 0.018]
        .into_iter()
        .map(|h| SurvivalProbabilityCurve::new(mid_as_of, vec![1.0, 5.0], vec![h, h]))
        .collect();
    let mid_cds = DatedIndexCds::new(
        ProtectionSide::Buyer,
        1_000_000.0,
        0.0500,
        d(2025, 1, 2),
        vec![IndexCdsCoupon {
            accrual_start: d(2025, 1, 2),
            accrual_end: d(2025, 4, 2),
            payment_date: d(2025, 4, 2),
            accrual_fraction: 0.25,
        }],
        vec![
            IndexCdsConstituent::new("N1", 0.5, 0.40, false).unwrap(),
            IndexCdsConstituent::new("N2", 0.5, 0.40, false).unwrap(),
        ],
        true,
        true,
    )
    .unwrap();
    let mid_dec = decompose_credit_index_sensitivities(
        CreditIndexTrade::IndexCds(&mid_cds),
        mid_as_of,
        &mid_disc,
        &mid_curves,
        None,
        CreditIndexDecompositionMethod::ExactConstituentAd,
        &dc,
    )
    .unwrap();
    let t_s = -dc.year_fraction(d(2025, 1, 2), mid_as_of, None, None);
    let t_e = dc.year_fraction(mid_as_of, d(2025, 4, 2), None, None);
    let aod = 0.25 * (-t_s) / (t_e - t_s);
    let expected_post_0 = 1_000_000.0 * 0.5 * (0.60 - 0.0500 * aod);
    let mut solo = mid_cds.clone();
    solo.constituents.truncate(1);
    let solo_0 = solo
        .price_intrinsic(mid_as_of, &mid_disc, &mid_curves[..1], &dc)
        .unwrap()
        .npv;
    assert!((mid_dec.constituents[0].jump_to_default + solo_0 - expected_post_0).abs() < 1e-8);
    let tot_post_expected = 1_000_000.0 * (0.60 - 0.0500 * aod);
    assert!(
        (mid_dec.total_jump_to_default - (tot_post_expected - mid_dec.trade_npv)).abs() < 1e-8
            && expected_post_0 < 300_000.0
    );
}

#[test]
fn delayed_index_coupon_is_fixed_on_accrual_end_and_settled_on_payment() {
    let start = d(2025, 1, 2);
    let end = start.add_days(365);
    let pay = end.add_days(3);
    let dc = DayCounter::Act365Fixed;
    let discount = FlatForwardCurve::new(start, 0.03);
    let crv = term_credit(start, vec![1.0, 2.0], vec![0.0, 1.0]);
    let mut cds = single_index(start, end, 1.0);
    cds.coupons[0].payment_date = pay;
    for as_of in [start, end, end.add_days(1), pay] {
        let expected = if as_of < pay {
            10_000.0 * (-0.03 * dc.year_fraction(as_of, pay, None, None)).exp()
        } else {
            0.0
        };
        let curves = std::slice::from_ref(&crv);
        let market = cds.price_market(as_of, &discount, &crv, 0.4, &dc).unwrap();
        let intr = cds.price_intrinsic(as_of, &discount, curves, &dc).unwrap();
        assert_eq!(market, intr);
        assert!((intr.npv + expected).abs() < 1e-9);
        if as_of >= end {
            let risk = decompose_credit_index_sensitivities(
                CreditIndexTrade::IndexCds(&cds),
                as_of,
                &discount,
                curves,
                Some((&crv, 0.4)),
                CreditIndexDecompositionMethod::LossWeighted,
                &dc,
            )
            .unwrap();
            assert_eq!(risk.total_index_cs01, 0.0);
            assert_eq!(risk.total_jump_to_default, 0.0);
        }
    }

    // A forward entered at expiry does not pick up a coupon already earned by the old holder.
    let next = single_index(end, end.add_days(365), 1.0);
    cds.coupons.extend_from_slice(&next.coupons);
    let price = |underlying| {
        DatedIndexCdsOption::new(IndexCdsOptionType::Payer, end, 0.01, underlying, false)
            .unwrap()
            .price(
                start,
                &discount,
                std::slice::from_ref(&crv),
                0.0,
                IndexCdsOptionVolModel::BachelierNormal,
                &dc,
            )
            .unwrap()
    };
    assert_eq!(price(cds), price(next));
}

#[test]
fn market_jump_uses_the_reported_pre_default_mark() {
    let start = d(2025, 1, 3);
    let cds = single_index(start, start.add_days(730), 2.0);
    let market = flat_credit(start, 0.1);
    let curves = [flat_credit(start, 0.02)];
    let disc = FlatForwardCurve::new(start, 0.0);
    let option = DatedIndexCdsOption::new(
        IndexCdsOptionType::Payer,
        start.add_days(365),
        0.01,
        cds.clone(),
        false,
    )
    .unwrap();
    for method in [
        CreditIndexDecompositionMethod::NotionalWeighted,
        CreditIndexDecompositionMethod::LossWeighted,
        CreditIndexDecompositionMethod::DeltaWeighted,
    ] {
        let post = |trade| {
            let r = decompose_credit_index_sensitivities(
                trade,
                start,
                &disc,
                &curves,
                Some((&market, 0.4)),
                method,
                &DayCounter::Act365Fixed,
            )
            .unwrap();
            r.trade_npv + r.total_jump_to_default
        };
        assert!((post(CreditIndexTrade::IndexCds(&cds)) - 600_000.0).abs() < 1e-9);
        assert!(
            post(CreditIndexTrade::IndexCdsOption {
                option: &option,
                volatility: 0.0,
                vol_model: IndexCdsOptionVolModel::BachelierNormal
            })
            .abs()
                < 1e-9
        );
    }
}

#[test]
fn index_reports_revalidate_public_terms_and_keep_the_cs01_scale() {
    let start = d(2025, 1, 3);
    let mut cds = single_index(start, start.add_days(730), 2.0);
    let discount = FlatForwardCurve::new(start, 0.0);
    let curves = [term_credit(start, vec![2.0], vec![0.0])];
    let dc = DayCounter::Act365Fixed;
    let risk = |trade: &DatedIndexCds| {
        decompose_credit_index_sensitivities(
            CreditIndexTrade::IndexCds(trade),
            start,
            &discount,
            &curves,
            None,
            CreditIndexDecompositionMethod::ExactConstituentAd,
            &dc,
        )
    };
    cds.running_coupon = 0.0;
    cds.notional = 1e-20;
    let micro = risk(&cds).unwrap();
    assert!(micro.total_index_cs01 > 0.0);
    assert_eq!(micro.constituents[0].decomposition_weight, 1.0);
    cds.notional = 1.6e308;
    let r = risk(&cds).unwrap();
    assert!((r.total_index_cs01 / 1.92e304 - 1.0).abs() < 1e-14);
    assert_eq!(r.cs01_conservation_error, 0.0);
    cds.constituents[0].weight = 2.0;
    assert!(matches!(risk(&cds), Err(IndexCdsError::NonFinite(_))));

    cds.notional = 1e6;
    cds.constituents[0].weight = -1.0;
    assert!(matches!(risk(&cds), Err(IndexCdsError::InvalidInput(_))));
    assert!(cds.price_intrinsic(start, &discount, &curves, &dc).is_err());
    assert!(
        cds.price_market(start, &discount, &curves[0], 0.4, &dc)
            .is_err()
    );
}

#[test]
fn same_day_expiry_and_jump_are_at_zero_curve_time() {
    let start = d(2025, 1, 3);
    let dc = DayCounter::Act360IncludeLast;
    let cds = single_index(start, start.add_days(730), 2.0);
    let curves = [flat_credit(start, 0.04)];
    let disc = FlatForwardCurve::new(start, 0.03);
    let v = DatedIndexCdsOption::new(IndexCdsOptionType::Payer, start, 0.01, cds.clone(), true)
        .unwrap()
        .price(
            start,
            &disc,
            &curves,
            0.5,
            IndexCdsOptionVolModel::BlackLognormal,
            &dc,
        )
        .unwrap();
    assert_eq!((v.expiry_time, v.fep_pv, v.vega), (0.0, 0.0, 0.0));
    let r = decompose_credit_index_sensitivities(
        CreditIndexTrade::IndexCds(&cds),
        start,
        &disc,
        &curves,
        None,
        CreditIndexDecompositionMethod::ExactConstituentAd,
        &dc,
    )
    .unwrap();
    assert!((r.trade_npv + r.total_jump_to_default - 600_000.0).abs() < 1e-9);
}

#[test]
fn default_masses_below_one_ulp_survive_in_premiums_fep_and_weights() {
    let start = d(2025, 1, 3);
    let dc = DayCounter::Act365Fixed;
    let mut cds = single_index(start, start.add_days(730), 2.0);
    cds.pays_at_default_time = false;
    cds.constituents[0].weight = 0.5;
    cds.constituents
        .push(IndexCdsConstituent::new("Second", 0.5, 0.4, false).unwrap());
    let curves = [flat_credit(start, 1e-18), flat_credit(start, 2e-18)];
    let disc = FlatForwardCurve::new(start, 0.0);
    let marks = cds.price_intrinsic(start, &disc, &curves, &dc).unwrap();
    assert!((marks.protection_leg_npv / 1.8e-12 - 1.0).abs() < 1e-14);
    assert!((marks.accrual_on_default_npv / 6e-14 - 1.0).abs() < 1e-14);
    let opt = DatedIndexCdsOption::new(
        IndexCdsOptionType::Payer,
        start.add_days(365),
        0.01,
        cds.clone(),
        true,
    )
    .unwrap()
    .price(
        start,
        &disc,
        &curves,
        0.0,
        IndexCdsOptionVolModel::BachelierNormal,
        &dc,
    )
    .unwrap();
    assert!((opt.fep_pv / 9e-13 - 1.0).abs() < 1e-14);
    let risk = decompose_credit_index_sensitivities(
        CreditIndexTrade::IndexCds(&cds),
        start,
        &disc,
        &curves,
        Some((&flat_credit(start, 0.02), 0.4)),
        CreditIndexDecompositionMethod::LossWeighted,
        &dc,
    )
    .unwrap();
    assert!((risk.constituents[0].decomposition_weight - 1.0 / 3.0).abs() < 1e-14);
}

#[test]
fn at_the_money_premiums_keep_small_positive_volatility_and_round_trip() {
    let date = d(2025, 1, 2);
    let expiry = date.add_days(365);
    let dc = DayCounter::Act365Fixed;
    let discount = FlatForwardCurve::new(date, -0.02);
    let curves = [flat_credit(date, 0.03)];
    let underlying = single_index(expiry, expiry.add_days(365), 1.);
    let mut option =
        DatedIndexCdsOption::new(IndexCdsOptionType::Payer, expiry, 0.01, underlying, false)
            .unwrap();
    let black = IndexCdsOptionVolModel::BlackLognormal;
    let marks = option
        .price(date, &discount, &curves, 0., black, &dc)
        .unwrap();
    let f = marks.forward_spread;
    option.strike_spread = f;
    let vol = 1e-20;
    for model in [black, IndexCdsOptionVolModel::BachelierNormal] {
        let v = option
            .price(date, &discount, &curves, vol, model, &dc)
            .unwrap();
        // ATM normal price is linear. Black's cubic correction is below binary64 resolution.
        let vega = marks.forward_rpv01 * if model == black { f } else { 1. }
            / std::f64::consts::TAU.sqrt();
        assert!((v.vega / vega - 1.).abs() < 3e-15);
        assert!(
            (v.npv / (vol * vega) - 1.).abs() < 3e-15,
            "{model:?}: {v:?}"
        );
        let iv = option
            .implied_volatility(date, &discount, &curves, v.npv, model, &dc)
            .unwrap();
        assert!((iv / vol - 1.).abs() < 2e-14);
        if model == black {
            let single = ql_credit::black_cds_option_price(
                f,
                f,
                marks.unit_forward_rpv01,
                vol,
                1.,
                0.,
                1.,
                0.4,
                option.underlying.notional,
                true,
                true,
            );
            assert!((single / v.npv - 1.).abs() < 2e-15);
        }
    }
}

#[test]
fn one_coupon_index_basis_inverts_the_cash_legs_in_every_direction() {
    type J = ql_ad::Jet1<Dual2<1>>;
    let c = J::from_f64;
    let date = d(2025, 1, 2);
    let end = date.add_days(365);
    let cds = DatedIndexCds::new(
        ProtectionSide::Buyer,
        c(1.),
        c(0.01),
        date,
        vec![IndexCdsCoupon {
            accrual_start: date,
            accrual_end: end,
            payment_date: end,
            accrual_fraction: 1.,
        }],
        vec![IndexCdsConstituent::new("Solo", 1., c(0.4), false).unwrap()],
        false,
        true,
    )
    .unwrap();
    let quote = J::variable(Dual2::variable(0.015, 0));
    let r = cds
        .calibrate_basis_to_target(
            date,
            &FlatForwardCurve::new(date, c(0.)),
            &[flat_credit(date, c(0.025))],
            &DayCounter::Act365Fixed,
            IndexBasisTarget::MarketSpread(quote),
        )
        .unwrap();
    // With no accrual on default, s = LGD (exp(beta h) − 1).
    let exact = (quote / 0.6).ln_1p() / 0.025;
    let error = r.hazard_multiplier - exact;
    assert!(error.v.val.abs() < 1e-13);
    assert!(error.dv.val.abs() < 1e-11);
    assert!(error.dv.d1[0].abs() < 1e-10);
    assert!(error.dv.d2[0][0].abs() < 1e-9, "{error:?}");
    assert!(r.adjusted_valuation.fair_spread.unwrap().dv.d2[0][0].abs() < 1e-10);
}

#[test]
fn flat_hazard_basis_is_scale_free_even_for_extreme_multipliers() {
    // At zero funding with accrual on default, spread = LGD * adjusted hazard.
    let date = d(2025, 1, 2);
    let curve = flat_credit(date, 2e-8);
    let discount = FlatForwardCurve::new(date, 0.);
    for (weight, beta) in [(1e-200, 1.), (1e200, 1.), (1., 1e-20), (1., 1e5)] {
        let mut cds = single_index(date, date.add_days(365), 1.);
        cds.constituents[0].weight = weight;
        let target = IndexBasisTarget::MarketSpread(0.6 * 2e-8 * beta);
        let fit = cds
            .calibrate_basis_to_target(
                date,
                &discount,
                std::slice::from_ref(&curve),
                &DayCounter::Act365Fixed,
                target,
            )
            .unwrap();
        assert!((fit.hazard_multiplier / beta - 1.).abs() < 1e-13);
    }
}

#[test]
fn primal_basis_trials_do_not_accumulate_discount_tape_nodes() {
    let count = |spread| {
        let date = d(2025, 1, 2);
        let _guard = TapeScope::guard();
        let c = TapeVar::from_f64;
        let discount = FlatForwardCurve::new(date, TapeScope::with_active(|t| t.input(0.)));
        let curve = flat_credit(date, c(0.02));
        let index = DatedIndexCds::new(
            ProtectionSide::Buyer,
            c(1.),
            c(0.01),
            date,
            single_index(date, date.add_days(365), 1.).coupons,
            vec![IndexCdsConstituent::new("One", 1., c(0.4), false).unwrap()],
            true,
            true,
        )
        .unwrap();
        let quote = TapeScope::with_active(|t| t.input(spread));
        let fit = index
            .calibrate_basis_to_target(
                date,
                &discount,
                &[curve],
                &DayCounter::Act365Fixed,
                IndexBasisTarget::MarketSpread(quote),
            )
            .unwrap();
        let slope = TapeScope::gradient_from(fit.hazard_multiplier).gradient(quote);
        assert!((slope * 0.012 - 1.).abs() < 2e-14);
        TapeScope::with_active(|t| t.len())
    };
    // Generate observed marks from the same deterministic market so both
    // implicit lifts see an exactly repricing scalar root.
    let date = d(2025, 1, 2);
    let observed = |hazard| {
        single_index(date, date.add_days(365), 1.)
            .price_intrinsic(
                date,
                &FlatForwardCurve::new(date, 0.),
                &[flat_credit(date, hazard)],
                &DayCounter::Act365Fixed,
            )
            .unwrap()
            .fair_spread
            .unwrap()
    };
    assert_eq!(count(observed(0.04)), count(observed(0.01)));
}

#[test]
fn seasoned_index_uses_each_curves_dates_for_discount_survival_and_fep() {
    let date = d(2025, 1, 2);
    let expiry = date.add_days(179);
    let end = date.add_days(359);
    let pay = end.add_days(4);
    let dc = DayCounter::Act360IncludeLast;
    let (r, h) = (-0.035, 0.12);
    let mut index = single_index(date, end, 1.);
    index.coupons[0].payment_date = pay;
    index.settles_accrual = false;
    for (funding_lag, credit_lag) in [(0, 0), (10, 10), (10, 0), (0, 10)] {
        let df_curve = FlatForwardCurve::new(date.add_days(-funding_lag), r);
        let curve = flat_credit(date.add_days(-credit_lag), h);
        let curves = std::slice::from_ref(&curve);
        // Same absolute date ratios used by the single-name cashflow engines.
        let time = |origin, day| ql_curves::curve_time(&dc, origin, day);
        let df = |day| df_curve.discount_factor(time(df_curve.reference_date(), day));
        let q = |day| curve.survival_probability(time(curve.reference_date, day));
        let marks = index.price_intrinsic(date, &df_curve, curves, &dc).unwrap();
        let scheduled = 10000. * (df(pay) / df(date)) * (q(end) / q(date));
        assert!((marks.scheduled_premium_npv - scheduled).abs() < 2e-10);
        let hazard = -(q(end) / q(date)).ln();
        let total = hazard - (df(end) / df(date)).ln();
        let protection = 600000. * hazard * (-(-total).exp_m1()) / total;
        assert!((marks.protection_leg_npv - protection).abs() < 2e-9);
        let option =
            DatedIndexCdsOption::new(IndexCdsOptionType::Payer, expiry, 0.02, index.clone(), true)
                .unwrap();
        let value = option
            .price(
                date,
                &df_curve,
                curves,
                0.2,
                IndexCdsOptionVolModel::BlackLognormal,
                &dc,
            )
            .unwrap();
        assert!((value.discount_to_expiry - df(expiry) / df(date)).abs() < 2e-15);
        let fep = 600000. * (df(expiry) / df(date)) * (1. - q(expiry) / q(date));
        assert!((value.fep_pv - fep).abs() < 2e-9);
    }
}

#[test]
fn scaled_index_premiums_and_their_market_basis_keep_finite_currency_values() {
    let date = d(2025, 1, 2);
    let dc = DayCounter::Act365Fixed;
    let discount = FlatForwardCurve::new(date, 0.);
    let curve = flat_credit(date, std::f64::consts::LN_2);
    let curves = std::slice::from_ref(&curve);
    let mut cds = single_index(date, date.add_days(365), 1.);
    cds.settles_accrual = false;
    // At 50% survival, scheduled premium is N × C × w / 2 and
    // protection is 0.3 × N × w. No accrued premium is paid on default.
    for (n, c, w, scheduled) in [
        (1e308, 2., 1., 1e308),
        (1e-200, 1e-200, 1e300, 5e-101),
        (1e-200, 1e200, 1e200, 5e199),
    ] {
        cds.notional = n;
        cds.running_coupon = c;
        cds.constituents[0].weight = w;
        let intr = cds.price_intrinsic(date, &discount, curves, &dc).unwrap();
        let mkt = cds.price_market(date, &discount, &curve, 0.4, &dc).unwrap();
        assert_eq!(intr, mkt);
        assert!((intr.scheduled_premium_npv / scheduled - 1.).abs() < 1e-14);
        assert!((intr.protection_leg_npv / (0.3 * n * w) - 1.).abs() < 1e-14);
        let fit = cds
            .calibrate_basis_to_market_curve(date, &discount, curves, &curve, 0.4, &dc)
            .unwrap();
        assert!((fit.hazard_multiplier - 1.).abs() < 1e-13);
    }
}

#[test]
fn index_option_pays_small_front_end_losses_and_inverts_the_cash_premium() {
    let date = d(2026, 1, 1);
    let expiry = date.add_days(365);
    let mut cds = single_index(expiry, expiry.add_days(365), 1.);
    cds.notional = 1e20;
    cds.constituents[0].recovery_rate = 0.5;
    cds.settles_accrual = false;
    cds.pays_at_default_time = false;
    let discount = FlatForwardCurve::new(date, 0.);
    let dc = DayCounter::Act365Fixed;
    for realized in [false, true] {
        let pre = if realized { 0. } else { 1e-20 };
        let curves = [term_credit(
            date,
            vec![1., 2.],
            vec![pre, std::f64::consts::LN_2],
        )];
        for (model, sigma) in [
            (IndexCdsOptionVolModel::BlackLognormal, 2e-20),
            (IndexCdsOptionVolModel::BachelierNormal, 1e-20),
        ] {
            for side in [IndexCdsOptionType::Payer, IndexCdsOptionType::Receiver] {
                let o = DatedIndexCdsOption::new(side, expiry, 0.5, cds.clone(), true)
                    .unwrap()
                    .with_realized_fep(if realized { 5e-21 } else { 0. })
                    .unwrap();
                let intrinsic = if side == IndexCdsOptionType::Payer {
                    0.5
                } else {
                    0.
                };
                let price = |v| o.price(date, &discount, &curves, v, model, &dc).unwrap();
                let z = price(0.);
                assert_eq!(z.fep_pv, 0.5);
                assert_eq!((z.npv, z.vega), (intrinsic, 0.));
                // The gap equals one standard deviation. Both laws agree
                // to the last displayed digit with the normal limit.
                let v = price(sigma);
                assert!(
                    (v.npv - intrinsic - 0.04165773529384315).abs() < 1e-15,
                    "{v:?}"
                );
                assert!((v.vega * sigma - 0.12098536225957168).abs() < 2e-15);
                let solve = |p| o.implied_volatility(date, &discount, &curves, p, model, &dc);
                assert!(matches!(
                    solve(intrinsic),
                    Err(IndexCdsError::ArbitrageViolation(_))
                ));
                assert!((solve(v.npv).unwrap() / sigma - 1.).abs() < 4e-14);
            }
        }
    }
}

#[test]
fn market_option_checks_constituent_terms_before_substituting_a_curve() {
    let date = d(2026, 1, 1);
    let expiry = date.add_days(365);
    let mut o = DatedIndexCdsOption::new(
        IndexCdsOptionType::Payer,
        expiry,
        0.02,
        single_index(expiry, expiry.add_days(365), 1.),
        true,
    )
    .unwrap();
    let discount = FlatForwardCurve::new(date, 0.03);
    let curve = flat_credit(date, 0.02);
    o.underlying.constituents[0].recovery_rate = -1.;
    let price = o.price_market(
        date,
        &discount,
        &curve,
        0.4,
        0.2,
        IndexCdsOptionVolModel::BlackLognormal,
        &DayCounter::Act365Fixed,
    );
    assert!(matches!(price, Err(IndexCdsError::InvalidInput(_))));
}

#[test]
fn advance_coupon_settles_premium_without_ending_protection() {
    // Maturity is Saturday, payment is the preceding Friday.
    let start = d(2025, 1, 3);
    let maturity = start.add_days(365);
    let pay = maturity.add_days(-1);
    let mut cds = single_index(start, maturity, 1.);
    cds.coupons[0].payment_date = pay;
    let dc = DayCounter::Act365Fixed;
    let discount = FlatForwardCurve::new(start, 0.);
    let credit = flat_credit(start, 0.1);
    let curves = std::slice::from_ref(&credit);
    for date in [start, pay.add_days(-1), pay, maturity] {
        let v = cds.price_intrinsic(date, &discount, curves, &dc).unwrap();
        let market = cds
            .price_market(date, &discount, &credit, 0.4, &dc)
            .unwrap();
        assert_eq!(v, market);
        let life = f64::from(maturity.days() - date.days()) / 365.;
        let expected = -600_000. * (-0.1 * life).exp_m1();
        assert!((v.protection_leg_npv - expected).abs() < 2e-10);
        let accrued = if date < pay {
            let time = f64::from(pay.days() - date.days()) / 365.;
            let age = 1. - life;
            let p = (-0.1 * time).exp();
            10000. * ((1. - p) / 0.1 + age * (1. - p) - time * p)
        } else {
            0.
        };
        assert!((v.accrual_on_default_npv - accrued).abs() < 2e-10);
        if date >= pay {
            assert_eq!(v.scheduled_premium_npv, 0.);
        }
    }
    let risk = decompose_credit_index_sensitivities(
        CreditIndexTrade::IndexCds(&cds),
        pay,
        &discount,
        curves,
        None,
        CreditIndexDecompositionMethod::ExactConstituentAd,
        &dc,
    )
    .unwrap();
    assert!((risk.trade_npv + risk.total_jump_to_default - 600_000.).abs() < 600_000. * f64::EPSILON);
    // A default after payment cannot be settled on that earlier payment.
    cds.pays_at_default_time = false;
    assert!(matches!(
        cds.price_intrinsic(start, &discount, curves, &dc),
        Err(IndexCdsError::InvalidDates(_))
    ));
}

#[test]
fn index_jump_cash_survives_an_oversized_face_times_weight() {
    let date = d(2026, 1, 1);
    let mut cds = single_index(date, date.add_days(365), 1.);
    cds.running_coupon = 0.;
    cds.notional = 1e308;
    cds.constituents[0].weight = 2.;
    let curves = [flat_credit(date, 0.1)];
    let disc = FlatForwardCurve::new(date, 0.);
    let dc = DayCounter::Act365Fixed;
    for side in [ProtectionSide::Buyer, ProtectionSide::Seller] {
        cds.side = side;
        let s = if side == ProtectionSide::Buyer {
            1.
        } else {
            -1.
        };
        let risk = decompose_credit_index_sensitivities(
            CreditIndexTrade::IndexCds(&cds),
            date,
            &disc,
            &curves,
            None,
            CreditIndexDecompositionMethod::ExactConstituentAd,
            &dc,
        )
        .unwrap();
        assert!((risk.total_jump_to_default / 1.2e308 - s * (-0.1_f64).exp()).abs() < 2e-15);
    }
    // The final index name delivers realized and prospective losses at expiry.
    let expiry = date.add_days(180);
    cds.constituents[0].weight = 0.1;
    let option = DatedIndexCdsOption::new(IndexCdsOptionType::Payer, expiry, 0.01, cds, true)
        .unwrap()
        .with_realized_fep(0.01)
        .unwrap();
    let disc = FlatForwardCurve::new(date, -1.5);
    let risk = decompose_credit_index_sensitivities(
        CreditIndexTrade::IndexCdsOption {
            option: &option,
            volatility: 0.2,
            vol_model: IndexCdsOptionVolModel::BlackLognormal,
        },
        date,
        &disc,
        &curves,
        None,
        CreditIndexDecompositionMethod::ExactConstituentAd,
        &dc,
    )
    .unwrap();
    assert!(
        ((risk.trade_npv + risk.total_jump_to_default) / 1e308
            - 0.07 * (1.5_f64 * 180. / 365.).exp())
        .abs()
            < 2e-15
    );
}
