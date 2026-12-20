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
    let single_cds = DatedIndexCds::new(
        ProtectionSide::Buyer,
        1_000_000.0,
        0.01,
        as_of,
        vec![IndexCdsCoupon {
            accrual_start: as_of,
            accrual_end: mat,
            payment_date: mat,
            accrual_fraction: 5.0,
        }],
        vec![IndexCdsConstituent::new("Solo", 1.0, 0.40, false).unwrap()],
        true,
        true,
    )
    .unwrap();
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
    let solo_0 = mid_cds
        .price_intrinsic(mid_as_of, &mid_disc, &mid_curves, &dc)
        .unwrap()
        .npv
        * 0.0; // unused placeholder
    let _ = solo_0;
    let tot_post_expected = 1_000_000.0 * (0.60 - 0.0500 * aod);
    assert!(
        (mid_dec.total_jump_to_default - (tot_post_expected - mid_dec.trade_npv)).abs() < 1e-8
            && expected_post_0 < 300_000.0
    );
}
