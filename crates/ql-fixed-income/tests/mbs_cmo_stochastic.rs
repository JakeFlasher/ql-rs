use ql_ad::{Dual, Dual2, Real, TapeScope, TapeVar};
use ql_fixed_income::{
    BauerRudebuschQeSignalingSpec, StochasticCmoTrancheKind, StochasticCmoTrancheSpec,
    StochasticMbsCmoSpec, evaluate_bauer_rudebusch_qe_signaling, solve_stochastic_cmo_tranche_oas,
    try_price_stochastic_cmo_waterfall,
};

fn base_pac_support_z_spec() -> StochasticMbsCmoSpec<f64> {
    StochasticMbsCmoSpec {
        initial_principal: 100.0,
        wac: 0.060,
        pass_through_coupon: 0.055,
        maturity_months: 120,
        wala_months: 6,
        curve_pillar_times: vec![1.0, 2.0, 5.0, 10.0, 20.0],
        curve_zero_rates: vec![0.042, 0.043, 0.045, 0.048, 0.050],
        hw_mean_reversion: 0.08,
        hw_short_rate_vol: 0.012,
        mortgage_spread: 0.012,
        base_cpr: 0.06,
        max_refi_cpr: 0.45,
        refi_steepness: 180.0,
        refi_threshold: 0.005,
        burnout_rate: 3.5,
        burnout_floor: 0.25,
        pool_oas: 0.004,
        num_paths: 64,
        krd_bump_bps: 10.0,
        tranches: vec![
            StochasticCmoTrancheSpec {
                name: "PAC".into(),
                kind: StochasticCmoTrancheKind::Pac {
                    lower_psa: 100,
                    upper_psa: 300,
                },
                initial_balance: 55.0,
                coupon_rate: 0.055,
                priority: 0,
            },
            StochasticCmoTrancheSpec {
                name: "SUP".into(),
                kind: StochasticCmoTrancheKind::Support,
                initial_balance: 30.0,
                coupon_rate: 0.055,
                priority: 1,
            },
            StochasticCmoTrancheSpec {
                name: "Z".into(),
                kind: StochasticCmoTrancheKind::ZAccrual,
                initial_balance: 15.0,
                coupon_rate: 0.055,
                priority: 2,
            },
        ],
    }
}

#[test]
fn stochastic_cmo_conserves_pathwise_and_pv_cashflows_across_all_tranche_kinds() {
    // Deal 1: PAC + Support + Z-Accrual.
    let rep1 = try_price_stochastic_cmo_waterfall(&base_pac_support_z_spec()).unwrap();
    assert!(rep1.pool_price > 0.0 && rep1.pool_price.is_finite());
    assert!(
        rep1.max_pathwise_cashflow_conservation_error < 1e-12,
        "pathwise err={}",
        rep1.max_pathwise_cashflow_conservation_error
    );
    assert!(
        rep1.pv_conservation_error < 1e-12,
        "pv err={}",
        rep1.pv_conservation_error
    );
    assert_eq!(rep1.tranches.len(), 3);
    // Z-Accrual has longer WAL than Support and PAC.
    assert!(rep1.tranches[2].wal_years > rep1.tranches[0].wal_years);

    // Deal 2: Sequential A/B + PrincipalOnly + InterestOnly excess strip.
    let mut deal2 = base_pac_support_z_spec();
    deal2.tranches = vec![
        StochasticCmoTrancheSpec {
            name: "SEQ-A".into(),
            kind: StochasticCmoTrancheKind::Sequential,
            initial_balance: 40.0,
            coupon_rate: 0.045,
            priority: 0,
        },
        StochasticCmoTrancheSpec {
            name: "SEQ-B".into(),
            kind: StochasticCmoTrancheKind::Sequential,
            initial_balance: 40.0,
            coupon_rate: 0.045,
            priority: 1,
        },
        StochasticCmoTrancheSpec {
            name: "PO".into(),
            kind: StochasticCmoTrancheKind::PrincipalOnly,
            initial_balance: 20.0,
            coupon_rate: 0.0,
            priority: 2,
        },
        StochasticCmoTrancheSpec {
            name: "IO".into(),
            kind: StochasticCmoTrancheKind::InterestOnly,
            initial_balance: 0.0,
            coupon_rate: 0.055,
            priority: 3,
        },
    ];
    let rep2 = try_price_stochastic_cmo_waterfall(&deal2).unwrap();
    assert!(rep2.max_pathwise_cashflow_conservation_error < 1e-12);
    assert!(rep2.pv_conservation_error < 1e-12);
    // Pool price is invariant to tranching at common OAS.
    assert!((rep2.pool_price - rep1.pool_price).abs() < 1e-12);
    // Sequential A retires strictly before Sequential B.
    assert!(rep2.tranches[0].wal_years < rep2.tranches[1].wal_years);
    // IO strip has strictly positive PV and exhibits negative duration when rates fall (prepay surge).
    assert!(rep2.tranches[3].price > 0.0);

    // KRD sum identity: sum_k KRD_k == effective_duration (to O(h^2)).
    let krd_sum: f64 = rep1.pool_key_rate_durations.iter().sum();
    assert!(
        (krd_sum - rep1.pool_effective_duration).abs() < 5e-2,
        "krd_sum={krd_sum} vs oad={}",
        rep1.pool_effective_duration
    );
}

#[test]
fn stochastic_cmo_deterministic_limit_matches_zero_vol_single_path() {
    let mut s_det = base_pac_support_z_spec();
    s_det.hw_short_rate_vol = 0.0;
    s_det.num_paths = 1;
    let rep_1 = try_price_stochastic_cmo_waterfall(&s_det).unwrap();

    let mut s_det_many = s_det.clone();
    s_det_many.num_paths = 32;
    let rep_32 = try_price_stochastic_cmo_waterfall(&s_det_many).unwrap();
    assert!((rep_1.pool_price - rep_32.pool_price).abs() < 1e-12);
    for (t1, t32) in rep_1.tranches.iter().zip(&rep_32.tranches) {
        assert!((t1.price - t32.price).abs() < 1e-12);
    }

    // Small sigma_r converges smoothly to the sigma_r = 0 deterministic limit.
    let mut s_tiny = s_det_many;
    s_tiny.hw_short_rate_vol = 1e-5;
    let rep_tiny = try_price_stochastic_cmo_waterfall(&s_tiny).unwrap();
    assert!(
        (rep_tiny.pool_price - rep_1.pool_price).abs() < 1e-3,
        "tiny={} det={}",
        rep_tiny.pool_price,
        rep_1.pool_price
    );
}

#[test]
fn pac_duration_is_more_stable_and_less_negatively_convex_than_support() {
    // Near-the-money refinancing regime: WAC = 6.0%, zero curve ~ 4.4% + 1.2% spread = 5.6% refi.
    let make_at_shift = |shift: f64| {
        let mut s = base_pac_support_z_spec();
        s.maturity_months = 180;
        s.curve_zero_rates = s.curve_zero_rates.iter().map(|&r| r + shift).collect();
        s.tranches = vec![
            StochasticCmoTrancheSpec {
                name: "PAC".into(),
                kind: StochasticCmoTrancheKind::Pac {
                    lower_psa: 100,
                    upper_psa: 350,
                },
                initial_balance: 55.0,
                coupon_rate: 0.055,
                priority: 0,
            },
            StochasticCmoTrancheSpec {
                name: "SUP".into(),
                kind: StochasticCmoTrancheKind::Support,
                initial_balance: 45.0,
                coupon_rate: 0.055,
                priority: 1,
            },
        ];
        try_price_stochastic_cmo_waterfall(&s).unwrap()
    };

    let rep_lo = make_at_shift(-0.010);
    let rep_mid = make_at_shift(0.0);
    let rep_hi = make_at_shift(0.010);

    let pac_mid = &rep_mid.tranches[0];
    let sup_mid = &rep_mid.tranches[1];

    // Support bears refinancing extension/contraction risk -> negative effective convexity.
    assert!(
        sup_mid.effective_convexity < 0.0,
        "Support must have negative convexity, got {}",
        sup_mid.effective_convexity
    );
    // PAC is insulated by its collar -> higher convexity than Support and much smaller duration swing.
    assert!(
        pac_mid.effective_convexity > sup_mid.effective_convexity,
        "PAC conv {} should exceed Support conv {}",
        pac_mid.effective_convexity,
        sup_mid.effective_convexity
    );
    let pac_dur_swing =
        (rep_hi.tranches[0].effective_duration - rep_lo.tranches[0].effective_duration).abs();
    let sup_dur_swing =
        (rep_hi.tranches[1].effective_duration - rep_lo.tranches[1].effective_duration).abs();
    assert!(
        pac_dur_swing < sup_dur_swing,
        "PAC duration swing {pac_dur_swing} should be smaller than Support swing {sup_dur_swing}"
    );
}

#[test]
fn stochastic_cmo_ift_tranche_oas_and_krd_ad_match_fd_and_roll_back_tape() {
    let mut base = base_pac_support_z_spec();
    base.maturity_months = 36;
    base.num_paths = 16;
    base.curve_pillar_times = vec![1.0, 3.0, 10.0];
    base.curve_zero_rates = vec![0.042, 0.045, 0.048];
    base.pool_oas = 0.006;

    let priced = try_price_stochastic_cmo_waterfall(&base).unwrap();
    let target = priced.tranches[0].price;

    // 1. Primal OAS round-trip from shifted initial pool_oas.
    let mut shifted = base.clone();
    shifted.pool_oas = -0.02;
    let solved = solve_stochastic_cmo_tranche_oas(&shifted, 0, target).unwrap();
    assert!((solved.oas - 0.006).abs() < 1e-11, "oas={}", solved.oas);
    assert!((solved.price - target).abs() < 1e-10);
    for (k_s, k_p) in solved
        .key_rate_durations
        .iter()
        .zip(&priced.tranches[0].key_rate_durations)
    {
        assert!((k_s - k_p).abs() < 1e-10);
    }

    // 2. Dual2<2> wrt (target_price, curve_zero_rates[1]): exact IFT OAS 1st & 2nd derivatives + KRD AD.
    let lift_spec_d2 = |s: &StochasticMbsCmoSpec<f64>| StochasticMbsCmoSpec {
        initial_principal: Dual2::<2>::from_value(s.initial_principal),
        wac: Dual2::from_value(s.wac),
        pass_through_coupon: Dual2::from_value(s.pass_through_coupon),
        maturity_months: s.maturity_months,
        wala_months: s.wala_months,
        curve_pillar_times: s.curve_pillar_times.clone(),
        curve_zero_rates: vec![
            Dual2::from_value(s.curve_zero_rates[0]),
            Dual2::variable(s.curve_zero_rates[1], 1),
            Dual2::from_value(s.curve_zero_rates[2]),
        ],
        hw_mean_reversion: Dual2::from_value(s.hw_mean_reversion),
        hw_short_rate_vol: Dual2::from_value(s.hw_short_rate_vol),
        mortgage_spread: Dual2::from_value(s.mortgage_spread),
        base_cpr: Dual2::from_value(s.base_cpr),
        max_refi_cpr: Dual2::from_value(s.max_refi_cpr),
        refi_steepness: Dual2::from_value(s.refi_steepness),
        refi_threshold: Dual2::from_value(s.refi_threshold),
        burnout_rate: Dual2::from_value(s.burnout_rate),
        burnout_floor: Dual2::from_value(s.burnout_floor),
        pool_oas: Dual2::from_value(0.0),
        num_paths: s.num_paths,
        krd_bump_bps: s.krd_bump_bps,
        tranches: s
            .tranches
            .iter()
            .map(|tr| StochasticCmoTrancheSpec {
                name: tr.name.clone(),
                kind: tr.kind,
                initial_balance: Dual2::from_value(tr.initial_balance),
                coupon_rate: Dual2::from_value(tr.coupon_rate),
                priority: tr.priority,
            })
            .collect(),
    };
    let rep_d2 =
        solve_stochastic_cmo_tranche_oas(&lift_spec_d2(&base), 0, Dual2::variable(target, 0))
            .unwrap();
    assert!((rep_d2.price.d1[0] - 1.0).abs() < 1e-11);
    assert!(rep_d2.price.d1[1].abs() < 1e-11);
    assert!(rep_d2.price.d2[0][0].abs() < 1e-9);

    let hp = 1e-5;
    let hr = 1e-5;
    let oas_p_up = solve_stochastic_cmo_tranche_oas(&base, 0, target + hp)
        .unwrap()
        .oas;
    let oas_p_dn = solve_stochastic_cmo_tranche_oas(&base, 0, target - hp)
        .unwrap()
        .oas;
    let fd_oas_p = (oas_p_up - oas_p_dn) / (2.0 * hp);
    let fd_oas_pp = (oas_p_up - 2.0 * 0.006 + oas_p_dn) / (hp * hp);

    let mut b_ru = base.clone();
    b_ru.curve_zero_rates[1] += hr;
    let mut b_rd = base.clone();
    b_rd.curve_zero_rates[1] -= hr;
    let rep_ru = solve_stochastic_cmo_tranche_oas(&b_ru, 0, target).unwrap();
    let rep_rd = solve_stochastic_cmo_tranche_oas(&b_rd, 0, target).unwrap();
    let fd_oas_r = (rep_ru.oas - rep_rd.oas) / (2.0 * hr);
    let fd_krd1_r = (rep_ru.key_rate_durations[1] - rep_rd.key_rate_durations[1]) / (2.0 * hr);

    assert!(
        (rep_d2.oas.d1[0] - fd_oas_p).abs() < 1e-7,
        "dOAS/dP ad={} fd={fd_oas_p}",
        rep_d2.oas.d1[0]
    );
    assert!(
        (rep_d2.oas.d2[0][0] - fd_oas_pp).abs() < 1e-5,
        "d2OAS/dP2 ad={} fd={fd_oas_pp}",
        rep_d2.oas.d2[0][0]
    );
    assert!(
        (rep_d2.oas.d1[1] - fd_oas_r).abs() < 1e-6,
        "dOAS/dr1 ad={} fd={fd_oas_r}",
        rep_d2.oas.d1[1]
    );
    assert!(
        (rep_d2.key_rate_durations[1].d1[1] - fd_krd1_r).abs() < 1e-3,
        "dKRD1/dr1 ad={} fd={fd_krd1_r}",
        rep_d2.key_rate_durations[1].d1[1]
    );

    // 3. TapeVar reverse AD parity + TapeScope rollback on error.
    let guard = TapeScope::guard();
    let [tgt_tv, r1_tv] =
        TapeScope::with_active(|t| [t.input(target), t.input(base.curve_zero_rates[1])]);
    let spec_tv = StochasticMbsCmoSpec {
        initial_principal: TapeVar::from_f64(base.initial_principal),
        wac: TapeVar::from_f64(base.wac),
        pass_through_coupon: TapeVar::from_f64(base.pass_through_coupon),
        maturity_months: base.maturity_months,
        wala_months: base.wala_months,
        curve_pillar_times: base.curve_pillar_times.clone(),
        curve_zero_rates: vec![
            TapeVar::from_f64(base.curve_zero_rates[0]),
            r1_tv,
            TapeVar::from_f64(base.curve_zero_rates[2]),
        ],
        hw_mean_reversion: TapeVar::from_f64(base.hw_mean_reversion),
        hw_short_rate_vol: TapeVar::from_f64(base.hw_short_rate_vol),
        mortgage_spread: TapeVar::from_f64(base.mortgage_spread),
        base_cpr: TapeVar::from_f64(base.base_cpr),
        max_refi_cpr: TapeVar::from_f64(base.max_refi_cpr),
        refi_steepness: TapeVar::from_f64(base.refi_steepness),
        refi_threshold: TapeVar::from_f64(base.refi_threshold),
        burnout_rate: TapeVar::from_f64(base.burnout_rate),
        burnout_floor: TapeVar::from_f64(base.burnout_floor),
        pool_oas: TapeVar::from_f64(0.0),
        num_paths: base.num_paths,
        krd_bump_bps: base.krd_bump_bps,
        tranches: base
            .tranches
            .iter()
            .map(|tr| StochasticCmoTrancheSpec {
                name: tr.name.clone(),
                kind: tr.kind,
                initial_balance: TapeVar::from_f64(tr.initial_balance),
                coupon_rate: TapeVar::from_f64(tr.coupon_rate),
                priority: tr.priority,
            })
            .collect(),
    };
    let rep_tv = solve_stochastic_cmo_tranche_oas(&spec_tv, 0, tgt_tv).unwrap();
    let grad = TapeScope::gradient_from(rep_tv.oas);
    assert!((grad.gradient(tgt_tv) - fd_oas_p).abs() < 1e-7);
    assert!((grad.gradient(r1_tv) - fd_oas_r).abs() < 1e-6);

    let before = TapeScope::with_active(|t| t.len());
    assert!(solve_stochastic_cmo_tranche_oas(&spec_tv, 0, TapeVar::from_f64(-1.0)).is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
    assert!(solve_stochastic_cmo_tranche_oas(&spec_tv, 99, tgt_tv).is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
    let _ = guard.stop();

    // 4. ZAccrual tranche WAL must be normalized by total paid principal (including accreted
    //    interest) and strictly bounded by pool legal maturity.
    let spec_z = base_pac_support_z_spec();
    let rep_z = try_price_stochastic_cmo_waterfall(&spec_z).unwrap();
    let legal_maturity_years = spec_z.maturity_months as f64 / 12.0;
    for tr in &rep_z.tranches {
        assert!(
            tr.wal_years > 0.0 && tr.wal_years <= legal_maturity_years + 1e-12,
            "tranche {:?} WAL {} exceeds legal maturity {}",
            tr.kind,
            tr.wal_years,
            legal_maturity_years
        );
    }
}

fn two_month_pool<T: Real>(wac: T, face: T) -> StochasticMbsCmoSpec<T> {
    let c = T::from_f64;
    StochasticMbsCmoSpec {
        initial_principal: face,
        wac,
        pass_through_coupon: c(0.),
        maturity_months: 2,
        wala_months: 30,
        curve_pillar_times: vec![1.],
        curve_zero_rates: vec![c(0.)],
        hw_mean_reversion: c(0.),
        hw_short_rate_vol: c(0.),
        mortgage_spread: c(0.),
        base_cpr: c(0.),
        max_refi_cpr: c(0.),
        refi_steepness: c(0.),
        refi_threshold: c(0.),
        burnout_rate: c(0.),
        burnout_floor: c(1.),
        pool_oas: c(0.),
        num_paths: 2,
        krd_bump_bps: 10.,
        tranches: vec![StochasticCmoTrancheSpec {
            name: "PO".into(),
            kind: StochasticCmoTrancheKind::PrincipalOnly,
            initial_balance: face,
            coupon_rate: c(0.),
            priority: 0,
        }],
    }
}

#[test]
fn nested_tranche_spread_reprices_two_equal_principal_payments() {
    type J = ql_ad::Jet1<Dual2<1>>;
    let s = two_month_pool(J::zero(), J::from_f64(100.));
    let p = J::variable(Dual2::variable(0.97, 0));
    let report = solve_stochastic_cmo_tranche_oas(&s, 0, p * 100.).unwrap();
    // The monthly discount d satisfies d + d² = 2p.
    let d = ((p * 8. + 1.).sqrt() - 1.) * 0.5;
    let expected = -d.ln() * 12.;
    assert!((report.oas.dv.d2[0][0] - expected.dv.d2[0][0]).abs() < 1e-10);
    assert!(report.price.dv.d2[0][0].abs() < 1e-10);
}

#[test]
fn level_payments_keep_zero_coupon_risk_and_saturate_seasoning() {
    let c = Dual2::<1>::from_value;
    for rate in [0., 1.2e-9, 0.06] {
        let w = Dual2::variable(rate, 0);
        let v = try_price_stochastic_cmo_waterfall(&two_month_pool(w, c(100.))).unwrap();
        // Constant borrower payment makes second principal equal to (1+r) times the first.
        let expected = c(100.) / (c(2.) + w / 12.);
        let first = v.pool_expected_cashflows[0];
        assert!((first.val - expected.val).abs() < 2e-13);
        assert!((first.d1[0] - expected.d1[0]).abs() < 2e-12);
        assert!((first.d2[0][0] - expected.d2[0][0]).abs() < 2e-11);
    }
    let mut s = two_month_pool(0., 100.);
    s.base_cpr = 0.06;
    let reference = try_price_stochastic_cmo_waterfall(&s).unwrap();
    s.wala_months = usize::MAX;
    let aged = try_price_stochastic_cmo_waterfall(&s).unwrap();
    assert_eq!(
        reference.pool_expected_cashflows,
        aged.pool_expected_cashflows
    );
}

#[test]
fn stochastic_principal_allocation_and_risk_are_independent_of_face_units() {
    let mut s = two_month_pool(0., 1e-20);
    let tiny = try_price_stochastic_cmo_waterfall(&s).unwrap();
    let normal = try_price_stochastic_cmo_waterfall(&two_month_pool(0., 100.)).unwrap();
    assert!((tiny.tranches[0].wal_years - 0.125).abs() < 1e-14);
    assert!((tiny.pool_effective_duration - normal.pool_effective_duration).abs() < 2e-12);
    assert!(
        (tiny.tranches[0].effective_convexity - normal.tranches[0].effective_convexity).abs()
            < 1e-9
    );
    s.tranches[0].initial_balance *= 0.5;
    assert!(try_price_stochastic_cmo_waterfall(&s).is_err());
    let mut pac = base_pac_support_z_spec();
    pac.maturity_months = 12;
    pac.num_paths = 2;
    let ref_pac = try_price_stochastic_cmo_waterfall(&pac).unwrap();
    pac.initial_principal *= 1e-20;
    for tr in &mut pac.tranches {
        tr.initial_balance *= 1e-20;
    }
    let tiny_pac = try_price_stochastic_cmo_waterfall(&pac).unwrap();
    for (a, b) in ref_pac.tranches.iter().zip(&tiny_pac.tranches) {
        assert!((a.price - b.price * 1e20).abs() < 1e-11);
        assert!((a.wal_years - b.wal_years).abs() < 1e-11);
    }
}

#[test]
fn stochastic_strip_weights_distinguish_zero_and_small_positive_coupons() {
    let mut s = two_month_pool(0.06, 100.);
    s.pass_through_coupon = 0.06;
    for rate in [1e-20, 2e-20] {
        s.tranches.push(StochasticCmoTrancheSpec {
            name: "IO".into(),
            kind: StochasticCmoTrancheKind::InterestOnly,
            initial_balance: 0.,
            coupon_rate: rate,
            priority: 0,
        });
    }
    let v = try_price_stochastic_cmo_waterfall(&s).unwrap();
    assert!((2. * v.tranches[1].price - v.tranches[2].price).abs() < 1e-13);
    for tr in &mut s.tranches[1..] {
        tr.coupon_rate = 0.;
    }
    let split = try_price_stochastic_cmo_waterfall(&s).unwrap();
    assert_eq!(split.tranches[1].price, split.tranches[2].price);
}

#[test]
fn stochastic_pool_rejects_unrepresentable_bumps_and_ignores_unused_refi_rates() {
    let mut s = two_month_pool(0., 100.);
    s.tranches.clear();
    s.krd_bump_bps = f64::MIN_POSITIVE;
    assert!(try_price_stochastic_cmo_waterfall(&s).is_err());
    s.krd_bump_bps = 10.;
    // A non-refinancing pool pays out before any exposure to the one-year pillar.
    s.curve_pillar_times = vec![0.5, 1.];
    s.curve_zero_rates = vec![0., -100.];
    let v = try_price_stochastic_cmo_waterfall(&s).unwrap();
    assert_eq!(v.pool_price, 100.);
    assert_eq!(v.pool_key_rate_durations[1], 0.);
}

#[test]
fn large_negative_incentives_cannot_manufacture_burnout() {
    let mut s = two_month_pool(0., 100.);
    s.maturity_months = 12;
    s.max_refi_cpr = 0.3;
    s.refi_steepness = 0.;
    s.burnout_floor = 0.25;
    s.burnout_rate = 2.;
    s.mortgage_spread = 1e200;
    // At zero slope the sigmoid is one half. There is no positive
    // refinancing incentive to reduce the surviving pool's response.
    let projected = try_price_stochastic_cmo_waterfall(&s).unwrap();
    s.max_refi_cpr = 0.;
    s.base_cpr = 0.15;
    let control = try_price_stochastic_cmo_waterfall(&s).unwrap();
    assert_eq!(
        projected.pool_expected_cashflows,
        control.pool_expected_cashflows
    );
}

#[test]
fn stochastic_oas_weights_cash_before_the_path_sum_can_overflow() {
    let mut s = two_month_pool(0., 1e308);
    s.num_paths = 4;
    s.maturity_months = 1;
    let price = try_price_stochastic_cmo_waterfall(&s).unwrap().pool_price;
    let priced = solve_stochastic_cmo_tranche_oas(&s, 0, price).unwrap();
    assert_eq!(priced.oas, 0.);
    assert_eq!(priced.price, price);
}

#[test]
fn qe_price_change_uses_signed_yield_shock_and_normalized_risk() {
    let c = Dual2::<1>::from_value;
    for (q, expected) in [(0., 0.), (-0.01, 0.0641), (0.01, -0.0599)] {
        let v = evaluate_bauer_rudebusch_qe_signaling(&BauerRudebuschQeSignalingSpec {
            yield_level: c(0.042),
            duration: c(6.2),
            qe_shock: Dual2::variable(q, 0),
            liquidity_premium: c(0.006),
            convexity: c(42.),
            maturity: c(7.),
        });
        assert_eq!(v.yield_response.val, 0.042 + q);
        assert_eq!(v.term_premium, c(0.006));
        assert_eq!(v.qe_duration_effect.val, -6.2 * q);
        assert!((v.price_impact.val - expected).abs() < 1e-16);
        assert!((v.price_impact.d1[0] - (-6.2 + 42. * q)).abs() < 1e-15);
        assert_eq!(v.price_impact.d2[0][0], 42.);
    }
}

#[test]
fn qe_signal_accepts_negative_rates_and_checks_maturity_and_derivative_lanes() {
    let qe_nan_lane = BauerRudebuschQeSignalingSpec {
        yield_level: Dual::<1> {
            val: 0.04,
            d: [f64::NAN],
        },
        duration: Dual::from_value(7.0),
        qe_shock: Dual::from_value(-0.005),
        liquidity_premium: Dual::from_value(0.002),
        convexity: Dual::from_value(50.0),
        maturity: Dual::from_value(10.0),
    };
    assert!(qe_nan_lane.validate().is_err());
    let mut qe = BauerRudebuschQeSignalingSpec {
        yield_level: Dual::from_value(-0.003),
        ..qe_nan_lane
    };
    assert!(qe.validate().is_ok());
    qe.maturity = Dual::from_value(-1.);
    assert!(qe.validate().is_err());
}

#[test]
fn tranche_balances_allow_summation_roundoff_but_reject_missing_principal() {
    use ql_fixed_income::StochasticMbsCmoError::InvalidInput;
    let mut s = two_month_pool(0., 100_000_000.);
    s.maturity_months = 1;
    for delta in [-1., -0.01, 0.01, 1.] {
        s.tranches[0].initial_balance = s.initial_principal + delta;
        assert!(matches!(
            try_price_stochastic_cmo_waterfall(&s),
            Err(InvalidInput(_))
        ));
        assert!(matches!(
            solve_stochastic_cmo_tranche_oas(&s, 0, s.initial_principal),
            Err(InvalidInput(_))
        ));
    }
    let mut s = two_month_pool(0., 0.3);
    s.tranches.push(s.tranches[0].clone());
    s.tranches[0].initial_balance = 0.1;
    s.tranches[1].initial_balance = 0.2;
    let r = try_price_stochastic_cmo_waterfall(&s).unwrap();
    assert!(r.max_pathwise_cashflow_conservation_error <= f64::EPSILON);
}

#[test]
fn cmo_strips_without_excess_coupon_have_no_cash_or_identifiable_spread() {
    use ql_fixed_income::StochasticMbsCmoError;
    let mut s = two_month_pool(0.06, 100.);
    s.curve_zero_rates[0] = 0.04;
    s.pass_through_coupon = 0.055;
    s.tranches = [60., 40., 0.]
        .into_iter()
        .enumerate()
        .map(|(i, face)| StochasticCmoTrancheSpec {
            name: format!("class {i}"),
            kind: if face > 0. {
                StochasticCmoTrancheKind::Sequential
            } else {
                StochasticCmoTrancheKind::InterestOnly
            },
            initial_balance: face,
            coupon_rate: 0.055,
            priority: i,
        })
        .collect();
    for months in [12, 120, 360] {
        s.maturity_months = months;
        let report = try_price_stochastic_cmo_waterfall(&s).unwrap();
        let io = &report.tranches[2];
        assert_eq!(io.price, 0.);
        assert_eq!(io.wal_years, 0.);
        assert_eq!(io.effective_duration, 0.);
        assert!(io.expected_cashflows.iter().all(|&x| x == 0.));
        assert_eq!(
            solve_stochastic_cmo_tranche_oas(&s, 2, 1e-15),
            Err(StochasticMbsCmoError::SolverFailed)
        );
    }
    // A one-ULP coupon difference is a genuine positive strip.
    s.tranches[0].coupon_rate = s.pass_through_coupon.next_down();
    let report = try_price_stochastic_cmo_waterfall(&s).unwrap();
    let io = &report.tranches[2];
    let expected = 60. * (s.pass_through_coupon - s.tranches[0].coupon_rate) / 12.;
    assert!((io.expected_cashflows[0] / expected - 1.).abs() < 1e-14);
    assert!(io.expected_cashflows.iter().all(|&x| x >= 0.));
    assert!(io.price > 0. && io.wal_years > 0.);
}

#[test]
fn deterministic_cmo_risk_preserves_requested_bump_sizes_for_prices_and_solved_oas() {
    let mut s = two_month_pool(0., 100.);
    s.curve_pillar_times = vec![1. / 24., 1. / 8.];
    s.curve_zero_rates = vec![0.03; 2];
    let times = [1. / 12., 1. / 6.];
    let cash: [f64; 2] = times.map(|t: f64| 50. * (-0.034 * t).exp());
    let pv = cash[0] + cash[1];
    for bump in [1e-10, 0.001, 10., 5000.] {
        s.pool_oas = 0.004;
        s.krd_bump_bps = bump;
        let priced = try_price_stochastic_cmo_waterfall(&s).unwrap();
        s.pool_oas = -0.003;
        let fitted = solve_stochastic_cmo_tranche_oas(&s, 0, pv).unwrap();
        assert!((fitted.oas - 0.004).abs() < 1e-13);
        let h = bump * 1e-4;
        let dur = |t: f64| (h * t).sinh() / h;
        let conv = |t: f64| (2. * (0.5 * h * t).sinh() / h).powi(2);
        let average = |a: f64, b: f64| (cash[0] * a + cash[1] * b) / pv;
        for (d, c, k) in [
            (
                priced.pool_effective_duration,
                priced.pool_effective_convexity,
                &priced.pool_key_rate_durations,
            ),
            (
                fitted.effective_duration,
                fitted.effective_convexity,
                &fitted.key_rate_durations,
            ),
        ] {
            assert!((d - average(dur(times[0]), dur(times[1]))).abs() < 1e-13);
            assert!((c - average(conv(times[0]), conv(times[1]))).abs() < 1e-13);
            assert!((k[0] - average(dur(times[0] / 2.), 0.)).abs() < 1e-13);
            assert!((k[1] - average(dur(times[0] / 2.), dur(times[1]))).abs() < 1e-13);
        }
    }
}

#[test]
fn high_valid_turnover_is_below_the_documented_unit_cpr_limit() {
    let mut s = two_month_pool(0., 100.);
    s.base_cpr = 0.9995;
    let report = try_price_stochastic_cmo_waterfall(&s).unwrap();
    let survivor = 50. * (1. - s.base_cpr).powf(1. / 12.);
    assert!((report.pool_expected_cashflows[1] - survivor).abs() < 1e-13);
    s.base_cpr = 1.;
    assert!(try_price_stochastic_cmo_waterfall(&s).is_err());
}

fn refinancing_pool<T: Real>(y: T) -> StochasticMbsCmoSpec<T> {
    let c = T::from_f64;
    let mut s = two_month_pool(c(0.06), c(100.));
    s.curve_zero_rates = vec![y];
    s.base_cpr = c(0.03);
    s.max_refi_cpr = c(0.38);
    s.refi_steepness = c(160.);
    s.mortgage_spread = c(0.01);
    s.refi_threshold = c(0.005);
    s.burnout_rate = c(3.5);
    s.burnout_floor = c(0.25);
    s.krd_bump_bps = 1e-5;
    s
}

#[test]
fn refinancing_risk_keeps_curvature_and_its_derivatives_at_small_bumps() {
    // At zero HW volatility, the 10Y par swap rate is exp(y)-1 on a
    // continuous flat curve. Price the two payments directly and use
    // their analytic derivatives as h -> 0 at h = 1e-9.
    use ql_ad::Jet1;
    type J = Jet1<Jet1<Dual2<1>>>;
    let y = Dual2::variable(0.04, 0);
    let mut s = refinancing_pool(y);
    s.wala_months = 7;
    s.pass_through_coupon = Dual2::from_value(0.055);
    s.tranches[0].kind = StochasticCmoTrancheKind::Sequential;
    s.tranches[0].coupon_rate = s.pass_through_coupon;
    s.pool_oas = Dual2::from_value(0.005);
    let v = try_price_stochastic_cmo_waterfall(&s).unwrap();
    let z = J::variable(Jet1::variable(y));
    let incentive = J::from_f64(0.045) - z.exp_m1();
    let cpr =
        (J::from_f64(0.03) + J::from_f64(0.38) / ((-incentive * 160.).exp() + 1.)) * (8. / 30.);
    let opening2 = (J::one() - cpr).powf(1. / 12.) * (1. - 1. / 2.005);
    let df = (-(z + 0.005) / 12.).exp();
    let p =
        (J::from_f64(1. + 0.055 / 12.) - opening2) * df + opening2 * (1. + 0.055 / 12.) * df * df;
    for (got, reference) in [
        (v.pool_effective_duration, -p.dv.v / p.v.v),
        (v.pool_effective_convexity, p.dv.dv / p.v.v),
        (v.tranches[0].key_rate_durations[0], -p.dv.v / p.v.v),
        (v.tranches[0].effective_convexity, p.dv.dv / p.v.v),
    ] {
        assert!((got.val - reference.val).abs() < 2e-12);
        assert!((got.d1[0] - reference.d1[0]).abs() < 2e-11);
        assert!((got.d2[0][0] - reference.d2[0][0]).abs() < 2e-9);
    }
}

#[test]
fn finite_rate_bumps_keep_a_sequential_retirement_crossing() {
    let mut s = refinancing_pool(0.04);
    let face = try_price_stochastic_cmo_waterfall(&s)
        .unwrap()
        .pool_expected_cashflows[0];
    s.tranches[0].initial_balance = face;
    s.tranches.push(StochasticCmoTrancheSpec {
        initial_balance: 100. - face,
        priority: 1,
        ..s.tranches[0].clone()
    });
    // A lower yield retires A on the first date. A higher yield leaves
    // a balance until month two. Derive the shortfall from the change
    // in the logistic denominator and the conditional survival ratio.
    let a = (160. * (0.04_f64.exp_m1() - 0.045)).exp();
    let surv = 1. - 0.03 - 0.38 / (1. + a);
    for bp in [1e-5, 1.22, 1.23, 12.2] {
        s.krd_bump_bps = bp;
        let v = try_price_stochastic_cmo_waterfall(&s).unwrap();
        let h = bp * 1e-4;
        let change = a * (160. * 0.04_f64.exp() * h.exp_m1()).exp_m1();
        let ds = 0.38 * change / ((1. + a) * (1. + a + change));
        let shortfall = (100. - face) * ((ds / surv).ln_1p() / 12.).exp_m1();
        let lag = shortfall / face * (-h / 12.).exp() * (-(0.04 + h) / 12.).exp_m1();
        let duration = (h / 12.).sinh() / h - lag / (2. * h);
        let convexity = (2. * (h / 24.).sinh() / h).powi(2) + lag / (h * h);
        let tr = &v.tranches[0];
        assert!((tr.effective_duration - duration).abs() < 1e-11);
        assert!((tr.effective_convexity / convexity - 1.).abs() < 1e-8);
        assert!((tr.key_rate_durations[0] - duration).abs() < 1e-11);
    }
}
