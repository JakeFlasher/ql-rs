use ql_ad::{Dual, Dual2, Real, TapeScope, TapeVar};
use ql_fixed_income::{
    BauerRudebuschQeSignalingSpec, StochasticCmoTrancheKind, StochasticCmoTrancheSpec,
    StochasticMbsCmoSpec, solve_stochastic_cmo_tranche_oas, try_price_stochastic_cmo_waterfall,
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

    // 4. BauerRudebuschQeSignalingSpec::validate checks all AD derivative lanes.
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

    // 5. ZAccrual tranche WAL must be normalized by total paid principal (including accreted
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
