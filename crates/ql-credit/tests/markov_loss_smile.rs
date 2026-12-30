use ql_ad::{Dual, Dual2, Real, TapeScope, TapeVar};
use ql_credit::{
    BaseCorrelationCopulaKind, DatedSyntheticTranche, DownturnLgdSpec, ForwardTrancheConvention,
    LocalIntensitySlice, LossAggregationMethod, MAX_MARKOV_MC_EVENTS_PER_PATH,
    MarkovCdoTrancheSpec, MarkovCdxOptionQuote, MarkovCdxOptionSmileSpec, MarkovDiscountCurve,
    MarkovEtlSliceTarget, MarkovIndexCdsSpec, MarkovLossBaseSpec, MarkovLossSmileError,
    MarkovLossSmileModel, MarkovLossSolverConfig, MarkovMcConfig, MarkovMcMode, MarkovOptionSide,
    MarkovProtectionTiming, MarkovSliceCalibrationConfig, MarkovSmileCalibrationConfig,
    MarkovTimeIntegrator, MarkovTrancheSwaptionSpec, ProtectionSide, SpreadFactorLink,
    SpreadFactorParams, SyntheticTrancheTerms, TrancheError, TrancheGrid, TrancheHistory,
    TrancheLossLaw, TranchePremiumTiming, TrancheProtectionTiming,
    calibrate_arbitrage_free_etl_surface, calibrate_markov_cdx_option_smile,
    calibrate_markov_local_contagion_slices, evaluate_markov_backward_terminal,
    invert_bachelier_spread_implied_vol, invert_black_spread_implied_vol, price_markov_cdo_tranche,
    price_markov_cdx_option_smile, price_markov_index_cds, price_markov_tranche_swaption,
    simulate_markov_loss_mc, solve_markov_loss_distribution,
    solve_markov_loss_distributions_at_times,
};
use ql_curves::{FixedCouponPeriod, FlatForwardCurve, SwapValuationDates};
use ql_time::{Date, DayCounter};

// ============================================================================
// Test Helpers
// ============================================================================

fn exact_binomial_pmf(n_pool: usize, lambda0: f64, horizon: f64) -> Vec<f64> {
    let q = -(-lambda0 * horizon).exp_m1();
    let s = (-lambda0 * horizon).exp();
    let mut pmf = vec![0.0; n_pool + 1];
    // Log-space binomial probabilities avoid overflow for N = 125..250.
    let mut log_fact = vec![0.0; n_pool + 1];
    for k in 1..=n_pool {
        log_fact[k] = log_fact[k - 1] + (k as f64).ln();
    }
    for (n, slot) in pmf.iter_mut().enumerate() {
        let log_c = log_fact[n_pool] - log_fact[n] - log_fact[n_pool - n];
        let log_p = if n == 0 {
            (n_pool as f64) * s.ln()
        } else if n == n_pool {
            (n_pool as f64) * q.ln()
        } else {
            log_c + (n as f64) * q.ln() + ((n_pool - n) as f64) * s.ln()
        };
        *slot = log_p.exp();
    }
    pmf
}

struct ExactBinomialTrancheLaw {
    as_of: Date,
    pool_size: usize,
    lambda0: f64,
    recovery: f64,
}

impl TrancheLossLaw<f64> for ExactBinomialTrancheLaw {
    fn reference_date(&self) -> Date {
        self.as_of
    }
    fn expected_layer_loss(&self, date: Date, a: f64, d: f64) -> Result<f64, TrancheError> {
        let t = f64::from(date.days() - self.as_of.days()) / 365.0;
        let pmf = exact_binomial_pmf(self.pool_size, self.lambda0, t);
        let ell = (1.0 - self.recovery) / self.pool_size as f64;
        let etl: f64 = pmf
            .iter()
            .enumerate()
            .map(|(n, &p)| {
                let l = n as f64 * ell;
                p * ((l - a).max(0.0) - (l - d).max(0.0))
            })
            .sum();
        Ok(etl)
    }
}

fn quarterly_times(start: f64, end: f64) -> Vec<f64> {
    let steps = ((end - start) * 4.0).round() as usize;
    (1..=steps).map(|k| start + 0.25 * k as f64).collect()
}

fn rich_2d_model(pool_size: usize) -> MarkovLossSmileModel<f64> {
    let rates_s1: Vec<f64> = (0..pool_size)
        .map(|n| 0.011 * (1.0 + 1.8 * (n as f64 / pool_size as f64)))
        .collect();
    let rates_s2: Vec<f64> = (0..pool_size)
        .map(|n| 0.014 * (1.0 + 2.4 * (n as f64 / pool_size as f64)))
        .collect();
    MarkovLossSmileModel {
        pool_size,
        spread_factor: SpreadFactorParams {
            mean_reversion: 0.45,
            volatility: 0.42,
            default_jump: 0.14,
            initial_factor: 0.0,
            link: SpreadFactorLink::Exponential,
        },
        downturn_lgd: DownturnLgdSpec {
            r_min: 0.15,
            r_max: 0.55,
            alpha_r: 0.50,
            beta_n: 4.0,
        },
        slices: vec![
            LocalIntensitySlice {
                maturity: 2.0,
                rates_by_default_count: rates_s1,
            },
            LocalIntensitySlice {
                maturity: 5.0,
                rates_by_default_count: rates_s2,
            },
        ],
    }
}

// ============================================================================
// Test 1: Homogeneous Binomial Limit & DatedSyntheticTranche Parity
// ============================================================================

#[test]
fn test_01_homogeneous_binomial_limit_and_dated_synthetic_tranche_parity() {
    let n_pool = 125usize;
    let lambda0 = 0.015_f64;
    let recovery = 0.40_f64;
    let horizon = 5.0_f64;
    let model = MarkovLossSmileModel::homogeneous_binomial(n_pool, lambda0, recovery, horizon);

    // 1A. 1D pure-birth solver matches exact closed-form binomial PMF to < 1e-12 across all n,
    //     and pure Lawson-Swayne DIRK2 preserves unit mass to < 1e-14 with strict positivity.
    let cfg_1d = MarkovLossSolverConfig::pure_birth_1d(20);
    let snap_1d = solve_markov_loss_distribution(&model, horizon, &cfg_1d).unwrap();
    let exact = exact_binomial_pmf(n_pool, lambda0, horizon);

    assert!(
        (snap_1d.total_mass - 1.0).abs() < 5e-13,
        "unit mass error: {:.3e}",
        (snap_1d.total_mass - 1.0).abs()
    );
    assert!(
        snap_1d.min_probability >= -1e-18,
        "unexpected negative probability: {:.3e}",
        snap_1d.min_probability
    );
    let max_pmf_err = snap_1d
        .default_count_pmf
        .iter()
        .zip(exact.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        max_pmf_err < 1e-12,
        "1D homogeneous binomial PMF max error {max_pmf_err:.3e} >= 1e-12"
    );

    let cfg_dirk2 = MarkovLossSolverConfig {
        x_grid_points: 1,
        time_steps_per_year: 48,
        integrator: MarkovTimeIntegrator::LawsonSwayneDirk2,
        ..Default::default()
    };
    let snap_dirk2 = solve_markov_loss_distribution(&model, horizon, &cfg_dirk2).unwrap();
    assert!(
        (snap_dirk2.total_mass - 1.0).abs() < 1e-13,
        "DIRK2 unit mass error: {:.3e}",
        (snap_dirk2.total_mass - 1.0).abs()
    );
    assert!(snap_dirk2.min_probability >= 0.0);

    // 1B. Full 2D spatial grid (M_x = 11) with sigma_X = 0, gamma_J = 0 recovers the exact same PMF.
    let cfg_2d_det = MarkovLossSolverConfig {
        x_grid_points: 11,
        time_steps_per_year: 24,
        integrator: MarkovTimeIntegrator::LawsonSwayneDirk2Richardson4,
        ..Default::default()
    };
    let snap_2d = solve_markov_loss_distribution(&model, horizon, &cfg_2d_det).unwrap();
    let max_pmf_err_2d = snap_2d
        .default_count_pmf
        .iter()
        .zip(exact.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        max_pmf_err_2d < 1e-12,
        "2D deterministic binomial PMF max error {max_pmf_err_2d:.3e} >= 1e-12"
    );

    // 1C. Exact spot CDO tranche parity against `DatedSyntheticTranche` across standard tranches
    //     both with and without accrual-on-default.
    let as_of = Date::from_ymd(2025, 1, 2).unwrap();
    let rate = 0.035_f64;
    let dc = DayCounter::Act365Fixed;
    let flat_curve = FlatForwardCurve::new(as_of, rate);
    let markov_disc = MarkovDiscountCurve::Flat { rate };
    let val_dates = SwapValuationDates {
        settlement: as_of,
        npv_date: as_of,
        include_settlement_payments: true,
    };
    let history = TrancheHistory::new(as_of, 100.0, vec![]).unwrap();
    let law = ExactBinomialTrancheLaw {
        as_of,
        pool_size: n_pool,
        lambda0,
        recovery,
    };

    // 3-year schedule with exact 91/91/91/92-day quarters and monthly cell knots aligned identically
    // between DatedSyntheticTranche (CellEnd) and Markov (StepEnd).
    let quarter_days: Vec<i32> = (1..=12).map(|q| (q * 365) / 4).collect();
    let mut periods = Vec::with_capacity(quarter_days.len());
    let mut payment_times = Vec::with_capacity(quarter_days.len());
    let mut accrual_fractions = Vec::with_capacity(quarter_days.len());
    let mut prev_day = 0i32;
    for &d_end in &quarter_days {
        let frac = (d_end - prev_day) as f64 / 365.0;
        periods.push(FixedCouponPeriod {
            accrual_start: as_of.add_days(prev_day),
            accrual_end: as_of.add_days(d_end),
            reference_start: as_of.add_days(prev_day),
            reference_end: as_of.add_days(d_end),
            payment_date: as_of.add_days(d_end),
            fraction: frac,
        });
        payment_times.push(d_end as f64 / 365.0);
        accrual_fractions.push(frac);
        prev_day = d_end;
    }

    // Sub-monthly exact day knots shared by both engines.
    let knot_days: Vec<i32> = (1..=36).map(|m| (m * 365) / 12).collect();
    let dated_knots: Vec<Date> = knot_days.iter().map(|&d| as_of.add_days(d)).collect();
    let extra_time_knots: Vec<f64> = knot_days.iter().map(|&d| d as f64 / 365.0).collect();

    let mut cfg_match = MarkovLossSolverConfig::pure_birth_1d(1);
    cfg_match.protection_timing = MarkovProtectionTiming::StepEnd;
    cfg_match.extra_time_knots = extra_time_knots;

    let tranche_grid = TrancheGrid {
        protection: TrancheProtectionTiming::CellEnd,
        premium: TranchePremiumTiming::Scheduled,
        max_step_days: None,
        knots: &dated_knots,
    };

    for &accrual_on_default in &[false, true] {
        for &(a, d, spread, upfront) in &[
            (0.00, 0.03, 0.0500, 0.12),
            (0.03, 0.07, 0.0100, 0.02),
            (0.07, 0.10, 0.0100, 0.00),
            (0.10, 0.15, 0.0025, 0.00),
        ] {
            let dated_trade = DatedSyntheticTranche::from_periods(
                periods.clone(),
                dc.clone(),
                SyntheticTrancheTerms {
                    attachment: a,
                    detachment: d,
                    participation: 1.0,
                    side: ProtectionSide::Buyer,
                    protection_start: as_of,
                    protection_end: as_of.add_days(*quarter_days.last().unwrap()),
                    running_spread: spread,
                    upfront_fraction: upfront,
                    upfront_date: as_of,
                    accrual_on_default,
                },
            )
            .unwrap();
            let dated_val = dated_trade
                .price(&history, &law, &flat_curve, &dc, val_dates, tranche_grid)
                .unwrap();

            let markov_val = price_markov_cdo_tranche(
                &model,
                &MarkovCdoTrancheSpec {
                    side: ProtectionSide::Buyer,
                    notional: 100.0,
                    attachment: a,
                    detachment: d,
                    start_time: 0.0,
                    forward_convention: ForwardTrancheConvention::SpotAttachmentForwardWindow,
                    payment_times: payment_times.clone(),
                    accrual_fractions: accrual_fractions.clone(),
                    running_spread: spread,
                    upfront_fraction: upfront,
                    settles_accrual: accrual_on_default,
                },
                &markov_disc,
                &cfg_match,
            )
            .unwrap();

            assert!(
                (markov_val.protection_leg_pv - dated_val.projected_protection_pv).abs() < 1e-10,
                "[{a}-{d}] aod={accrual_on_default} prot mismatch: markov={:.12e} dated={:.12e}",
                markov_val.protection_leg_pv,
                dated_val.projected_protection_pv
            );
            assert!(
                (markov_val.scheduled_premium_pv - dated_val.scheduled_premium_pv).abs() < 1e-10,
                "[{a}-{d}] aod={accrual_on_default} sched prem mismatch"
            );
            assert!(
                (markov_val.accrual_on_default_pv - dated_val.accrual_on_default_pv).abs() < 1e-10,
                "[{a}-{d}] aod={accrual_on_default} AoD mismatch"
            );
            assert!(
                (markov_val.npv - dated_val.npv).abs() < 1e-10,
                "[{a}-{d}] aod={accrual_on_default} NPV mismatch: markov={:.12e} dated={:.12e}",
                markov_val.npv,
                dated_val.npv
            );
            assert!(
                (markov_val.fair_running_spread - dated_val.fair_running_spread.unwrap()).abs()
                    < 1e-10,
                "[{a}-{d}] aod={accrual_on_default} fair spread mismatch"
            );
        }
    }
}

// ============================================================================
// Test 2: Exact Discrete Tower Law & Payer-Receiver Put-Call Parity
// ============================================================================

#[test]
fn test_02_exact_discrete_tower_law_and_put_call_parity_cdx_and_tranche_swaptions() {
    let model = rich_2d_model(45);
    let discount = MarkovDiscountCurve::PiecewiseZero {
        pillar_times: vec![1.0, 3.0, 5.0],
        zero_rates: vec![0.032, 0.038, 0.042],
    };
    let cfg = MarkovLossSolverConfig {
        x_grid_points: 21,
        time_steps_per_year: 32,
        integrator: MarkovTimeIntegrator::LawsonSwayneDirk2,
        ..Default::default()
    };

    // 2A. Arbitrary non-linear 2D terminal payoff tower-law identity under BOTH integrators.
    let n_pool = model.pool_size;
    let m_x = cfg.x_grid_points;
    let terminal_payoff: Vec<f64> = (0..=n_pool)
        .flat_map(|n| {
            (0..m_x).map(move |j| {
                let x_proxy = (j as f64 - (m_x / 2) as f64) * 0.15;
                ((n as f64 / n_pool as f64) - 0.08).max(0.0) * (1.0 + 0.35 * x_proxy.tanh())
            })
        })
        .collect();
    for integrator in [
        MarkovTimeIntegrator::LawsonSwayneDirk2,
        MarkovTimeIntegrator::LawsonSwayneDirk2Richardson4,
    ] {
        let mut c = cfg.clone();
        c.integrator = integrator;
        let rep = evaluate_markov_backward_terminal(&model, &discount, 1.5, &terminal_payoff, &c)
            .unwrap();
        assert!(
            rep.tower_law_error < 1e-13,
            "{integrator:?} arbitrary terminal tower error {:.3e} >= 1e-13",
            rep.tower_law_error
        );
    }

    // 2B. Endogenous CDX option smile: exact put-call parity + exact tower law + positive skew.
    let expiry = 1.0_f64;
    let fwd_payments = quarterly_times(expiry, 5.0);
    let strikes = vec![0.0055, 0.0080, 0.0110, 0.0150, 0.0220];

    for &include_fep in &[true, false] {
        let smile = price_markov_cdx_option_smile(
            &model,
            &MarkovCdxOptionSmileSpec {
                expiry,
                payment_times: fwd_payments.clone(),
                accrual_fractions: Vec::new(),
                strikes: strikes.clone(),
                notional: 100.0,
                include_fep,
                settles_accrual: true,
            },
            &discount,
            &cfg,
        )
        .unwrap();

        assert!(smile.forward_spread > 0.0);
        if include_fep {
            assert!(smile.fep_pv > 0.0);
            assert!(smile.fep_adjusted_forward_spread > smile.forward_spread);
        } else {
            assert_eq!(smile.fep_pv, 0.0);
        }

        let mut black_vols = Vec::new();
        for pt in &smile.points {
            assert!(
                pt.put_call_parity_error.abs() < 1e-13,
                "CDX put-call parity error {:.3e} >= 1e-13 (K={}, fep={include_fep})",
                pt.put_call_parity_error,
                pt.strike_spread
            );
            assert!(
                pt.tower_law_error < 1e-13,
                "CDX tower law error {:.3e} >= 1e-13 (K={}, fep={include_fep})",
                pt.tower_law_error,
                pt.strike_spread
            );
            assert!(pt.payer_price >= 0.0 && pt.receiver_price >= 0.0);
            let b_iv = pt.black_implied_vol.expect("Black IV inside bounds");
            let n_iv = pt
                .bachelier_implied_vol
                .expect("Bachelier IV inside bounds");
            assert!(b_iv > 0.05 && b_iv < 5.0, "unexpected Black IV {b_iv}");
            assert!(n_iv > 1e-5 && n_iv < 1.0, "unexpected Bachelier IV {n_iv}");
            black_vols.push(b_iv);

            // Round-trip verify 1D-IFT Black implied vol against standalone inverter.
            let iv_check = invert_black_spread_implied_vol(
                MarkovOptionSide::Payer,
                smile.fep_adjusted_forward_spread,
                pt.strike_spread,
                smile.forward_rpv01,
                expiry,
                pt.payer_price,
            )
            .unwrap();
            assert!(
                (iv_check - b_iv).abs() < 1e-10,
                "payer vs OTM Black IV mismatch: {iv_check} vs {b_iv}"
            );
        }
        // Self-exciting default jump + downturn LGD + contagion induces positive right-tail skew.
        assert!(
            *black_vols.last().unwrap() > black_vols[0],
            "expected positive right-tail Black vol skew: {black_vols:?}"
        );
    }

    // 2C. European CDO tranche swaptions across strikes for BOTH forward conventions:
    //     exact discrete tower law (< 1e-13) + exact put-call parity (< 1e-13) +
    //     exact forward tranche pricer match (< 1e-13).
    let swaption_strikes = [0.008, 0.025, 0.055, 0.110];
    for convention in [
        ForwardTrancheConvention::SpotAttachmentForwardWindow,
        ForwardTrancheConvention::IncrementalLossReset,
    ] {
        for &(a, d) in &[(0.03, 0.07), (0.07, 0.15)] {
            for &strike in &swaption_strikes {
                let payer = price_markov_tranche_swaption(
                    &model,
                    &MarkovTrancheSwaptionSpec {
                        side: MarkovOptionSide::Payer,
                        notional: 100.0,
                        attachment: a,
                        detachment: d,
                        forward_convention: convention,
                        exercise_times: vec![expiry],
                        payment_times: fwd_payments.clone(),
                        accrual_fractions: Vec::new(),
                        strike_spread: strike,
                        strike_upfront_fraction: 0.0,
                        settles_accrual: true,
                    },
                    &discount,
                    &cfg,
                )
                .unwrap();
                let receiver = price_markov_tranche_swaption(
                    &model,
                    &MarkovTrancheSwaptionSpec {
                        side: MarkovOptionSide::Receiver,
                        notional: 100.0,
                        attachment: a,
                        detachment: d,
                        forward_convention: convention,
                        exercise_times: vec![expiry],
                        payment_times: fwd_payments.clone(),
                        accrual_fractions: Vec::new(),
                        strike_spread: strike,
                        strike_upfront_fraction: 0.0,
                        settles_accrual: true,
                    },
                    &discount,
                    &cfg,
                )
                .unwrap();

                let fwd_tranche = price_markov_cdo_tranche(
                    &model,
                    &MarkovCdoTrancheSpec {
                        side: ProtectionSide::Buyer,
                        notional: 100.0,
                        attachment: a,
                        detachment: d,
                        start_time: expiry,
                        forward_convention: convention,
                        payment_times: fwd_payments.clone(),
                        accrual_fractions: Vec::new(),
                        running_spread: strike,
                        upfront_fraction: 0.0,
                        settles_accrual: true,
                    },
                    &discount,
                    &cfg,
                )
                .unwrap();

                assert!(
                    payer.tower_law_error.unwrap() < 1e-13,
                    "payer tranche swaption tower error {:.3e} ({convention:?}, [{a},{d}], K={strike})",
                    payer.tower_law_error.unwrap()
                );
                assert!(
                    receiver.tower_law_error.unwrap() < 1e-13,
                    "receiver tranche swaption tower error {:.3e} ({convention:?}, [{a},{d}], K={strike})",
                    receiver.tower_law_error.unwrap()
                );
                let pcp_err = (payer.npv - receiver.npv) - fwd_tranche.npv;
                assert!(
                    pcp_err.abs() < 1e-13,
                    "tranche swaption put-call parity error {pcp_err:.3e} >= 1e-13 ({convention:?}, [{a},{d}], K={strike})"
                );
                assert!(
                    (payer.forward_tranche_swap_npv.unwrap() - fwd_tranche.npv).abs() < 1e-13,
                    "swaption forward swap NPV mismatch vs forward tranche pricer"
                );
            }
        }

        // 2D. Bermudan CDO tranche swaption early-exercise dominance & 1-date European equivalence.
        let berm_dates = vec![0.5, 1.0, 1.5, 2.0];
        let all_payments = quarterly_times(0.0, 5.0);
        let berm_payer = price_markov_tranche_swaption(
            &model,
            &MarkovTrancheSwaptionSpec {
                side: MarkovOptionSide::Payer,
                notional: 100.0,
                attachment: 0.03,
                detachment: 0.10,
                forward_convention: convention,
                exercise_times: berm_dates.clone(),
                payment_times: all_payments.clone(),
                accrual_fractions: Vec::new(),
                strike_spread: 0.045,
                strike_upfront_fraction: 0.0,
                settles_accrual: true,
            },
            &discount,
            &cfg,
        )
        .unwrap();
        assert_eq!(berm_payer.exercise_dates_count, 4);
        assert!(berm_payer.european_tower_npv.is_none());

        let mut max_euro = 0.0_f64;
        for &te in &berm_dates {
            let sub_payments: Vec<f64> = all_payments
                .iter()
                .copied()
                .filter(|&t| t > te + 1e-12)
                .collect();
            let euro = price_markov_tranche_swaption(
                &model,
                &MarkovTrancheSwaptionSpec {
                    side: MarkovOptionSide::Payer,
                    notional: 100.0,
                    attachment: 0.03,
                    detachment: 0.10,
                    forward_convention: convention,
                    exercise_times: vec![te],
                    payment_times: sub_payments,
                    accrual_fractions: Vec::new(),
                    strike_spread: 0.045,
                    strike_upfront_fraction: 0.0,
                    settles_accrual: true,
                },
                &discount,
                &cfg,
            )
            .unwrap();
            max_euro = max_euro.max(euro.npv);
        }
        assert!(
            berm_payer.npv >= max_euro - 1e-13,
            "Bermudan ({convention:?}) {:.8e} < max European {:.8e}",
            berm_payer.npv,
            max_euro
        );
    }
}

// ============================================================================
// Test 3: Contiguous Tranche Partition Completeness (Spot & Forward-Starting)
// ============================================================================

#[test]
fn test_03_contiguous_tranche_partition_completeness_spot_and_forward() {
    let model = rich_2d_model(60);
    let r_min = model.downturn_lgd.r_min;
    let max_det = 1.0 - r_min; // L_N <= 1 - R_min
    let partition = [
        (0.00, 0.03),
        (0.03, 0.07),
        (0.07, 0.10),
        (0.10, 0.15),
        (0.15, 0.30),
        (0.30, max_det),
    ];
    let discount = MarkovDiscountCurve::Flat { rate: 0.035 };
    let cfg = MarkovLossSolverConfig {
        x_grid_points: 21,
        time_steps_per_year: 24,
        ..Default::default()
    };

    // 3A. Spot partition (T_s = 0, T_m = 5.0).
    let spot_payments = quarterly_times(0.0, 5.0);
    let spot_idx = price_markov_index_cds(
        &model,
        &MarkovIndexCdsSpec {
            side: ProtectionSide::Buyer,
            notional: 100.0,
            start_time: 0.0,
            payment_times: spot_payments.clone(),
            accrual_fractions: Vec::new(),
            running_spread: 0.01,
            settles_accrual: true,
        },
        &discount,
        &cfg,
    )
    .unwrap();
    let (mut sum_spot_prot, mut sum_spot_etl) = (0.0, 0.0);
    for &(a, d) in &partition {
        let tr = price_markov_cdo_tranche(
            &model,
            &MarkovCdoTrancheSpec {
                side: ProtectionSide::Buyer,
                notional: 100.0,
                attachment: a,
                detachment: d,
                start_time: 0.0,
                forward_convention: ForwardTrancheConvention::SpotAttachmentForwardWindow,
                payment_times: spot_payments.clone(),
                accrual_fractions: Vec::new(),
                running_spread: 0.01,
                upfront_fraction: 0.0,
                settles_accrual: true,
            },
            &discount,
            &cfg,
        )
        .unwrap();
        sum_spot_prot += tr.protection_leg_pv;
        sum_spot_etl += tr.expected_tranche_loss_at_maturity;
    }
    assert!(
        (sum_spot_prot - spot_idx.protection_leg_pv).abs() < 1e-13,
        "spot partition prot mismatch: sum={sum_spot_prot:.14e} vs idx={:.14e}",
        spot_idx.protection_leg_pv
    );
    assert!(
        (sum_spot_etl - spot_idx.expected_loss_at_maturity).abs() < 1e-13,
        "spot partition ETL mismatch: sum={sum_spot_etl:.14e} vs idx={:.14e}",
        spot_idx.expected_loss_at_maturity
    );

    // 3B. Forward-starting partition (T_s = 1.0, T_m = 5.0) under BOTH conventions!
    let ts = 1.0_f64;
    let fwd_payments = quarterly_times(ts, 5.0);
    let fwd_idx = price_markov_index_cds(
        &model,
        &MarkovIndexCdsSpec {
            side: ProtectionSide::Buyer,
            notional: 100.0,
            start_time: ts,
            payment_times: fwd_payments.clone(),
            accrual_fractions: Vec::new(),
            running_spread: 0.01,
            settles_accrual: true,
        },
        &discount,
        &cfg,
    )
    .unwrap();
    let snap_ts = solve_markov_loss_distribution(&model, ts, &cfg).unwrap();
    let expected_fwd_index_loss =
        fwd_idx.expected_loss_at_maturity - snap_ts.expected_portfolio_loss;

    for convention in [
        ForwardTrancheConvention::SpotAttachmentForwardWindow,
        ForwardTrancheConvention::IncrementalLossReset,
    ] {
        let (mut sum_prot, mut sum_etl) = (0.0, 0.0);
        for &(a, d) in &partition {
            let tr = price_markov_cdo_tranche(
                &model,
                &MarkovCdoTrancheSpec {
                    side: ProtectionSide::Buyer,
                    notional: 100.0,
                    attachment: a,
                    detachment: d,
                    start_time: ts,
                    forward_convention: convention,
                    payment_times: fwd_payments.clone(),
                    accrual_fractions: Vec::new(),
                    running_spread: 0.01,
                    upfront_fraction: 0.0,
                    settles_accrual: true,
                },
                &discount,
                &cfg,
            )
            .unwrap();
            sum_prot += tr.protection_leg_pv;
            sum_etl += tr.expected_tranche_loss_at_maturity;
        }
        assert!(
            (sum_prot - fwd_idx.protection_leg_pv).abs() < 1e-13,
            "forward ({convention:?}) partition prot mismatch: sum={sum_prot:.14e} vs idx={:.14e}",
            fwd_idx.protection_leg_pv
        );
        assert!(
            (sum_etl - expected_fwd_index_loss).abs() < 1e-13,
            "forward ({convention:?}) partition ETL mismatch: sum={sum_etl:.14e} vs idx={expected_fwd_index_loss:.14e}"
        );
    }
}

// ============================================================================
// Test 4: Multi-Maturity [0-3%, 3-7%, 7-10%, 10-15%, 15-30%] ETL Repricing
//         & ArbitrageFreeEtlSurface Integration + IFT Sensitivity
// ============================================================================

#[test]
fn test_04_multi_maturity_etl_surface_calibration_and_arbitrage_free_etl_bridge() {
    let n_pool = 125usize;
    let detachments = [0.03, 0.07, 0.10, 0.15, 0.30];
    let maturities = [3.0_f64, 5.0, 7.0];

    // Build arbitrage-free multi-maturity ETL surfaces using ql-credit's own
    // `calibrate_arbitrage_free_etl_surface` (Gaussian base-correlation skew across 3Y/5Y/7Y).
    let as_of = Date::from_ymd(2025, 1, 2).unwrap();
    let flat_disc = FlatForwardCurve::new(as_of, 0.035);
    let base_rhos_by_mat = [
        [0.14, 0.23, 0.30, 0.39, 0.55],
        [0.16, 0.25, 0.32, 0.41, 0.57],
        [0.18, 0.27, 0.34, 0.43, 0.59],
    ];
    let hazards_by_mat = [0.011, 0.013, 0.015];

    let mut slice_targets = Vec::with_capacity(maturities.len());
    for (idx, &mat) in maturities.iter().enumerate() {
        let payment_times = quarterly_times(0.0, mat);
        let h = hazards_by_mat[idx];
        let issuers: Vec<ql_credit::InhomogeneousIssuerSpec<f64>> = (0..n_pool)
            .map(|_| {
                let crv = ql_credit::SurvivalProbabilityCurve::new(as_of, vec![mat], vec![h]);
                ql_credit::InhomogeneousIssuerSpec::from_survival_curve(1.0, 0.40, crv)
            })
            .collect();
        let method = LossAggregationMethod::MeanPreservingBucketing { buckets: 240 };
        let mut quotes = Vec::with_capacity(detachments.len());
        let mut prev_k = 0.0_f64;
        let mut prev_prot = 0.0_f64;
        let mut prev_ann = 0.0_f64;
        for (&k, &rho) in detachments.iter().zip(base_rhos_by_mat[idx].iter()) {
            let v = ql_credit::price_copula_cdo_tranche(
                &ql_credit::CopulaCdoTrancheSpec {
                    notional: k,
                    attachment: 0.0,
                    detachment: k,
                    running_spread: 0.01,
                    upfront: 0.0,
                    payment_times: payment_times.clone(),
                    accrual_fractions: Vec::new(),
                    settles_accrual: true,
                    side: ProtectionSide::Buyer,
                },
                &issuers,
                &ql_credit::FactorCopulaFamily::Gaussian {
                    loadings: vec![rho.sqrt()],
                },
                method,
                &flat_disc,
            )
            .unwrap();
            let mezz_prot = v.protection_leg_npv - prev_prot;
            let mezz_ann = v.risky_annuity - prev_ann;
            let fair_s = mezz_prot / mezz_ann;
            quotes.push(ql_credit::BaseTrancheMarketQuote {
                attachment: prev_k,
                detachment: k,
                running_spread: fair_s,
                upfront: 0.0,
            });
            prev_k = k;
            prev_prot = v.protection_leg_npv;
            prev_ann = v.risky_annuity;
        }
        let etl_surface = calibrate_arbitrage_free_etl_surface(
            &quotes,
            &issuers,
            BaseCorrelationCopulaKind::Gaussian,
            method,
            &flat_disc,
            &payment_times,
            &[],
            true,
        )
        .unwrap();
        let target =
            MarkovEtlSliceTarget::from_arbitrage_free_etl_surface(&etl_surface, &detachments, true)
                .unwrap();
        slice_targets.push(target);
    }

    // Calibrate the 2D BSLP model with diffusive spread factor + jump + Krekel downturn LGD.
    let base = MarkovLossBaseSpec {
        pool_size: n_pool,
        spread_factor: SpreadFactorParams {
            mean_reversion: 0.40,
            volatility: 0.35,
            default_jump: 0.08,
            initial_factor: 0.0,
            link: SpreadFactorLink::Exponential,
        },
        downturn_lgd: DownturnLgdSpec {
            r_min: 0.15,
            r_max: 0.50,
            alpha_r: 0.60,
            beta_n: 3.0,
        },
    };
    let cal_cfg = MarkovSliceCalibrationConfig {
        solver: MarkovLossSolverConfig {
            x_grid_points: 17,
            time_steps_per_year: 16,
            ..Default::default()
        },
        residual_tol: 1e-10,
        ..Default::default()
    };

    let rep = calibrate_markov_local_contagion_slices(&base, &slice_targets, &cal_cfg).unwrap();
    assert!(
        rep.max_abs_error < 1e-10,
        "multi-maturity ETL calibration max_abs_error {:.3e} >= 1e-10",
        rep.max_abs_error
    );
    assert!(rep.jacobian_condition_number.is_finite() && rep.jacobian_condition_number < 1e8);

    // Independently reprice every mezzanine tranche [0-3, 3-7, 7-10, 10-15, 15-30] & index EL
    // at 3Y, 5Y, and 7Y via forward Fokker-Planck!
    let snaps = solve_markov_loss_distributions_at_times(
        &rep.calibrated_model,
        &maturities,
        &cal_cfg.solver,
    )
    .unwrap();
    for (k, (snap, tgt)) in snaps.iter().zip(slice_targets.iter()).enumerate() {
        assert!((snap.total_mass - 1.0).abs() < 1e-13);
        assert!(snap.min_probability >= -1e-16);
        let mut prev_k = 0.0_f64;
        let mut prev_base_tgt = 0.0_f64;
        for (&det, &base_tgt) in tgt
            .detachments
            .iter()
            .zip(tgt.base_expected_tranche_losses.iter())
        {
            let model_mezz = snap.expected_tranche_loss(prev_k, det);
            let target_mezz = base_tgt - prev_base_tgt;
            assert!(
                (model_mezz - target_mezz).abs() < 1e-10,
                "slice {k} [{prev_k:.2}-{det:.2}] mezz ETL repricing err {:.3e}",
                (model_mezz - target_mezz).abs()
            );
            prev_k = det;
            prev_base_tgt = base_tgt;
        }
        let idx_tgt = tgt.index_expected_loss.unwrap();
        assert!(
            (snap.expected_portfolio_loss - idx_tgt).abs() < 1e-10,
            "slice {k} index EL repricing err {:.3e}",
            (snap.expected_portfolio_loss - idx_tgt).abs()
        );
    }

    // Verify IftSystemSensitivity Jacobian dTheta/dQ against central FD on slice 0 bucket 0.
    let dth_dq = rep.ift_sensitivity.jacobian_dtheta_dq();
    let eps = 1e-6_f64;
    let mut sl_p = slice_targets.clone();
    let mut sl_m = slice_targets.clone();
    sl_p[0].base_expected_tranche_losses[0] += eps;
    sl_m[0].base_expected_tranche_losses[0] -= eps;
    let rp = calibrate_markov_local_contagion_slices(&base, &sl_p, &cal_cfg).unwrap();
    let rm = calibrate_markov_local_contagion_slices(&base, &sl_m, &cal_cfg).unwrap();
    let fd_col0: Vec<f64> = rp
        .knot_log_intensities
        .iter()
        .flatten()
        .zip(rm.knot_log_intensities.iter().flatten())
        .map(|(a, b)| (a - b) / (2.0 * eps))
        .collect();
    for (row, &fd_val) in fd_col0.iter().enumerate() {
        let ift_val = dth_dq[(row, 0)];
        let tol = 5e-6 * fd_val.abs().max(1.0);
        assert!(
            (ift_val - fd_val).abs() < tol,
            "IFT dTheta[{row}]/dQ[0] mismatch: ift={ift_val:.8e} fd={fd_val:.8e}"
        );
    }
    // The two LU factorizations pivot independently. Compare the shared
    // entry at its own scale, then check every equation of both solves.
    use nalgebra::DVector;
    let p_tot = dth_dq.nrows();
    let mut unit = DVector::zeros(p_tot);
    unit[0] = 1.0;
    let ift = &rep.ift_sensitivity;
    let jvp = DVector::from_vec(ift.jvp(unit.as_slice()));
    let vjp = DVector::from_vec(ift.vjp(unit.as_slice()));
    let reference = dth_dq[(0, 0)];
    for actual in [jvp[0], vjp[0]] {
        assert!((actual - reference).abs() <= 4.0 * f64::EPSILON * reference.abs());
    }
    // These calibration residuals have J_q = -I, so both right-hand sides are e_0.
    let tol = p_tot as f64 * f64::EPSILON;
    assert!((&ift.j_theta * jvp - &unit).amax() <= tol);
    assert!((ift.j_theta.transpose() * vjp - &unit).amax() <= tol);
}

// ============================================================================
// Test 5: CDX Option Smile Calibration of (sigma_X, gamma_J) + Joint ETL
// ============================================================================

#[test]
fn test_05_cdx_option_smile_calibration_sigma_gamma_with_joint_etl_and_ift() {
    let true_model = rich_2d_model(40);
    let discount = MarkovDiscountCurve::Flat { rate: 0.03 };
    let expiry = 1.0_f64;
    let fwd_payments = quarterly_times(expiry, 5.0);
    let solver_cfg = MarkovLossSolverConfig {
        x_grid_points: 19,
        time_steps_per_year: 20,
        positivity_cfl_cap: None,
        ..Default::default()
    };

    // Generate exact synthetic CDX option quotes (overdetermined: 3 quotes for 2 params)
    // and 2-maturity ETL slice targets from true_model.
    let strikes = vec![0.0065, 0.0110, 0.0185];
    let true_smile = price_markov_cdx_option_smile(
        &true_model,
        &MarkovCdxOptionSmileSpec {
            expiry,
            payment_times: fwd_payments.clone(),
            accrual_fractions: Vec::new(),
            strikes: strikes.clone(),
            notional: 100.0,
            include_fep: true,
            settles_accrual: true,
        },
        &discount,
        &solver_cfg,
    )
    .unwrap();
    let quotes: Vec<MarkovCdxOptionQuote<f64>> = vec![
        MarkovCdxOptionQuote {
            side: MarkovOptionSide::Receiver,
            strike_spread: strikes[0],
            target_price: true_smile.points[0].receiver_price,
            weight: 1.0,
        },
        MarkovCdxOptionQuote {
            side: MarkovOptionSide::Payer,
            strike_spread: strikes[1],
            target_price: true_smile.points[1].payer_price,
            weight: 1.0,
        },
        MarkovCdxOptionQuote {
            side: MarkovOptionSide::Payer,
            strike_spread: strikes[2],
            target_price: true_smile.points[2].payer_price,
            weight: 1.0,
        },
    ];

    let mut init_model = true_model.clone();
    init_model.spread_factor.volatility = 0.28;
    init_model.spread_factor.default_jump = 0.06;

    let cal_cfg = MarkovSmileCalibrationConfig {
        slice_cfg: MarkovSliceCalibrationConfig {
            solver: solver_cfg.clone(),
            ..Default::default()
        },
        residual_tol: 1e-10,
        grad_tol: 1e-10,
        ..Default::default()
    };

    // 5A. Standalone calibration of (sigma_X, gamma_J) to CDX option smile.
    let rep = calibrate_markov_cdx_option_smile(
        &init_model,
        expiry,
        &fwd_payments,
        &[],
        100.0,
        true,
        true,
        &quotes,
        &discount,
        None,
        &cal_cfg,
    )
    .unwrap();
    assert!(
        (rep.calibrated_volatility - true_model.spread_factor.volatility).abs() < 1e-7,
        "sigma_X recovery err: {:.3e}",
        (rep.calibrated_volatility - true_model.spread_factor.volatility).abs()
    );
    assert!(
        (rep.calibrated_default_jump - true_model.spread_factor.default_jump).abs() < 1e-7,
        "gamma_J recovery err: {:.3e}",
        (rep.calibrated_default_jump - true_model.spread_factor.default_jump).abs()
    );
    assert!(rep.option_max_abs_error < 1e-9);

    // 5B. Coupled calibration: simultaneously reprice 2-maturity ETL slices AND CDX option smile!
    let true_snaps =
        solve_markov_loss_distributions_at_times(&true_model, &[2.0, 5.0], &solver_cfg).unwrap();
    let dets = [0.04, 0.10];
    let etl_slices: Vec<MarkovEtlSliceTarget<f64>> = true_snaps
        .iter()
        .map(|s| MarkovEtlSliceTarget {
            maturity: s.time,
            detachments: dets.to_vec(),
            base_expected_tranche_losses: dets
                .iter()
                .map(|&k| s.expected_base_tranche_loss(k))
                .collect(),
            index_expected_loss: Some(s.expected_portfolio_loss),
        })
        .collect();
    // Re-generate option quotes from the bucketed slice model at true (sigma_X, gamma_J)
    // so the joint target is exactly attainable!
    let base_true = MarkovLossBaseSpec {
        pool_size: true_model.pool_size,
        spread_factor: true_model.spread_factor,
        downturn_lgd: true_model.downturn_lgd,
    };
    let bucket_true =
        calibrate_markov_local_contagion_slices(&base_true, &etl_slices, &cal_cfg.slice_cfg)
            .unwrap()
            .calibrated_model;
    let smile_joint_true = price_markov_cdx_option_smile(
        &bucket_true,
        &MarkovCdxOptionSmileSpec {
            expiry,
            payment_times: fwd_payments.clone(),
            accrual_fractions: Vec::new(),
            strikes: strikes.clone(),
            notional: 100.0,
            include_fep: true,
            settles_accrual: true,
        },
        &discount,
        &solver_cfg,
    )
    .unwrap();
    let joint_quotes = vec![
        MarkovCdxOptionQuote {
            side: MarkovOptionSide::Receiver,
            strike_spread: strikes[0],
            target_price: smile_joint_true.points[0].receiver_price,
            weight: 1.0,
        },
        MarkovCdxOptionQuote {
            side: MarkovOptionSide::Payer,
            strike_spread: strikes[1],
            target_price: smile_joint_true.points[1].payer_price,
            weight: 1.0,
        },
        MarkovCdxOptionQuote {
            side: MarkovOptionSide::Payer,
            strike_spread: strikes[2],
            target_price: smile_joint_true.points[2].payer_price,
            weight: 1.0,
        },
    ];
    let joint_rep = calibrate_markov_cdx_option_smile(
        &init_model,
        expiry,
        &fwd_payments,
        &[],
        100.0,
        true,
        true,
        &joint_quotes,
        &discount,
        Some(&etl_slices),
        &cal_cfg,
    )
    .unwrap();
    assert!(
        joint_rep.slice_max_abs_error.unwrap() < 1e-10,
        "joint slice ETL err {:.3e}",
        joint_rep.slice_max_abs_error.unwrap()
    );
    assert!(
        joint_rep.option_max_abs_error < 1e-9,
        "joint option err {:.3e}",
        joint_rep.option_max_abs_error
    );
    assert!((joint_rep.calibrated_volatility - true_model.spread_factor.volatility).abs() < 1e-6);
    assert!(
        (joint_rep.calibrated_default_jump - true_model.spread_factor.default_jump).abs() < 1e-6
    );
}

// ============================================================================
// Test 6: Companion Gillespie CTMC & Continuous Jump-Diffusion MC Parity (< 2 SE)
// ============================================================================

#[test]
fn test_06_gillespie_ctmc_and_continuous_jump_diffusion_mc_parity() {
    let model = rich_2d_model(50);
    let ts = 1.0_f64;
    let horizon = 3.0_f64;
    let tranches = vec![(0.00, 0.05), (0.05, 0.15), (0.15, 0.35)];
    let solver_cfg = MarkovLossSolverConfig {
        x_grid_points: 25,
        time_steps_per_year: 24,
        integrator: MarkovTimeIntegrator::LawsonSwayneDirk2Richardson4,
        ..Default::default()
    };

    // 6A. Exact Gillespie CTMC parity (< 2 SE on every moment, spot tranche, and forward tranche).
    let mc = simulate_markov_loss_mc(
        &model,
        &MarkovMcConfig {
            mode: MarkovMcMode::ExactCtmcGillespie,
            num_paths: 150_000,
            seed: 2026_0501,
            horizon,
            forward_start_time: Some(ts),
            tranches: tranches.clone(),
            solver_cfg: solver_cfg.clone(),
            max_events_per_path: 200_000,
        },
    )
    .unwrap();

    let snap_t = solve_markov_loss_distribution(&model, horizon, &solver_cfg).unwrap();
    let m_x = snap_t.x_grid.len();
    let mut pde_mean_x = 0.0_f64;
    for n in 0..=model.pool_size {
        for j in 0..m_x {
            pde_mean_x += snap_t.joint_probabilities[n * m_x + j] * snap_t.x_grid[j];
        }
    }

    let check_se = |label: &str, pde: f64, (mean, se): (f64, f64)| {
        let z = (pde - mean).abs() / se.max(1e-12);
        assert!(
            z < 2.0,
            "Gillespie MC parity failed for {label}: pde={pde:.6e}, mc={mean:.6e}, se={se:.3e}, z={z:.2}"
        );
    };
    check_se(
        "E[N_T]",
        snap_t.expected_default_count,
        (mc.mean_default_count, mc.se_default_count),
    );
    check_se(
        "E[L_T]",
        snap_t.expected_portfolio_loss,
        (mc.mean_cumulative_loss, mc.se_cumulative_loss),
    );
    check_se(
        "E[X_T]",
        pde_mean_x,
        (mc.mean_spread_factor, mc.se_spread_factor),
    );

    let zero_disc = MarkovDiscountCurve::Flat { rate: 0.0 };
    let fwd_payments = quarterly_times(ts, horizon);
    for (idx, &(a, d)) in tranches.iter().enumerate() {
        let pde_spot_etl = snap_t.expected_tranche_loss(a, d);
        check_se(
            &format!("spot ETL [{a},{d}]"),
            pde_spot_etl,
            mc.spot_tranche_etls[idx],
        );

        let pde_fwd_rst = price_markov_cdo_tranche(
            &model,
            &MarkovCdoTrancheSpec {
                side: ProtectionSide::Buyer,
                notional: 1.0,
                attachment: a,
                detachment: d,
                start_time: ts,
                forward_convention: ForwardTrancheConvention::IncrementalLossReset,
                payment_times: fwd_payments.clone(),
                accrual_fractions: Vec::new(),
                running_spread: 0.01,
                upfront_fraction: 0.0,
                settles_accrual: false,
            },
            &zero_disc,
            &solver_cfg,
        )
        .unwrap()
        .expected_tranche_loss_at_maturity;
        check_se(
            &format!("fwd IncrementalLossReset ETL [{a},{d}]"),
            pde_fwd_rst,
            mc.forward_reset_tranche_etls[idx],
        );

        let pde_fwd_win = price_markov_cdo_tranche(
            &model,
            &MarkovCdoTrancheSpec {
                side: ProtectionSide::Buyer,
                notional: 1.0,
                attachment: a,
                detachment: d,
                start_time: ts,
                forward_convention: ForwardTrancheConvention::SpotAttachmentForwardWindow,
                payment_times: fwd_payments.clone(),
                accrual_fractions: Vec::new(),
                running_spread: 0.01,
                upfront_fraction: 0.0,
                settles_accrual: false,
            },
            &zero_disc,
            &solver_cfg,
        )
        .unwrap()
        .expected_tranche_loss_at_maturity;
        check_se(
            &format!("fwd SpotAttachmentForwardWindow ETL [{a},{d}]"),
            pde_fwd_win,
            mc.forward_spot_window_tranche_etls[idx],
        );
    }

    // 6B. Continuous-space OU jump-diffusion MC verifies spatial discretization fidelity.
    let fine_cfg = MarkovLossSolverConfig {
        x_grid_points: 41,
        time_steps_per_year: 48,
        ..Default::default()
    };
    let snap_fine = solve_markov_loss_distribution(&model, horizon, &fine_cfg).unwrap();
    let mc_cont = simulate_markov_loss_mc(
        &model,
        &MarkovMcConfig {
            mode: MarkovMcMode::ContinuousJumpDiffusion {
                time_steps_per_year: 96,
            },
            num_paths: 40_000,
            seed: 987_654,
            horizon,
            forward_start_time: None,
            tranches: tranches.clone(),
            solver_cfg: fine_cfg,
            max_events_per_path: 200_000,
        },
    )
    .unwrap();
    let rel_el_diff = (snap_fine.expected_portfolio_loss - mc_cont.mean_cumulative_loss).abs()
        / (3.0 * mc_cont.se_cumulative_loss + 2e-4);
    assert!(
        rel_el_diff < 1.0,
        "continuous jump-diffusion E[L_T] mismatch: pde={:.6e} mc={:.6e} se={:.3e}",
        snap_fine.expected_portfolio_loss,
        mc_cont.mean_cumulative_loss,
        mc_cont.se_cumulative_loss
    );
}

// ============================================================================
// Test 7: Dual / Dual2 / TapeVar & IFT AD Parity vs Central Finite Differences
// ============================================================================

#[test]
fn test_07_ad_dual_dual2_tapevar_and_ift_vs_central_fd() {
    let cfg = MarkovLossSolverConfig {
        x_grid_points: 17,
        time_steps_per_year: 20,
        positivity_cfl_cap: None,
        ..Default::default()
    };
    let make_model = |sig: f64, jmp: f64, beta_n: f64| -> MarkovLossSmileModel<f64> {
        let mut m = rich_2d_model(30);
        m.spread_factor.volatility = sig;
        m.spread_factor.default_jump = jmp;
        m.downturn_lgd.beta_n = beta_n;
        m
    };

    // 7A. Forward FP, forward-starting IncrementalLossReset tranche, CDX smile + 1D-IFT Black &
    //     Bachelier implied vols, and European tranche swaption: Dual2 + TapeVar vs central FD!
    let (sig0, jmp0, bn0) = (0.42_f64, 0.14_f64, 3.5_f64);
    let expiry = 1.0_f64;
    let fwd_payments = quarterly_times(expiry, 4.0);
    let strike = 0.0135_f64;
    let disc_f64 = MarkovDiscountCurve::Flat { rate: 0.03 };

    let eval_f64 = |sig: f64, jmp: f64, bn: f64| -> (f64, f64, f64, f64, f64, f64) {
        let m = make_model(sig, jmp, bn);
        let snap = solve_markov_loss_distribution(&m, 3.0, &cfg).unwrap();
        let tr = price_markov_cdo_tranche(
            &m,
            &MarkovCdoTrancheSpec {
                side: ProtectionSide::Buyer,
                notional: 100.0,
                attachment: 0.04,
                detachment: 0.12,
                start_time: expiry,
                forward_convention: ForwardTrancheConvention::IncrementalLossReset,
                payment_times: fwd_payments.clone(),
                accrual_fractions: Vec::new(),
                running_spread: 0.025,
                upfront_fraction: 0.0,
                settles_accrual: true,
            },
            &disc_f64,
            &cfg,
        )
        .unwrap();
        let smile = price_markov_cdx_option_smile(
            &m,
            &MarkovCdxOptionSmileSpec {
                expiry,
                payment_times: fwd_payments.clone(),
                accrual_fractions: Vec::new(),
                strikes: vec![strike],
                notional: 100.0,
                include_fep: true,
                settles_accrual: true,
            },
            &disc_f64,
            &cfg,
        )
        .unwrap();
        let swp = price_markov_tranche_swaption(
            &m,
            &MarkovTrancheSwaptionSpec {
                side: MarkovOptionSide::Payer,
                notional: 100.0,
                attachment: 0.04,
                detachment: 0.12,
                forward_convention: ForwardTrancheConvention::SpotAttachmentForwardWindow,
                exercise_times: vec![expiry],
                payment_times: fwd_payments.clone(),
                accrual_fractions: Vec::new(),
                strike_spread: 0.030,
                strike_upfront_fraction: 0.0,
                settles_accrual: true,
            },
            &disc_f64,
            &cfg,
        )
        .unwrap();
        (
            snap.expected_tranche_loss(0.04, 0.12),
            tr.fair_running_spread,
            smile.points[0].payer_price,
            smile.points[0].black_implied_vol.unwrap(),
            smile.points[0].bachelier_implied_vol.unwrap(),
            swp.npv,
        )
    };

    let lift_model =
        |sig: Dual2<3>, jmp: Dual2<3>, bn: Dual2<3>| -> MarkovLossSmileModel<Dual2<3>> {
            let base = make_model(sig0, jmp0, bn0);
            MarkovLossSmileModel {
                pool_size: base.pool_size,
                spread_factor: SpreadFactorParams {
                    mean_reversion: Dual2::from_value(base.spread_factor.mean_reversion),
                    volatility: sig,
                    default_jump: jmp,
                    initial_factor: Dual2::from_value(base.spread_factor.initial_factor),
                    link: base.spread_factor.link,
                },
                downturn_lgd: DownturnLgdSpec {
                    r_min: Dual2::from_value(base.downturn_lgd.r_min),
                    r_max: Dual2::from_value(base.downturn_lgd.r_max),
                    alpha_r: Dual2::from_value(base.downturn_lgd.alpha_r),
                    beta_n: bn,
                },
                slices: base
                    .slices
                    .iter()
                    .map(|s| LocalIntensitySlice {
                        maturity: s.maturity,
                        rates_by_default_count: s
                            .rates_by_default_count
                            .iter()
                            .map(|&v| Dual2::from_value(v))
                            .collect(),
                    })
                    .collect(),
            }
        };

    let m_d2 = lift_model(
        Dual2::variable(sig0, 0),
        Dual2::variable(jmp0, 1),
        Dual2::variable(bn0, 2),
    );
    let disc_d2 = MarkovDiscountCurve::Flat {
        rate: Dual2::from_value(0.03),
    };
    let snap_d2 = solve_markov_loss_distribution(&m_d2, 3.0, &cfg).unwrap();
    let etl_d2 = snap_d2.expected_tranche_loss(Dual2::from_value(0.04), Dual2::from_value(0.12));
    let tr_d2 = price_markov_cdo_tranche(
        &m_d2,
        &MarkovCdoTrancheSpec {
            side: ProtectionSide::Buyer,
            notional: Dual2::from_value(100.0),
            attachment: Dual2::from_value(0.04),
            detachment: Dual2::from_value(0.12),
            start_time: expiry,
            forward_convention: ForwardTrancheConvention::IncrementalLossReset,
            payment_times: fwd_payments.clone(),
            accrual_fractions: Vec::new(),
            running_spread: Dual2::from_value(0.025),
            upfront_fraction: Dual2::zero(),
            settles_accrual: true,
        },
        &disc_d2,
        &cfg,
    )
    .unwrap();
    let smile_d2 = price_markov_cdx_option_smile(
        &m_d2,
        &MarkovCdxOptionSmileSpec {
            expiry,
            payment_times: fwd_payments.clone(),
            accrual_fractions: Vec::new(),
            strikes: vec![Dual2::from_value(strike)],
            notional: Dual2::from_value(100.0),
            include_fep: true,
            settles_accrual: true,
        },
        &disc_d2,
        &cfg,
    )
    .unwrap();
    let swp_d2 = price_markov_tranche_swaption(
        &m_d2,
        &MarkovTrancheSwaptionSpec {
            side: MarkovOptionSide::Payer,
            notional: Dual2::from_value(100.0),
            attachment: Dual2::from_value(0.04),
            detachment: Dual2::from_value(0.12),
            forward_convention: ForwardTrancheConvention::SpotAttachmentForwardWindow,
            exercise_times: vec![expiry],
            payment_times: fwd_payments.clone(),
            accrual_fractions: Vec::new(),
            strike_spread: Dual2::from_value(0.030),
            strike_upfront_fraction: Dual2::zero(),
            settles_accrual: true,
        },
        &disc_d2,
        &cfg,
    )
    .unwrap();

    let ad_vals = [
        ("etl", etl_d2),
        ("fwd_reset_spread", tr_d2.fair_running_spread),
        ("cdx_payer", smile_d2.points[0].payer_price),
        ("black_iv", smile_d2.points[0].black_implied_vol.unwrap()),
        (
            "bachelier_iv",
            smile_d2.points[0].bachelier_implied_vol.unwrap(),
        ),
        ("tranche_swaption", swp_d2.npv),
    ];

    let h = 1e-5_f64;
    let h2 = 2e-4_f64;
    let f0 = eval_f64(sig0, jmp0, bn0);
    let f_sp = eval_f64(sig0 + h, jmp0, bn0);
    let f_sm = eval_f64(sig0 - h, jmp0, bn0);
    let f_jp = eval_f64(sig0, jmp0 + h, bn0);
    let f_jm = eval_f64(sig0, jmp0 - h, bn0);
    let f_bp = eval_f64(sig0, jmp0, bn0 + h);
    let f_bm = eval_f64(sig0, jmp0, bn0 - h);

    let f2_sp = eval_f64(sig0 + h2, jmp0, bn0);
    let f2_sm = eval_f64(sig0 - h2, jmp0, bn0);
    let f2_jp = eval_f64(sig0, jmp0 + h2, bn0);
    let f2_jm = eval_f64(sig0, jmp0 - h2, bn0);
    let f2_bp = eval_f64(sig0, jmp0, bn0 + h2);
    let f2_bm = eval_f64(sig0, jmp0, bn0 - h2);

    let tup_to_arr = |t: (f64, f64, f64, f64, f64, f64)| [t.0, t.1, t.2, t.3, t.4, t.5];
    let (a0, asp, asm, ajp, ajm, abp, abm) = (
        tup_to_arr(f0),
        tup_to_arr(f_sp),
        tup_to_arr(f_sm),
        tup_to_arr(f_jp),
        tup_to_arr(f_jm),
        tup_to_arr(f_bp),
        tup_to_arr(f_bm),
    );
    let (a2sp, a2sm, a2jp, a2jm, a2bp, a2bm) = (
        tup_to_arr(f2_sp),
        tup_to_arr(f2_sm),
        tup_to_arr(f2_jp),
        tup_to_arr(f2_jm),
        tup_to_arr(f2_bp),
        tup_to_arr(f2_bm),
    );

    for (idx, &(name, d2)) in ad_vals.iter().enumerate() {
        let fd_d1 = [
            (asp[idx] - asm[idx]) / (2.0 * h),
            (ajp[idx] - ajm[idx]) / (2.0 * h),
            (abp[idx] - abm[idx]) / (2.0 * h),
        ];
        let fd_d2 = [
            (a2sp[idx] - 2.0 * a0[idx] + a2sm[idx]) / (h2 * h2),
            (a2jp[idx] - 2.0 * a0[idx] + a2jm[idx]) / (h2 * h2),
            (a2bp[idx] - 2.0 * a0[idx] + a2bm[idx]) / (h2 * h2),
        ];
        for p in 0..3 {
            assert!(
                (d2.d1[p] - fd_d1[p]).abs() < 1e-6 * fd_d1[p].abs().max(1e-2),
                "{name} d1[{p}] mismatch: ad={:.8e} fd={:.8e}",
                d2.d1[p],
                fd_d1[p]
            );
            assert!(
                (d2.d2[p][p] - fd_d2[p]).abs() < 2e-4 * fd_d2[p].abs().max(1e-1),
                "{name} d2[{p},{p}] mismatch: ad={:.8e} fd={:.8e}",
                d2.d2[p][p],
                fd_d2[p]
            );
        }
    }

    // 7B. Reverse-mode TapeVar gradient parity on CDX Black IV & tranche swaption.
    {
        let _guard = TapeScope::guard_with_capacity(2_097_152);
        let (sig_tv, jmp_tv, bn_tv) =
            TapeScope::with_active(|t| (t.input(sig0), t.input(jmp0), t.input(bn0)));
        let base = make_model(sig0, jmp0, bn0);
        let m_tv = MarkovLossSmileModel {
            pool_size: base.pool_size,
            spread_factor: SpreadFactorParams {
                mean_reversion: TapeVar::from_f64(base.spread_factor.mean_reversion),
                volatility: sig_tv,
                default_jump: jmp_tv,
                initial_factor: TapeVar::from_f64(base.spread_factor.initial_factor),
                link: base.spread_factor.link,
            },
            downturn_lgd: DownturnLgdSpec {
                r_min: TapeVar::from_f64(base.downturn_lgd.r_min),
                r_max: TapeVar::from_f64(base.downturn_lgd.r_max),
                alpha_r: TapeVar::from_f64(base.downturn_lgd.alpha_r),
                beta_n: bn_tv,
            },
            slices: base
                .slices
                .iter()
                .map(|s| LocalIntensitySlice {
                    maturity: s.maturity,
                    rates_by_default_count: s
                        .rates_by_default_count
                        .iter()
                        .map(|&v| TapeVar::from_f64(v))
                        .collect(),
                })
                .collect(),
        };
        let disc_tv = MarkovDiscountCurve::Flat {
            rate: TapeVar::from_f64(0.03),
        };
        let smile_tv = price_markov_cdx_option_smile(
            &m_tv,
            &MarkovCdxOptionSmileSpec {
                expiry,
                payment_times: fwd_payments.clone(),
                accrual_fractions: Vec::new(),
                strikes: vec![TapeVar::from_f64(strike)],
                notional: TapeVar::from_f64(100.0),
                include_fep: true,
                settles_accrual: true,
            },
            &disc_tv,
            &cfg,
        )
        .unwrap();
        let b_iv_tv = smile_tv.points[0].black_implied_vol.unwrap();
        let grad = TapeScope::gradient_from(b_iv_tv);
        assert!((grad.gradient(sig_tv) - ad_vals[3].1.d1[0]).abs() < 1e-10);
        assert!((grad.gradient(jmp_tv) - ad_vals[3].1.d1[1]).abs() < 1e-10);
        assert!((grad.gradient(bn_tv) - ad_vals[3].1.d1[2]).abs() < 1e-10);
    }

    // 7C. 1-/2-pass IFT AD parity (`Dual`, `Dual2`, `TapeVar`) through multi-maturity slice
    //     calibration wrt BOTH target ETL and model volatility sigma_X!
    let base_m = make_model(sig0, jmp0, bn0);
    let snaps = solve_markov_loss_distributions_at_times(&base_m, &[2.0, 5.0], &cfg).unwrap();
    let dets = [0.06, 0.16];
    let etl_slices_f64: Vec<MarkovEtlSliceTarget<f64>> = snaps
        .iter()
        .map(|s| MarkovEtlSliceTarget {
            maturity: s.time,
            detachments: dets.to_vec(),
            base_expected_tranche_losses: dets
                .iter()
                .map(|&k| s.expected_base_tranche_loss(k))
                .collect(),
            index_expected_loss: Some(s.expected_portfolio_loss),
        })
        .collect();
    let sl_cfg = MarkovSliceCalibrationConfig {
        solver: cfg.clone(),
        ..Default::default()
    };
    let eval_cal_theta = |q00: f64, sig: f64| -> Vec<f64> {
        let mut sl = etl_slices_f64.clone();
        sl[0].base_expected_tranche_losses[0] = q00;
        let b = MarkovLossBaseSpec {
            pool_size: base_m.pool_size,
            spread_factor: SpreadFactorParams {
                volatility: sig,
                ..base_m.spread_factor
            },
            downturn_lgd: base_m.downturn_lgd,
        };
        calibrate_markov_local_contagion_slices(&b, &sl, &sl_cfg)
            .unwrap()
            .knot_log_intensities
            .into_iter()
            .flatten()
            .collect()
    };
    let q00_0 = etl_slices_f64[0].base_expected_tranche_losses[0];
    let sl_d2: Vec<MarkovEtlSliceTarget<Dual2<2>>> = etl_slices_f64
        .iter()
        .enumerate()
        .map(|(k, s)| MarkovEtlSliceTarget {
            maturity: s.maturity,
            detachments: s.detachments.clone(),
            base_expected_tranche_losses: s
                .base_expected_tranche_losses
                .iter()
                .enumerate()
                .map(|(b, &v)| {
                    if k == 0 && b == 0 {
                        Dual2::variable(v, 0)
                    } else {
                        Dual2::from_value(v)
                    }
                })
                .collect(),
            index_expected_loss: s.index_expected_loss.map(Dual2::from_value),
        })
        .collect();
    let b_d2 = MarkovLossBaseSpec {
        pool_size: base_m.pool_size,
        spread_factor: SpreadFactorParams {
            mean_reversion: Dual2::from_value(base_m.spread_factor.mean_reversion),
            volatility: Dual2::variable(sig0, 1),
            default_jump: Dual2::from_value(base_m.spread_factor.default_jump),
            initial_factor: Dual2::from_value(base_m.spread_factor.initial_factor),
            link: base_m.spread_factor.link,
        },
        downturn_lgd: DownturnLgdSpec {
            r_min: Dual2::from_value(base_m.downturn_lgd.r_min),
            r_max: Dual2::from_value(base_m.downturn_lgd.r_max),
            alpha_r: Dual2::from_value(base_m.downturn_lgd.alpha_r),
            beta_n: Dual2::from_value(base_m.downturn_lgd.beta_n),
        },
    };
    let cal_d2 = calibrate_markov_local_contagion_slices(&b_d2, &sl_d2, &sl_cfg).unwrap();
    let th_d2: Vec<Dual2<2>> = cal_d2
        .knot_log_intensities
        .iter()
        .flatten()
        .copied()
        .collect();

    let hq = 1e-6_f64;
    let hs = 1e-5_f64;
    let th0 = eval_cal_theta(q00_0, sig0);
    let th_qp = eval_cal_theta(q00_0 + hq, sig0);
    let th_qm = eval_cal_theta(q00_0 - hq, sig0);
    let th_sp = eval_cal_theta(q00_0, sig0 + hs);
    let th_sm = eval_cal_theta(q00_0, sig0 - hs);

    for i in 0..th0.len() {
        let fd_dq = (th_qp[i] - th_qm[i]) / (2.0 * hq);
        let fd_ds = (th_sp[i] - th_sm[i]) / (2.0 * hs);
        let fd_d2q = (th_qp[i] - 2.0 * th0[i] + th_qm[i]) / (hq * hq);
        let fd_d2s = (th_sp[i] - 2.0 * th0[i] + th_sm[i]) / (hs * hs);
        assert!(
            (th_d2[i].d1[0] - fd_dq).abs() < 1e-5 * fd_dq.abs().max(1.0),
            "slice IFT dTheta[{i}]/dQ00 mismatch: ad={:.8e} fd={fd_dq:.8e}",
            th_d2[i].d1[0]
        );
        assert!(
            (th_d2[i].d1[1] - fd_ds).abs() < 1e-5 * fd_ds.abs().max(1.0),
            "slice IFT dTheta[{i}]/dsigma mismatch: ad={:.8e} fd={fd_ds:.8e}",
            th_d2[i].d1[1]
        );
        assert!(
            (th_d2[i].d2[0][0] - fd_d2q).abs() < 1e-2 * fd_d2q.abs().max(10.0),
            "slice IFT d2Theta[{i}]/dQ00^2 mismatch: ad={:.8e} fd={fd_d2q:.8e}",
            th_d2[i].d2[0][0]
        );
        assert!(
            (th_d2[i].d2[1][1] - fd_d2s).abs() < 1e-3 * fd_d2s.abs().max(1.0),
            "slice IFT d2Theta[{i}]/dsigma^2 mismatch: ad={:.8e} fd={fd_d2s:.8e}",
            th_d2[i].d2[1][1]
        );
    }

    // Reverse-mode TapeVar through slice calibration IFT.
    {
        let _guard = TapeScope::guard_with_capacity(2_097_152);
        let (q_tv, sig_tv) = TapeScope::with_active(|t| (t.input(q00_0), t.input(sig0)));
        let sl_tv: Vec<MarkovEtlSliceTarget<TapeVar<f64>>> = etl_slices_f64
            .iter()
            .enumerate()
            .map(|(k, s)| MarkovEtlSliceTarget {
                maturity: s.maturity,
                detachments: s.detachments.clone(),
                base_expected_tranche_losses: s
                    .base_expected_tranche_losses
                    .iter()
                    .enumerate()
                    .map(|(b, &v)| {
                        if k == 0 && b == 0 {
                            q_tv
                        } else {
                            TapeVar::from_f64(v)
                        }
                    })
                    .collect(),
                index_expected_loss: s.index_expected_loss.map(TapeVar::from_f64),
            })
            .collect();
        let b_tv = MarkovLossBaseSpec {
            pool_size: base_m.pool_size,
            spread_factor: SpreadFactorParams {
                mean_reversion: TapeVar::from_f64(base_m.spread_factor.mean_reversion),
                volatility: sig_tv,
                default_jump: TapeVar::from_f64(base_m.spread_factor.default_jump),
                initial_factor: TapeVar::from_f64(base_m.spread_factor.initial_factor),
                link: base_m.spread_factor.link,
            },
            downturn_lgd: DownturnLgdSpec {
                r_min: TapeVar::from_f64(base_m.downturn_lgd.r_min),
                r_max: TapeVar::from_f64(base_m.downturn_lgd.r_max),
                alpha_r: TapeVar::from_f64(base_m.downturn_lgd.alpha_r),
                beta_n: TapeVar::from_f64(base_m.downturn_lgd.beta_n),
            },
        };
        let cal_tv = calibrate_markov_local_contagion_slices(&b_tv, &sl_tv, &sl_cfg).unwrap();
        let g = TapeScope::gradient_from(cal_tv.knot_log_intensities[0][0]);
        assert!((g.gradient(q_tv) - th_d2[0].d1[0]).abs() < 1e-10);
        assert!((g.gradient(sig_tv) - th_d2[0].d1[1]).abs() < 1e-10);
    }

    // 7D. 1-/2-pass IFT AD parity (`Dual`, `Dual2`, `TapeVar`) through CDX option smile calibration!
    let true_smile = price_markov_cdx_option_smile(
        &base_m,
        &MarkovCdxOptionSmileSpec {
            expiry,
            payment_times: fwd_payments.clone(),
            accrual_fractions: Vec::new(),
            strikes: vec![0.0070, 0.0115, 0.0180],
            notional: 100.0,
            include_fep: true,
            settles_accrual: true,
        },
        &disc_f64,
        &cfg,
    )
    .unwrap();
    let q_smile_f64 = vec![
        MarkovCdxOptionQuote {
            side: MarkovOptionSide::Receiver,
            strike_spread: 0.0070,
            target_price: true_smile.points[0].receiver_price,
            weight: 1.0,
        },
        MarkovCdxOptionQuote {
            side: MarkovOptionSide::Payer,
            strike_spread: 0.0115,
            target_price: true_smile.points[1].payer_price,
            weight: 1.0,
        },
        MarkovCdxOptionQuote {
            side: MarkovOptionSide::Payer,
            strike_spread: 0.0180,
            target_price: true_smile.points[2].payer_price,
            weight: 1.0,
        },
    ];
    let sm_cfg = MarkovSmileCalibrationConfig {
        slice_cfg: sl_cfg,
        ..Default::default()
    };
    let eval_smile_cal = |p1: f64| -> (f64, f64) {
        let mut qs = q_smile_f64.clone();
        qs[1].target_price = p1;
        let r = calibrate_markov_cdx_option_smile(
            &base_m,
            expiry,
            &fwd_payments,
            &[],
            100.0,
            true,
            true,
            &qs,
            &disc_f64,
            None,
            &sm_cfg,
        )
        .unwrap();
        (r.calibrated_volatility, r.calibrated_default_jump)
    };
    let p1_0 = q_smile_f64[1].target_price;
    let m_d1_const = MarkovLossSmileModel {
        pool_size: base_m.pool_size,
        spread_factor: SpreadFactorParams {
            mean_reversion: Dual::<1>::from_value(base_m.spread_factor.mean_reversion),
            volatility: Dual::<1>::from_value(base_m.spread_factor.volatility),
            default_jump: Dual::<1>::from_value(base_m.spread_factor.default_jump),
            initial_factor: Dual::<1>::from_value(base_m.spread_factor.initial_factor),
            link: base_m.spread_factor.link,
        },
        downturn_lgd: DownturnLgdSpec {
            r_min: Dual::<1>::from_value(base_m.downturn_lgd.r_min),
            r_max: Dual::<1>::from_value(base_m.downturn_lgd.r_max),
            alpha_r: Dual::<1>::from_value(base_m.downturn_lgd.alpha_r),
            beta_n: Dual::<1>::from_value(base_m.downturn_lgd.beta_n),
        },
        slices: base_m
            .slices
            .iter()
            .map(|s| LocalIntensitySlice {
                maturity: s.maturity,
                rates_by_default_count: s
                    .rates_by_default_count
                    .iter()
                    .map(|&v| Dual::<1>::from_value(v))
                    .collect(),
            })
            .collect(),
    };
    let qs_d1: Vec<MarkovCdxOptionQuote<Dual<1>>> = q_smile_f64
        .iter()
        .enumerate()
        .map(|(i, q)| MarkovCdxOptionQuote {
            side: q.side,
            strike_spread: Dual::from_value(q.strike_spread),
            target_price: if i == 1 {
                Dual::variable(q.target_price, 0)
            } else {
                Dual::from_value(q.target_price)
            },
            weight: Dual::from_value(q.weight),
        })
        .collect();
    let sm_d1 = calibrate_markov_cdx_option_smile(
        &m_d1_const,
        expiry,
        &fwd_payments,
        &[],
        Dual::from_value(100.0),
        true,
        true,
        &qs_d1,
        &MarkovDiscountCurve::Flat {
            rate: Dual::from_value(0.03),
        },
        None,
        &sm_cfg,
    )
    .unwrap();
    let hp = 1e-5_f64;
    let (sp, jp) = eval_smile_cal(p1_0 + hp);
    let (sm, jm) = eval_smile_cal(p1_0 - hp);
    let fd_dsig = (sp - sm) / (2.0 * hp);
    let fd_djmp = (jp - jm) / (2.0 * hp);
    assert!(
        (sm_d1.calibrated_volatility.d[0] - fd_dsig).abs() < 1e-4 * fd_dsig.abs().max(1.0),
        "smile IFT dsigma/dp1 mismatch: ad={:.8e} fd={fd_dsig:.8e}",
        sm_d1.calibrated_volatility.d[0]
    );
    assert!(
        (sm_d1.calibrated_default_jump.d[0] - fd_djmp).abs() < 1e-4 * fd_djmp.abs().max(1.0),
        "smile IFT dgamma/dp1 mismatch: ad={:.8e} fd={fd_djmp:.8e}",
        sm_d1.calibrated_default_jump.d[0]
    );
    let dphi_dq = sm_d1.ift_sensitivity.jacobian_dtheta_dq();
    assert!((dphi_dq[(0, 1)] - sm_d1.calibrated_volatility.d[0]).abs() < 1e-10);
    assert!((dphi_dq[(1, 1)] - sm_d1.calibrated_default_jump.d[0]).abs() < 1e-10);
}

// ============================================================================
// Test 8: Error Contracts, Grid/Pool Caps & Zero Tape Leaks on Every Error Path
// ============================================================================

#[test]
fn test_08_error_contracts_grid_caps_and_zero_tape_leaks() {
    let _guard = TapeScope::guard_with_capacity(262_144);
    let (sig_tv, r_tv, k_tv) =
        TapeScope::with_active(|t| (t.input(0.35), t.input(0.03), t.input(0.012)));

    let valid_model = MarkovLossSmileModel {
        pool_size: 20,
        spread_factor: SpreadFactorParams {
            mean_reversion: TapeVar::from_f64(0.4),
            volatility: sig_tv,
            default_jump: TapeVar::from_f64(0.1),
            initial_factor: TapeVar::zero(),
            link: SpreadFactorLink::Exponential,
        },
        downturn_lgd: DownturnLgdSpec::constant(TapeVar::from_f64(0.4)),
        slices: vec![LocalIntensitySlice {
            maturity: 5.0,
            rates_by_default_count: vec![TapeVar::from_f64(0.015); 20],
        }],
    };
    let valid_disc = MarkovDiscountCurve::Flat { rate: r_tv };
    let valid_cfg = MarkovLossSolverConfig {
        x_grid_points: 11,
        time_steps_per_year: 12,
        ..Default::default()
    };

    let assert_zero_leak = |label: &str, f: &dyn Fn() -> bool| {
        let before = TapeScope::with_active(|t| t.len());
        assert!(f(), "expected error variant for case: {label}");
        let after = TapeScope::with_active(|t| t.len());
        assert_eq!(
            before, after,
            "tape leak detected on error case '{label}': before={before}, after={after}"
        );
    };

    // 1. Pool & grid caps (`GridCapExceeded`).
    assert_zero_leak("pool_size > 250", &|| {
        let mut m = valid_model.clone();
        m.pool_size = 251;
        m.slices[0].rates_by_default_count = vec![TapeVar::from_f64(0.01); 251];
        matches!(
            solve_markov_loss_distribution(&m, 1.0, &valid_cfg),
            Err(MarkovLossSmileError::GridCapExceeded(_))
        )
    });
    assert_zero_leak("x_grid_points > 129", &|| {
        let mut c = valid_cfg.clone();
        c.x_grid_points = 130;
        matches!(
            solve_markov_loss_distribution(&valid_model, 1.0, &c),
            Err(MarkovLossSmileError::GridCapExceeded(_))
        )
    });
    assert_zero_leak("time steps > MAX_MARKOV_TIME_STEPS", &|| {
        let mut c = valid_cfg.clone();
        c.time_steps_per_year = 2_000;
        matches!(
            solve_markov_loss_distribution(&valid_model, 5.0, &c),
            Err(MarkovLossSmileError::GridCapExceeded(_))
        )
    });
    let tranche = |maturity, accrual| {
        price_markov_tranche_swaption(
            &valid_model,
            &MarkovTrancheSwaptionSpec {
                side: MarkovOptionSide::Payer,
                notional: TapeVar::one(),
                attachment: TapeVar::zero(),
                detachment: TapeVar::one(),
                forward_convention: ForwardTrancheConvention::SpotAttachmentForwardWindow,
                exercise_times: vec![1.0],
                payment_times: vec![maturity],
                accrual_fractions: vec![accrual],
                strike_spread: k_tv,
                strike_upfront_fraction: TapeVar::zero(),
                settles_accrual: false,
            },
            &valid_disc,
            &valid_cfg,
        )
    };
    assert_zero_leak("unrepresentable forward tranche spread", &|| {
        matches!(
            tranche(2.0, 1e-320),
            Err(MarkovLossSmileError::NonFiniteResult(_))
        )
    });
    assert_zero_leak("unrepresentable CDX spread", &|| {
        matches!(
            price_markov_cdx_option_smile(
                &valid_model,
                &MarkovCdxOptionSmileSpec {
                    expiry: 1.0,
                    payment_times: vec![2.0],
                    accrual_fractions: vec![1e-320],
                    strikes: vec![k_tv],
                    notional: TapeVar::one(),
                    include_fep: false,
                    settles_accrual: false,
                },
                &valid_disc,
                &valid_cfg,
            ),
            Err(MarkovLossSmileError::NonFiniteResult(_))
        )
    });
    assert_zero_leak("overflow after a valid first grid interval", &|| {
        matches!(
            tranche(1e26, 1.0),
            Err(MarkovLossSmileError::GridCapExceeded(_))
        )
    });

    // 2. Invalid domain inputs (`InvalidInput`).
    assert_zero_leak("x_grid_points == 1 with sigma_X > 0", &|| {
        let mut c = valid_cfg.clone();
        c.x_grid_points = 1;
        matches!(
            solve_markov_loss_distribution(&valid_model, 1.0, &c),
            Err(MarkovLossSmileError::InvalidInput(_))
        )
    });
    assert_zero_leak("invalid downturn LGD r_min > r_max", &|| {
        let mut m = valid_model.clone();
        m.downturn_lgd = DownturnLgdSpec {
            r_min: TapeVar::from_f64(0.6),
            r_max: TapeVar::from_f64(0.4),
            alpha_r: TapeVar::zero(),
            beta_n: TapeVar::zero(),
        };
        matches!(
            solve_markov_loss_distribution(&m, 1.0, &valid_cfg),
            Err(MarkovLossSmileError::InvalidInput(_))
        )
    });
    assert_zero_leak("tranche attachment >= detachment", &|| {
        matches!(
            price_markov_cdo_tranche(
                &valid_model,
                &MarkovCdoTrancheSpec {
                    side: ProtectionSide::Buyer,
                    notional: TapeVar::one(),
                    attachment: TapeVar::from_f64(0.10),
                    detachment: TapeVar::from_f64(0.05),
                    start_time: 0.0,
                    forward_convention: ForwardTrancheConvention::SpotAttachmentForwardWindow,
                    payment_times: vec![1.0, 2.0],
                    accrual_fractions: Vec::new(),
                    running_spread: k_tv,
                    upfront_fraction: TapeVar::zero(),
                    settles_accrual: true,
                },
                &valid_disc,
                &valid_cfg,
            ),
            Err(MarkovLossSmileError::InvalidInput(_))
        )
    });
    assert_zero_leak("backward terminal payoff length mismatch", &|| {
        matches!(
            evaluate_markov_backward_terminal(
                &valid_model,
                &valid_disc,
                1.0,
                &[TapeVar::zero(); 5],
                &valid_cfg
            ),
            Err(MarkovLossSmileError::InvalidInput(_))
        )
    });

    // 3. Arbitrage violations (`ArbitrageViolation`).
    assert_zero_leak("Black IV price below intrinsic", &|| {
        matches!(
            invert_black_spread_implied_vol(
                MarkovOptionSide::Payer,
                TapeVar::from_f64(0.020),
                k_tv,
                TapeVar::from_f64(4.0),
                1.0,
                TapeVar::from_f64(0.010), // intrinsic = 4 * (0.020 - 0.012) = 0.032
            ),
            Err(MarkovLossSmileError::ArbitrageViolation(_))
        )
    });
    assert_zero_leak("Bachelier IV price below intrinsic", &|| {
        matches!(
            invert_bachelier_spread_implied_vol(
                MarkovOptionSide::Receiver,
                TapeVar::from_f64(0.005),
                k_tv,
                TapeVar::from_f64(4.0),
                1.0,
                TapeVar::from_f64(0.001),
            ),
            Err(MarkovLossSmileError::ArbitrageViolation(_))
        )
    });
    assert_zero_leak("non-monotone slice ETL target", &|| {
        let base = MarkovLossBaseSpec {
            pool_size: 20,
            spread_factor: valid_model.spread_factor,
            downturn_lgd: valid_model.downturn_lgd,
        };
        let bad_slice = MarkovEtlSliceTarget {
            maturity: 2.0,
            detachments: vec![0.10, 0.25],
            base_expected_tranche_losses: vec![TapeVar::from_f64(0.05), TapeVar::from_f64(0.04)],
            index_expected_loss: None,
        };
        matches!(
            calibrate_markov_local_contagion_slices(
                &base,
                &[bad_slice],
                &MarkovSliceCalibrationConfig {
                    solver: valid_cfg.clone(),
                    ..Default::default()
                },
            ),
            Err(MarkovLossSmileError::ArbitrageViolation(_))
        )
    });

    // 4. MC event cap (`PathEventCapExceeded`) and path cap (`GridCapExceeded`).
    let f64_model = rich_2d_model(20);
    assert!(matches!(
        simulate_markov_loss_mc(
            &f64_model,
            &MarkovMcConfig {
                mode: MarkovMcMode::ExactCtmcGillespie,
                num_paths: 100,
                seed: 42,
                horizon: 5.0,
                max_events_per_path: 1,
                ..Default::default()
            },
        ),
        Err(MarkovLossSmileError::PathEventCapExceeded(1))
    ));
    assert!(matches!(
        simulate_markov_loss_mc(
            &f64_model,
            &MarkovMcConfig {
                num_paths: 3_000_000,
                ..Default::default()
            },
        ),
        Err(MarkovLossSmileError::GridCapExceeded(_))
    ));
}

// ============================================================================
// Test 9: CFL-Refined Frozen Grid in Smile Calibration & Repricing Parity
// ============================================================================

#[test]
fn test_09_cfl_frozen_grid_smile_calibration_and_repricing_parity() {
    let n_pool = 50usize;
    let true_sig = 0.55_f64;
    let true_jmp = 0.14_f64;
    let true_model = MarkovLossSmileModel {
        pool_size: n_pool,
        spread_factor: SpreadFactorParams {
            mean_reversion: 0.40,
            volatility: true_sig,
            default_jump: true_jmp,
            initial_factor: 0.0,
            link: SpreadFactorLink::Exponential,
        },
        downturn_lgd: DownturnLgdSpec::constant(0.40),
        slices: vec![LocalIntensitySlice {
            maturity: 3.0,
            rates_by_default_count: vec![0.015; n_pool],
        }],
    };
    let disc = MarkovDiscountCurve::Flat { rate: 0.03 };
    let expiry = 1.0_f64;
    let payments = vec![1.5, 2.0, 2.5, 3.0];
    let strikes = vec![0.008, 0.014, 0.022];

    // Coarse base step (dt = 0.25) with DIRK2 and default positivity_cfl_cap = Some(2.2)
    // guarantees strong CFL refinement (dt * q_max >> 2.2) and a visible price gap vs unrefined.
    let cfl_solver = MarkovLossSolverConfig {
        x_grid_points: 11,
        time_steps_per_year: 4,
        integrator: MarkovTimeIntegrator::LawsonSwayneDirk2,
        positivity_cfl_cap: Some(2.2),
        ..Default::default()
    };
    let unrefined_solver = MarkovLossSolverConfig {
        positivity_cfl_cap: None,
        ..cfl_solver.clone()
    };
    let spec = MarkovCdxOptionSmileSpec {
        expiry,
        payment_times: payments.clone(),
        accrual_fractions: Vec::new(),
        strikes: strikes.clone(),
        notional: 100.0,
        include_fep: true,
        settles_accrual: true,
    };
    let true_cfl = price_markov_cdx_option_smile(&true_model, &spec, &disc, &cfl_solver).unwrap();
    // Both unrefined grids now use positive internal transitions.
    // Halving the payment step must reduce the price gap on this fixture.
    let gap = |steps| {
        let solver = MarkovLossSolverConfig {
            time_steps_per_year: steps,
            ..unrefined_solver.clone()
        };
        let price = price_markov_cdx_option_smile(&true_model, &spec, &disc, &solver).unwrap();
        (true_cfl.points[1].payer_price - price.points[1].payer_price).abs()
    };
    let (semiannual, quarterly) = (gap(2), gap(4));
    assert!(
        semiannual > 1e-4 && quarterly > 0. && quarterly < semiannual,
        "{semiannual:e} {quarterly:e}"
    );

    let quotes = vec![
        MarkovCdxOptionQuote {
            side: MarkovOptionSide::Receiver,
            strike_spread: strikes[0],
            target_price: true_cfl.points[0].receiver_price,
            weight: 1.0,
        },
        MarkovCdxOptionQuote {
            side: MarkovOptionSide::Payer,
            strike_spread: strikes[1],
            target_price: true_cfl.points[1].payer_price,
            weight: 1.0,
        },
        MarkovCdxOptionQuote {
            side: MarkovOptionSide::Payer,
            strike_spread: strikes[2],
            target_price: true_cfl.points[2].payer_price,
            weight: 1.0,
        },
    ];
    let mut init_model = true_model.clone();
    init_model.spread_factor.volatility = 0.38;
    init_model.spread_factor.default_jump = 0.06;

    let sm_cfg = MarkovSmileCalibrationConfig {
        slice_cfg: MarkovSliceCalibrationConfig {
            solver: cfl_solver.clone(),
            ..Default::default()
        },
        ..Default::default()
    };

    // 9A. Uncoupled calibration recovers true (sigma_X, gamma_J) and reprices identically under CFL.
    let rep = calibrate_markov_cdx_option_smile(
        &init_model,
        expiry,
        &payments,
        &[],
        100.0,
        true,
        true,
        &quotes,
        &disc,
        None,
        &sm_cfg,
    )
    .unwrap();
    assert!(
        (rep.calibrated_volatility - true_sig).abs() < 1e-7,
        "uncoupled CFL sigma mismatch: got {} vs {}",
        rep.calibrated_volatility,
        true_sig
    );
    assert!(
        (rep.calibrated_default_jump - true_jmp).abs() < 1e-7,
        "uncoupled CFL jump mismatch: got {} vs {}",
        rep.calibrated_default_jump,
        true_jmp
    );
    assert!(rep.option_max_abs_error < 1e-10);

    let repriced =
        price_markov_cdx_option_smile(&rep.calibrated_model, &spec, &disc, &cfl_solver).unwrap();
    for (i, q) in quotes.iter().enumerate() {
        let p = if q.side == MarkovOptionSide::Payer {
            repriced.points[i].payer_price
        } else {
            repriced.points[i].receiver_price
        };
        assert!(
            (p - rep.model_option_prices[i]).abs() < 1e-10,
            "repricing parity mismatch on quote {i}: {p:.8e} vs {:.8e}",
            rep.model_option_prices[i]
        );
        assert!(
            (p - q.target_price).abs() < 1e-10,
            "repricing vs target mismatch on quote {i}: {p:.8e} vs {:.8e}",
            q.target_price
        );
    }

    // 9B. Coupled mode (etl_slices = Some) reprices BOTH ETLs and CDX options under CFL.
    let snap_3y = solve_markov_loss_distribution(&true_model, 3.0, &cfl_solver).unwrap();
    let etl_target = MarkovEtlSliceTarget {
        maturity: 3.0,
        detachments: vec![0.05, 0.15],
        base_expected_tranche_losses: vec![
            snap_3y.expected_base_tranche_loss(0.05),
            snap_3y.expected_base_tranche_loss(0.15),
        ],
        index_expected_loss: Some(snap_3y.expected_portfolio_loss),
    };
    let mut init_coupled = true_model.clone();
    init_coupled.spread_factor.volatility = 0.45;
    init_coupled.spread_factor.default_jump = 0.10;
    let rep_c = calibrate_markov_cdx_option_smile(
        &init_coupled,
        expiry,
        &payments,
        &[],
        100.0,
        true,
        true,
        &quotes,
        &disc,
        Some(std::slice::from_ref(&etl_target)),
        &sm_cfg,
    )
    .unwrap();
    assert!(rep_c.option_max_abs_error < 1e-9);
    assert!(rep_c.slice_max_abs_error.unwrap() < 1e-9);
    let repriced_c =
        price_markov_cdx_option_smile(&rep_c.calibrated_model, &spec, &disc, &cfl_solver).unwrap();
    for (i, q) in quotes.iter().enumerate() {
        let p = if q.side == MarkovOptionSide::Payer {
            repriced_c.points[i].payer_price
        } else {
            repriced_c.points[i].receiver_price
        };
        assert!(
            (p - q.target_price).abs() < 1e-9,
            "coupled CFL repricing mismatch on quote {i}: {p:.8e} vs {:.8e}",
            q.target_price
        );
    }
    let snap_re =
        solve_markov_loss_distribution(&rep_c.calibrated_model, 3.0, &cfl_solver).unwrap();
    assert!(
        (snap_re.expected_portfolio_loss - snap_3y.expected_portfolio_loss).abs() < 1e-9,
        "coupled CFL index EL mismatch"
    );

    // 9C. Dual<1> IFT sensitivity under active CFL freeze matches central FD & IftSystemSensitivity.
    let m_d1 = MarkovLossSmileModel {
        pool_size: true_model.pool_size,
        spread_factor: SpreadFactorParams {
            mean_reversion: Dual::<1>::from_value(true_model.spread_factor.mean_reversion),
            volatility: Dual::<1>::from_value(true_model.spread_factor.volatility),
            default_jump: Dual::<1>::from_value(true_model.spread_factor.default_jump),
            initial_factor: Dual::<1>::from_value(true_model.spread_factor.initial_factor),
            link: true_model.spread_factor.link,
        },
        downturn_lgd: DownturnLgdSpec::constant(Dual::<1>::from_value(0.40)),
        slices: vec![LocalIntensitySlice {
            maturity: 3.0,
            rates_by_default_count: vec![Dual::<1>::from_value(0.015); n_pool],
        }],
    };
    let q_d1: Vec<MarkovCdxOptionQuote<Dual<1>>> = quotes
        .iter()
        .enumerate()
        .map(|(i, q)| MarkovCdxOptionQuote {
            side: q.side,
            strike_spread: Dual::from_value(q.strike_spread),
            target_price: if i == 1 {
                Dual::variable(q.target_price, 0)
            } else {
                Dual::from_value(q.target_price)
            },
            weight: Dual::from_value(q.weight),
        })
        .collect();
    let rep_d1 = calibrate_markov_cdx_option_smile(
        &m_d1,
        expiry,
        &payments,
        &[],
        Dual::from_value(100.0),
        true,
        true,
        &q_d1,
        &MarkovDiscountCurve::Flat {
            rate: Dual::from_value(0.03),
        },
        None,
        &sm_cfg,
    )
    .unwrap();
    let h = 1e-5_f64;
    let eval_bump = |dp: f64| {
        let mut qb = quotes.clone();
        qb[1].target_price += dp;
        let r = calibrate_markov_cdx_option_smile(
            &true_model,
            expiry,
            &payments,
            &[],
            100.0,
            true,
            true,
            &qb,
            &disc,
            None,
            &sm_cfg,
        )
        .unwrap();
        (r.calibrated_volatility, r.calibrated_default_jump)
    };
    let (sp, jp) = eval_bump(h);
    let (sm, jm) = eval_bump(-h);
    let fd_sig = (sp - sm) / (2.0 * h);
    let fd_jmp = (jp - jm) / (2.0 * h);
    assert!(
        (rep_d1.calibrated_volatility.d[0] - fd_sig).abs() < 1e-4 * fd_sig.abs().max(1.0),
        "CFL IFT dsigma/dp1 mismatch: ad={:.6e} fd={fd_sig:.6e}",
        rep_d1.calibrated_volatility.d[0]
    );
    assert!(
        (rep_d1.calibrated_default_jump.d[0] - fd_jmp).abs() < 1e-4 * fd_jmp.abs().max(1.0),
        "CFL IFT dgamma/dp1 mismatch: ad={:.6e} fd={fd_jmp:.6e}",
        rep_d1.calibrated_default_jump.d[0]
    );
    let dphi_dq = rep_d1.ift_sensitivity.jacobian_dtheta_dq();
    assert!(
        (dphi_dq[(0, 1)] - rep_d1.calibrated_volatility.d[0]).abs()
            < 1e-8 * dphi_dq[(0, 1)].abs().max(1.0),
        "dphi_dq[0,1]={:.12e} ad={:.12e} diff={:.3e} cond={:.3e}",
        dphi_dq[(0, 1)],
        rep_d1.calibrated_volatility.d[0],
        (dphi_dq[(0, 1)] - rep_d1.calibrated_volatility.d[0]).abs(),
        rep_d1.jacobian_condition_number
    );
    assert!(
        (dphi_dq[(1, 1)] - rep_d1.calibrated_default_jump.d[0]).abs()
            < 1e-8 * dphi_dq[(1, 1)].abs().max(1.0),
        "dphi_dq[1,1]={:.12e} ad={:.12e} diff={:.3e} cond={:.3e}",
        dphi_dq[(1, 1)],
        rep_d1.calibrated_default_jump.d[0],
        (dphi_dq[(1, 1)] - rep_d1.calibrated_default_jump.d[0]).abs(),
        rep_d1.jacobian_condition_number
    );
}

// ============================================================================
// Test 10: Slice Calibration Narrow Bounds & max_iterations Contract
// ============================================================================

#[test]
fn test_10_slice_calibration_narrow_bounds_and_iteration_cap() {
    let n_pool = 20usize;
    let true_log_a = -4.5_f64;
    let true_rate = true_log_a.exp();
    let solver = MarkovLossSolverConfig {
        x_grid_points: 11,
        time_steps_per_year: 12,
        ..Default::default()
    };
    let model = MarkovLossSmileModel {
        pool_size: n_pool,
        spread_factor: SpreadFactorParams {
            mean_reversion: 0.4,
            volatility: 0.30,
            default_jump: 0.08,
            initial_factor: 0.0,
            link: SpreadFactorLink::Exponential,
        },
        downturn_lgd: DownturnLgdSpec::constant(0.40),
        slices: vec![LocalIntensitySlice {
            maturity: 3.0,
            rates_by_default_count: vec![true_rate; n_pool],
        }],
    };
    let snap = solve_markov_loss_distribution(&model, 3.0, &solver).unwrap();
    let slice = MarkovEtlSliceTarget {
        maturity: 3.0,
        detachments: vec![0.05, 0.15],
        base_expected_tranche_losses: vec![
            snap.expected_base_tranche_loss(0.05),
            snap.expected_base_tranche_loss(0.15),
        ],
        index_expected_loss: Some(snap.expected_portfolio_loss),
    };
    let base = MarkovLossBaseSpec {
        pool_size: n_pool,
        spread_factor: model.spread_factor,
        downturn_lgd: model.downturn_lgd,
    };

    // 10A. max_iterations == 0 returns InvalidInput with zero tape leak.
    {
        let _guard = TapeScope::guard_with_capacity(65_536);
        let sig_tv = TapeScope::with_active(|t| t.input(0.30));
        let base_tv = MarkovLossBaseSpec {
            pool_size: n_pool,
            spread_factor: SpreadFactorParams {
                mean_reversion: TapeVar::from_f64(0.4),
                volatility: sig_tv,
                default_jump: TapeVar::from_f64(0.08),
                initial_factor: TapeVar::zero(),
                link: SpreadFactorLink::Exponential,
            },
            downturn_lgd: DownturnLgdSpec::constant(TapeVar::from_f64(0.40)),
        };
        let slice_tv = MarkovEtlSliceTarget {
            maturity: 3.0,
            detachments: slice.detachments.clone(),
            base_expected_tranche_losses: slice
                .base_expected_tranche_losses
                .iter()
                .map(|&v| TapeVar::from_f64(v))
                .collect(),
            index_expected_loss: slice.index_expected_loss.map(TapeVar::from_f64),
        };
        let before = TapeScope::with_active(|t| t.len());
        let err = calibrate_markov_local_contagion_slices(
            &base_tv,
            &[slice_tv],
            &MarkovSliceCalibrationConfig {
                solver: solver.clone(),
                max_iterations: 0,
                ..Default::default()
            },
        );
        let after = TapeScope::with_active(|t| t.len());
        assert!(matches!(err, Err(MarkovLossSmileError::InvalidInput(_))));
        assert_eq!(before, after, "tape leak on max_iterations == 0");
    }

    // 10B. Caller max_iterations = 1 is respected (not silently bumped to 40).
    let err_cap = calibrate_markov_local_contagion_slices(
        &base,
        std::slice::from_ref(&slice),
        &MarkovSliceCalibrationConfig {
            solver: solver.clone(),
            max_iterations: 1,
            residual_tol: 1e-13,
            ..Default::default()
        },
    );
    assert!(
        matches!(err_cap, Err(MarkovLossSmileError::ConvergenceFailure(_))),
        "expected ConvergenceFailure with max_iterations = 1, got {err_cap:?}"
    );

    // 10C. Narrow log_rate_bounds (width < 1.0) never panic and converge accurately.
    for &(lo_b, hi_b) in &[(-5.0, -4.2), (-4.65, -4.35)] {
        let rep = calibrate_markov_local_contagion_slices(
            &base,
            std::slice::from_ref(&slice),
            &MarkovSliceCalibrationConfig {
                solver: solver.clone(),
                log_rate_bounds: (lo_b, hi_b),
                ..Default::default()
            },
        )
        .unwrap();
        assert!(
            rep.max_abs_error < 1e-10,
            "narrow bounds ({lo_b}, {hi_b}) max_abs_error = {:.3e}",
            rep.max_abs_error
        );
        for &th in &rep.knot_log_intensities[0] {
            assert!(
                (th - true_log_a).abs() < 1e-7,
                "narrow bounds ({lo_b}, {hi_b}) recovered theta={th} vs {true_log_a}"
            );
        }
    }
}

// ============================================================================
// Test 11: Spatial C^2 Floor Primal/AD Parity & Endpoint Jump/X0 Derivatives
// ============================================================================

#[test]
fn test_11_spatial_c2_floor_primal_ad_parity_and_boundary_jump_derivative() {
    let n_pool = 12usize;
    let solver = MarkovLossSolverConfig {
        x_grid_points: 11,
        time_steps_per_year: 12,
        integrator: MarkovTimeIntegrator::LawsonSwayneDirk2,
        positivity_cfl_cap: None,
        ..Default::default()
    };
    let make_small_model = |sig: f64, jmp: f64| MarkovLossSmileModel {
        pool_size: n_pool,
        spread_factor: SpreadFactorParams {
            mean_reversion: 0.80,
            volatility: sig,
            default_jump: jmp,
            initial_factor: 0.15,
            link: SpreadFactorLink::Exponential,
        },
        downturn_lgd: DownturnLgdSpec::constant(0.40),
        slices: vec![LocalIntensitySlice {
            maturity: 2.0,
            rates_by_default_count: vec![0.025; n_pool],
        }],
    };
    let eval_f64 = |sig: f64, jmp: f64| {
        solve_markov_loss_distribution(&make_small_model(sig, jmp), 2.0, &solver)
            .unwrap()
            .expected_portfolio_loss
    };

    // 11A. At (sigma_X, gamma_J) = (0.0, 0.0) with kappa_X * X_0 != 0, primal matches identically
    //      across f64, Dual, Dual2, and TapeVar.
    let v0_f64 = eval_f64(0.0, 0.0);
    let m0_d2 = MarkovLossSmileModel {
        pool_size: n_pool,
        spread_factor: SpreadFactorParams {
            mean_reversion: Dual2::<2>::from_value(0.80),
            volatility: Dual2::<2>::variable(0.0, 0),
            default_jump: Dual2::<2>::variable(0.0, 1),
            initial_factor: Dual2::<2>::from_value(0.15),
            link: SpreadFactorLink::Exponential,
        },
        downturn_lgd: DownturnLgdSpec::constant(Dual2::<2>::from_value(0.40)),
        slices: vec![LocalIntensitySlice {
            maturity: 2.0,
            rates_by_default_count: vec![Dual2::<2>::from_value(0.025); n_pool],
        }],
    };
    let v0_d2 = solve_markov_loss_distribution(&m0_d2, 2.0, &solver)
        .unwrap()
        .expected_portfolio_loss;
    assert!(
        (v0_d2.val() - v0_f64).abs() < 1e-14,
        "Dual2 primal diverged from f64 at (0, 0): ad={:.12e} vs f64={:.12e}",
        v0_d2.val(),
        v0_f64
    );
    {
        let _guard = TapeScope::guard_with_capacity(524_288);
        let (s_tv, j_tv) = TapeScope::with_active(|t| (t.input(0.0), t.input(0.0)));
        let m0_tv = MarkovLossSmileModel {
            pool_size: n_pool,
            spread_factor: SpreadFactorParams {
                mean_reversion: TapeVar::from_f64(0.80),
                volatility: s_tv,
                default_jump: j_tv,
                initial_factor: TapeVar::from_f64(0.15),
                link: SpreadFactorLink::Exponential,
            },
            downturn_lgd: DownturnLgdSpec::constant(TapeVar::from_f64(0.40)),
            slices: vec![LocalIntensitySlice {
                maturity: 2.0,
                rates_by_default_count: vec![TapeVar::from_f64(0.025); n_pool],
            }],
        };
        let v0_tv = solve_markov_loss_distribution(&m0_tv, 2.0, &solver)
            .unwrap()
            .expected_portfolio_loss;
        assert!((v0_tv.val() - v0_f64).abs() < 1e-14);
        let g = TapeScope::gradient_from(v0_tv);
        assert!((g.gradient(s_tv) - v0_d2.d1[0]).abs() < 1e-12);
        assert!((g.gradient(j_tv) - v0_d2.d1[1]).abs() < 1e-12);
    }

    // 11B. Interior of C^2 floor region (half_raw < 1e-3): Dual2 1st & 2nd derivatives match FD.
    let (sig_s, jmp_s) = (4e-5_f64, 2e-5_f64);
    let m_small_d2 = MarkovLossSmileModel {
        pool_size: n_pool,
        spread_factor: SpreadFactorParams {
            mean_reversion: Dual2::<2>::from_value(0.80),
            volatility: Dual2::<2>::variable(sig_s, 0),
            default_jump: Dual2::<2>::variable(jmp_s, 1),
            initial_factor: Dual2::<2>::from_value(0.15),
            link: SpreadFactorLink::Exponential,
        },
        downturn_lgd: DownturnLgdSpec::constant(Dual2::<2>::from_value(0.40)),
        slices: vec![LocalIntensitySlice {
            maturity: 2.0,
            rates_by_default_count: vec![Dual2::<2>::from_value(0.025); n_pool],
        }],
    };
    let vs_d2 = solve_markov_loss_distribution(&m_small_d2, 2.0, &solver)
        .unwrap()
        .expected_portfolio_loss;
    let vs_f64 = eval_f64(sig_s, jmp_s);
    assert!((vs_d2.val() - vs_f64).abs() < 1e-14);
    let hs = 1e-7_f64;
    let fd_dsig = (eval_f64(sig_s + hs, jmp_s) - eval_f64(sig_s - hs, jmp_s)) / (2.0 * hs);
    let fd_djmp = (eval_f64(sig_s, jmp_s + hs) - eval_f64(sig_s, jmp_s - hs)) / (2.0 * hs);
    // The drift-aware grid has much smaller curvature. The price difference
    // at 1e-7 approaches solver roundoff, so also difference gradients there.
    let h2 = 2.5e-6;
    let fd_d2sig =
        (eval_f64(sig_s + h2, jmp_s) - 2.0 * vs_f64 + eval_f64(sig_s - h2, jmp_s)) / (h2 * h2);
    let fd_d2jmp =
        (eval_f64(sig_s, jmp_s + h2) - 2.0 * vs_f64 + eval_f64(sig_s, jmp_s - h2)) / (h2 * h2);
    for (i, row) in vs_d2.d2.iter().enumerate() {
        let gradient = |bump: f64| {
            let mut bumped = m_small_d2.clone();
            if i == 0 {
                bumped.spread_factor.volatility += Dual2::from_value(bump);
            } else {
                bumped.spread_factor.default_jump += Dual2::from_value(bump);
            }
            solve_markov_loss_distribution(&bumped, 2., &solver)
                .unwrap()
                .expected_portfolio_loss
                .d1
        };
        let (up, down) = (gradient(hs), gradient(-hs));
        for (j, hessian) in row.iter().enumerate() {
            let fd = (up[j] - down[j]) / (2. * hs);
            assert!((hessian - fd).abs() < 1e-5 * fd.abs().max(1.));
        }
    }
    assert!(
        (vs_d2.d1[0] - fd_dsig).abs() < 1e-6 * fd_dsig.abs().max(1e-3),
        "C^2 floor d1[sigma] mismatch: ad={:.8e} fd={fd_dsig:.8e}",
        vs_d2.d1[0]
    );
    assert!(
        (vs_d2.d1[1] - fd_djmp).abs() < 1e-6 * fd_djmp.abs().max(1e-3),
        "C^2 floor d1[jump] mismatch: ad={:.8e} fd={fd_djmp:.8e}",
        vs_d2.d1[1]
    );
    assert!(
        (vs_d2.d2[0][0] - fd_d2sig).abs() < 1e-3 * fd_d2sig.abs().max(1.0),
        "C^2 floor d2[sigma,sigma] mismatch: ad={:.8e} fd={fd_d2sig:.8e}",
        vs_d2.d2[0][0]
    );
    assert!(
        (vs_d2.d2[1][1] - fd_d2jmp).abs() < 1e-3 * fd_d2jmp.abs().max(1.0),
        "C^2 floor d2[jump,jump] mismatch: ad={:.8e} fd={fd_d2jmp:.8e}",
        vs_d2.d2[1][1]
    );

    // 11C. Preserved right-derivative d/d(gamma_J) at gamma_J = 0^+ when mass sits at j = 0,
    //      plus endpoint d/d(X_0) derivatives at both x_bounds endpoints.
    let bounded_cfg = MarkovLossSolverConfig {
        x_grid_points: 11,
        x_bounds: Some((-1.0, 1.0)),
        time_steps_per_year: 12,
        integrator: MarkovTimeIntegrator::LawsonSwayneDirk2,
        positivity_cfl_cap: None,
        ..Default::default()
    };
    let eval_bounded = |x0: f64, jmp: f64| {
        let m = MarkovLossSmileModel {
            pool_size: n_pool,
            spread_factor: SpreadFactorParams {
                mean_reversion: 0.0,
                volatility: 0.0,
                default_jump: jmp,
                initial_factor: x0,
                link: SpreadFactorLink::Exponential,
            },
            downturn_lgd: DownturnLgdSpec::constant(0.40),
            slices: vec![LocalIntensitySlice {
                maturity: 2.0,
                rates_by_default_count: vec![0.05; n_pool],
            }],
        };
        solve_markov_loss_distribution(&m, 2.0, &bounded_cfg)
            .unwrap()
            .expected_portfolio_loss
    };
    let m_j0 = MarkovLossSmileModel {
        pool_size: n_pool,
        spread_factor: SpreadFactorParams {
            mean_reversion: Dual::<1>::from_value(0.0),
            volatility: Dual::<1>::from_value(0.0),
            default_jump: Dual::<1>::variable(0.0, 0),
            initial_factor: Dual::<1>::from_value(-1.0),
            link: SpreadFactorLink::Exponential,
        },
        downturn_lgd: DownturnLgdSpec::constant(Dual::<1>::from_value(0.40)),
        slices: vec![LocalIntensitySlice {
            maturity: 2.0,
            rates_by_default_count: vec![Dual::<1>::from_value(0.05); n_pool],
        }],
    };
    let loss_j0 = solve_markov_loss_distribution(&m_j0, 2.0, &bounded_cfg)
        .unwrap()
        .expected_portfolio_loss;
    let hj = 1e-6_f64;
    let fd_jmp_right = (eval_bounded(-1.0, hj) - eval_bounded(-1.0, 0.0)) / hj;
    assert!(
        loss_j0.d[0] > 1e-4 && (loss_j0.d[0] - fd_jmp_right).abs() < 1e-4 * fd_jmp_right,
        "j=0 right-derivative d/d(gamma_J) at 0^+ mismatch: ad={:.8e} fd={fd_jmp_right:.8e}",
        loss_j0.d[0]
    );

    for &(x0_end, sign) in &[(-1.0_f64, 1.0_f64), (1.0_f64, -1.0_f64)] {
        let m_x0 = MarkovLossSmileModel {
            pool_size: n_pool,
            spread_factor: SpreadFactorParams {
                mean_reversion: Dual::<1>::from_value(0.0),
                volatility: Dual::<1>::from_value(0.0),
                default_jump: Dual::<1>::from_value(0.0),
                initial_factor: Dual::<1>::variable(x0_end, 0),
                link: SpreadFactorLink::Exponential,
            },
            downturn_lgd: DownturnLgdSpec::constant(Dual::<1>::from_value(0.40)),
            slices: vec![LocalIntensitySlice {
                maturity: 2.0,
                rates_by_default_count: vec![Dual::<1>::from_value(0.05); n_pool],
            }],
        };
        let loss_x0 = solve_markov_loss_distribution(&m_x0, 2.0, &bounded_cfg)
            .unwrap()
            .expected_portfolio_loss;
        let fd_x0 = sign * (eval_bounded(x0_end + sign * hj, 0.0) - eval_bounded(x0_end, 0.0)) / hj;
        assert!(
            loss_x0.d[0] > 1e-4 && (loss_x0.d[0] - fd_x0).abs() < 1e-4 * fd_x0,
            "x_bounds endpoint X_0={x0_end} d/d(X_0) mismatch: ad={:.8e} fd={fd_x0:.8e}",
            loss_x0.d[0]
        );
    }
}

// ============================================================================
// Test 12: MarkovEtlSliceTarget Constructors Rollback & Validation
// ============================================================================

#[test]
fn test_12_etl_slice_target_constructors_rollback_and_validation() {
    let _guard = TapeScope::guard_with_capacity(262_144);
    let (e1_tv, e2_tv, el_tv) =
        TapeScope::with_active(|t| (t.input(0.012), t.input(0.008), t.input(0.030)));

    let assert_zero_leak = |label: &str, f: &dyn Fn() -> bool| {
        let before = TapeScope::with_active(|t| t.len());
        assert!(f(), "expected InvalidInput for case: {label}");
        let after = TapeScope::with_active(|t| t.len());
        assert_eq!(
            before, after,
            "tape leak on '{label}': before={before} after={after}"
        );
    };

    // 12A. from_mezzanine_tranches validation and rollback after active acc += etl.
    assert_zero_leak("from_mezzanine_tranches maturity <= 0", &|| {
        matches!(
            MarkovEtlSliceTarget::from_mezzanine_tranches(0.0, &[(0.0, 0.05, e1_tv)], None),
            Err(MarkovLossSmileError::InvalidInput(_))
        )
    });
    assert_zero_leak(
        "from_mezzanine_tranches failure on 2nd tranche rolls back 1st",
        &|| {
            matches!(
                MarkovEtlSliceTarget::from_mezzanine_tranches(
                    3.0,
                    &[(0.0, 0.05, e1_tv), (0.05, 0.15, TapeVar::from_f64(-0.001))],
                    None,
                ),
                Err(MarkovLossSmileError::InvalidInput(_))
            )
        },
    );
    assert_zero_leak(
        "from_mezzanine_tranches index_expected_loss <= top base ETL",
        &|| {
            matches!(
                MarkovEtlSliceTarget::from_mezzanine_tranches(
                    3.0,
                    &[(0.0, 0.05, e1_tv), (0.05, 0.15, e2_tv)],
                    Some(TapeVar::from_f64(0.015)),
                ),
                Err(MarkovLossSmileError::InvalidInput(_))
            )
        },
    );
    assert_zero_leak(
        "from_mezzanine_tranches non-finite index_expected_loss",
        &|| {
            matches!(
                MarkovEtlSliceTarget::from_mezzanine_tranches(
                    3.0,
                    &[(0.0, 0.05, e1_tv)],
                    Some(TapeVar::from_f64(f64::NAN)),
                ),
                Err(MarkovLossSmileError::InvalidInput(_))
            )
        },
    );
    let ok_slice = MarkovEtlSliceTarget::from_mezzanine_tranches(
        3.0,
        &[(0.0, 0.05, e1_tv), (0.05, 0.15, e2_tv)],
        Some(el_tv),
    )
    .unwrap();
    let g = TapeScope::gradient_from(ok_slice.base_expected_tranche_losses[1]);
    assert!((g.gradient(e1_tv) - 1.0).abs() < 1e-14);
    assert!((g.gradient(e2_tv) - 1.0).abs() < 1e-14);

    // 12B. from_arbitrage_free_etl_surface validation and rollback after spline TapeVar eval.
    let (y1, y2, y3) = TapeScope::with_active(|t| (t.input(0.018), t.input(0.032), t.input(0.042)));
    let spline = ql_credit::MonotoneConcaveHermiteSpline::try_new(
        vec![0.0, 0.05, 0.15, 0.60],
        vec![TapeVar::zero(), y1, y2, y3],
    )
    .unwrap();
    let active_surf = ql_credit::ArbitrageFreeEtlSurface {
        detachments: vec![0.05, 0.15],
        base_correlations: vec![TapeVar::from_f64(0.25), TapeVar::from_f64(0.40)],
        base_expected_tranche_losses: vec![y1, y2],
        secant_slopes: vec![y1 / 0.05, (y2 - y1) / 0.10],
        index_expected_loss: y3,
        max_loss_fraction: TapeVar::from_f64(0.60),
        maturity: 3.0,
        payment_times: vec![1.0, 2.0, 3.0],
        accrual_fractions: vec![1.0, 1.0, 1.0],
        settles_accrual: true,
        etl_spline: spline,
    };
    assert_zero_leak("from_arbitrage_free_etl_surface maturity <= 0", &|| {
        let mut bad = active_surf.clone();
        bad.maturity = 0.0;
        matches!(
            MarkovEtlSliceTarget::from_arbitrage_free_etl_surface(&bad, &[0.05, 0.10], true),
            Err(MarkovLossSmileError::InvalidInput(_))
        )
    });
    assert_zero_leak(
        "from_arbitrage_free_etl_surface index EL <= top base rolls back spline",
        &|| {
            let mut bad = active_surf.clone();
            bad.index_expected_loss = TapeVar::from_f64(1e-9);
            matches!(
                MarkovEtlSliceTarget::from_arbitrage_free_etl_surface(&bad, &[0.05, 0.10], true),
                Err(MarkovLossSmileError::InvalidInput(_))
            )
        },
    );
    let ok_surf =
        MarkovEtlSliceTarget::from_arbitrage_free_etl_surface(&active_surf, &[0.05, 0.10], true)
            .unwrap();
    assert_eq!(ok_surf.base_expected_tranche_losses.len(), 2);
    assert!(ok_surf.base_expected_tranche_losses[1].has_nonzero_derivative_lanes());
}

// ============================================================================
// Test 13: Bermudan Alignment, Small Horizons, Smile Config Validation & MC OU Decay
// ============================================================================

#[test]
fn test_13_bermudan_alignment_small_horizons_config_validation_and_mc_ou_decay() {
    let model = rich_2d_model(16);
    let disc = MarkovDiscountCurve::Flat { rate: 0.03 };
    let cfg = MarkovLossSolverConfig {
        x_grid_points: 11,
        time_steps_per_year: 12,
        ..Default::default()
    };

    // 13A. Bermudan tranche swaption requires exercise dates aligned within 1e-12 to period boundaries.
    let make_swaption = |ex: Vec<f64>, pay: Vec<f64>| MarkovTrancheSwaptionSpec {
        side: MarkovOptionSide::Payer,
        notional: 100.0,
        attachment: 0.03,
        detachment: 0.10,
        forward_convention: ForwardTrancheConvention::SpotAttachmentForwardWindow,
        exercise_times: ex,
        payment_times: pay,
        accrual_fractions: Vec::new(),
        strike_spread: 0.02,
        strike_upfront_fraction: 0.0,
        settles_accrual: true,
    };
    // Mid-coupon exercise before first payment (0.75 inside (0.5, 1.0)).
    assert!(matches!(
        price_markov_tranche_swaption(
            &model,
            &make_swaption(vec![0.5, 0.75], vec![1.0, 1.5, 2.0]),
            &disc,
            &cfg
        ),
        Err(MarkovLossSmileError::InvalidInput(_))
    ));
    // 5e-10-offset exercise knot near payment boundary.
    assert!(matches!(
        price_markov_tranche_swaption(
            &model,
            &make_swaption(vec![1.0 - 5e-10], vec![0.5, 1.0, 1.5, 2.0]),
            &disc,
            &cfg
        ),
        Err(MarkovLossSmileError::InvalidInput(_))
    ));
    assert!(matches!(
        price_markov_tranche_swaption(
            &model,
            &make_swaption(vec![0.5, 1.0 - 5e-10], vec![1.0, 1.5, 2.0]),
            &disc,
            &cfg
        ),
        Err(MarkovLossSmileError::InvalidInput(_))
    ));
    // Cleanly aligned Bermudan succeeds.
    let berm = price_markov_tranche_swaption(
        &model,
        &make_swaption(vec![0.5, 1.0, 1.5], vec![1.0, 1.5, 2.0]),
        &disc,
        &cfg,
    )
    .unwrap();
    assert!(berm.npv.is_finite() && berm.npv > 0.0);
    for near in [1. - 5e-13, 1. + 5e-13] {
        let snapped = price_markov_tranche_swaption(
            &model,
            &make_swaption(vec![0.5, near, 1.5], vec![1.0, 1.5, 2.0]),
            &disc,
            &cfg,
        )
        .unwrap();
        assert_eq!(snapped.npv, berm.npv);
    }

    // 13B. Small horizons (1e-13) and nearest-knot selection (expiry = 5e-12 in (1e-12, 1e-11]).
    let snap_tiny = solve_markov_loss_distribution(&model, 1e-13, &cfg).unwrap();
    assert!((snap_tiny.total_mass - 1.0).abs() < 1e-14);
    let snaps_multi =
        solve_markov_loss_distributions_at_times(&model, &[1e-13, 1.0], &cfg).unwrap();
    let snap_1y = solve_markov_loss_distribution(&model, 1.0, &cfg).unwrap();
    assert_eq!(snaps_multi.len(), 2);
    assert!((snaps_multi[0].time - 1e-13).abs() < 1e-20);
    assert!(
        (snaps_multi[1].expected_portfolio_loss - snap_1y.expected_portfolio_loss).abs() < 1e-14
    );

    let (_, cum_losses) = model.downturn_lgd.loss_schedule(model.pool_size);
    let mut payoff = Vec::with_capacity((model.pool_size + 1) * cfg.x_grid_points);
    for &ln in &cum_losses {
        for _ in 0..cfg.x_grid_points {
            payoff.push(ln);
        }
    }
    let bwd_tiny = evaluate_markov_backward_terminal(&model, &disc, 1e-13, &payoff, &cfg).unwrap();
    assert!(bwd_tiny.tower_law_error < 1e-13);
    assert!(
        bwd_tiny.value_at_zero > 0.0,
        "expected non-zero 1-step loss expectation over [0, 1e-13], got {}",
        bwd_tiny.value_at_zero
    );

    let tiny_expiry = 5e-12_f64;
    let tiny_smile = price_markov_cdx_option_smile(
        &model,
        &MarkovCdxOptionSmileSpec {
            expiry: tiny_expiry,
            payment_times: vec![0.5, 1.0],
            accrual_fractions: Vec::new(),
            strikes: vec![0.01],
            notional: 100.0,
            include_fep: true,
            settles_accrual: true,
        },
        &disc,
        &cfg,
    )
    .unwrap();
    assert!(
        tiny_smile.points[0].tower_law_error < 1e-12,
        "tiny expiry CDX smile tower error {:.3e}",
        tiny_smile.points[0].tower_law_error
    );
    let tiny_swpt = price_markov_tranche_swaption(
        &model,
        &make_swaption(vec![tiny_expiry], vec![0.5, 1.0]),
        &disc,
        &cfg,
    )
    .unwrap();
    assert!(tiny_swpt.tower_law_error.unwrap() < 1e-12);

    // 13C. MarkovSmileCalibrationConfig validation (step_tol, initial_lm_damping, jump_bounds).
    let base_smile = price_markov_cdx_option_smile(
        &model,
        &MarkovCdxOptionSmileSpec {
            expiry: 1.0,
            payment_times: vec![1.5, 2.0],
            accrual_fractions: Vec::new(),
            strikes: vec![0.008, 0.015],
            notional: 100.0,
            include_fep: true,
            settles_accrual: true,
        },
        &disc,
        &cfg,
    )
    .unwrap();
    let q2 = vec![
        MarkovCdxOptionQuote {
            side: MarkovOptionSide::Receiver,
            strike_spread: 0.008,
            target_price: base_smile.points[0].receiver_price,
            weight: 1.0,
        },
        MarkovCdxOptionQuote {
            side: MarkovOptionSide::Payer,
            strike_spread: 0.015,
            target_price: base_smile.points[1].payer_price,
            weight: 1.0,
        },
    ];
    let base_sm_cfg = MarkovSmileCalibrationConfig {
        slice_cfg: MarkovSliceCalibrationConfig {
            solver: cfg.clone(),
            ..Default::default()
        },
        ..Default::default()
    };
    let bad_cfgs = [
        MarkovSmileCalibrationConfig {
            step_tol: -1e-6,
            ..base_sm_cfg.clone()
        },
        MarkovSmileCalibrationConfig {
            step_tol: f64::NAN,
            ..base_sm_cfg.clone()
        },
        MarkovSmileCalibrationConfig {
            initial_lm_damping: 0.0,
            ..base_sm_cfg.clone()
        },
        MarkovSmileCalibrationConfig {
            initial_lm_damping: f64::INFINITY,
            ..base_sm_cfg.clone()
        },
        MarkovSmileCalibrationConfig {
            calibrate_jump: true,
            jump_bounds: (0.14, 0.14),
            ..base_sm_cfg.clone()
        },
    ];
    for (idx, bad) in bad_cfgs.iter().enumerate() {
        let r = calibrate_markov_cdx_option_smile(
            &model,
            1.0,
            &[1.5, 2.0],
            &[],
            100.0,
            true,
            true,
            &q2,
            &disc,
            None,
            bad,
        );
        assert!(
            matches!(r, Err(MarkovLossSmileError::InvalidInput(_))),
            "bad smile config case {idx} should fail with InvalidInput, got {r:?}"
        );
    }
    // Zero-width jump_bounds + step_tol == 0.0 is valid when calibrate_jump == false.
    let ok_1d = calibrate_markov_cdx_option_smile(
        &model,
        1.0,
        &[1.5, 2.0],
        &[],
        100.0,
        true,
        true,
        &q2[1..],
        &disc,
        None,
        &MarkovSmileCalibrationConfig {
            calibrate_jump: false,
            jump_bounds: (0.0, 0.0),
            step_tol: 0.0,
            ..base_sm_cfg
        },
    )
    .unwrap();
    assert!((ok_1d.calibrated_volatility - model.spread_factor.volatility).abs() < 1e-8);

    // 13D. ContinuousJumpDiffusion MC intra-step OU decay matches exact Duhamel analytical E[X_T]
    //      even on a single coarse macro-step (time_steps_per_year = 1, dt = 1.0).
    let (n_ou, lam_ou, kappa_ou, gamma_ou, t_ou) = (20usize, 0.05_f64, 2.0_f64, 0.5_f64, 1.0_f64);
    let ou_model = MarkovLossSmileModel {
        pool_size: n_ou,
        spread_factor: SpreadFactorParams {
            mean_reversion: kappa_ou,
            volatility: 0.0,
            default_jump: gamma_ou,
            initial_factor: 0.0,
            link: SpreadFactorLink::ScaledExponential { beta_x: 1e-12 },
        },
        downturn_lgd: DownturnLgdSpec::constant(0.40),
        slices: vec![LocalIntensitySlice {
            maturity: t_ou,
            rates_by_default_count: vec![lam_ou; n_ou],
        }],
    };
    let mc_ou = simulate_markov_loss_mc(
        &ou_model,
        &MarkovMcConfig {
            mode: MarkovMcMode::ContinuousJumpDiffusion {
                time_steps_per_year: 1,
            },
            num_paths: 100_000,
            seed: 987_654,
            horizon: t_ou,
            ..Default::default()
        },
    )
    .unwrap();
    let exact_ex =
        (n_ou as f64) * gamma_ou * lam_ou * ((-lam_ou * t_ou).exp() - (-kappa_ou * t_ou).exp())
            / (kappa_ou - lam_ou);
    assert!(
        (mc_ou.mean_spread_factor - exact_ex).abs() < 4.0 * mc_ou.se_spread_factor,
        "MC ContinuousJumpDiffusion OU jump decay mismatch: mc={:.6} +/- {:.6} vs exact={:.6}",
        mc_ou.mean_spread_factor,
        mc_ou.se_spread_factor,
        exact_ex
    );
}

#[test]
fn test_14_mc_event_cap_and_close_knot_exact_grid_index_matching() {
    let model = MarkovLossSmileModel {
        pool_size: 25,
        spread_factor: SpreadFactorParams {
            mean_reversion: 0.6,
            volatility: 0.35,
            default_jump: 0.15,
            initial_factor: 0.0,
            link: SpreadFactorLink::ScaledExponential { beta_x: 0.8 },
        },
        downturn_lgd: DownturnLgdSpec::constant(0.40),
        slices: vec![
            LocalIntensitySlice {
                maturity: 1.0,
                rates_by_default_count: vec![0.04; 25],
            },
            LocalIntensitySlice {
                maturity: 2.0,
                rates_by_default_count: vec![0.05; 25],
            },
        ],
    };

    // 14A. Enforce max_events_per_path <= MAX_MARKOV_MC_EVENTS_PER_PATH in both MC modes
    //      and enforce PathEventCapExceeded in ContinuousJumpDiffusion.
    for mode in [
        MarkovMcMode::ExactCtmcGillespie,
        MarkovMcMode::ContinuousJumpDiffusion {
            time_steps_per_year: 12,
        },
    ] {
        let err_cap = simulate_markov_loss_mc(
            &model,
            &MarkovMcConfig {
                mode,
                num_paths: 8,
                horizon: 1.0,
                max_events_per_path: MAX_MARKOV_MC_EVENTS_PER_PATH + 1,
                ..Default::default()
            },
        )
        .unwrap_err();
        assert!(
            matches!(err_cap, MarkovLossSmileError::GridCapExceeded(_)),
            "mode {mode:?}: expected GridCapExceeded for max_events_per_path > cap, got {err_cap:?}"
        );
    }

    let high_intensity = MarkovLossSmileModel::homogeneous_binomial(40, 0.25, 0.40, 2.0);
    let err_cjd = simulate_markov_loss_mc(
        &high_intensity,
        &MarkovMcConfig {
            mode: MarkovMcMode::ContinuousJumpDiffusion {
                time_steps_per_year: 8,
            },
            num_paths: 64,
            seed: 42,
            horizon: 2.0,
            max_events_per_path: 1,
            ..Default::default()
        },
    )
    .unwrap_err();
    assert!(
        matches!(err_cjd, MarkovLossSmileError::PathEventCapExceeded(1)),
        "expected ContinuousJumpDiffusion PathEventCapExceeded(1), got {err_cjd:?}"
    );

    // 14B. Close knot spacing (1.0 and 1.0 + 5e-12, inside (1e-12, 1e-11]): exact grid-index
    //      matching preserves distinct snapshots, AD slice sensitivities, and forward/backward parity.
    let t_a = 1.0_f64;
    let t_b = 1.0_f64 + 5e-12;
    let cfg = MarkovLossSolverConfig {
        x_grid_points: 11,
        time_steps_per_year: 12,
        ..Default::default()
    };
    let cfg_extra_a = MarkovLossSolverConfig {
        extra_time_knots: vec![t_a],
        ..cfg.clone()
    };
    let snaps_ab = solve_markov_loss_distributions_at_times(&model, &[t_a, t_b], &cfg).unwrap();
    let snap_b_single = solve_markov_loss_distribution(&model, t_b, &cfg_extra_a).unwrap();
    assert!(
        snaps_ab[1].expected_portfolio_loss > snaps_ab[0].expected_portfolio_loss,
        "1.0 + 5e-12 snapshot must advance past 1.0 rather than snapping prematurely"
    );
    assert!(
        (snaps_ab[1].expected_portfolio_loss - snap_b_single.expected_portfolio_loss).abs() < 1e-15,
        "multi-horizon vs single-horizon mismatch at 1.0 + 5e-12: {:.16e} vs {:.16e}",
        snaps_ab[1].expected_portfolio_loss,
        snap_b_single.expected_portfolio_loss
    );

    // AD sensitivity wrt slice-2 rate at t_b must be strictly positive (slice 2 active on (1.0, t_b])
    // and match single-horizon Dual<1>.
    let model_d1 = MarkovLossSmileModel {
        pool_size: model.pool_size,
        spread_factor: SpreadFactorParams {
            mean_reversion: Dual::<1>::from_value(model.spread_factor.mean_reversion),
            volatility: Dual::from_value(model.spread_factor.volatility),
            default_jump: Dual::from_value(model.spread_factor.default_jump),
            initial_factor: Dual::from_value(model.spread_factor.initial_factor),
            link: SpreadFactorLink::ScaledExponential { beta_x: 0.8 },
        },
        downturn_lgd: DownturnLgdSpec::constant(Dual::from_value(0.40)),
        slices: vec![
            LocalIntensitySlice {
                maturity: 1.0,
                rates_by_default_count: vec![Dual::from_value(0.04); 25],
            },
            LocalIntensitySlice {
                maturity: 2.0,
                rates_by_default_count: vec![Dual::variable(0.05, 0); 25],
            },
        ],
    };
    let snaps_d1 = solve_markov_loss_distributions_at_times(&model_d1, &[t_a, t_b], &cfg).unwrap();
    let single_d1 = solve_markov_loss_distribution(&model_d1, t_b, &cfg_extra_a).unwrap();
    assert!(snaps_d1[0].expected_portfolio_loss.d[0].abs() < 1e-15);
    assert!(
        snaps_d1[1].expected_portfolio_loss.d[0] > 0.0,
        "slice-2 AD sensitivity at 1.0 + 5e-12 must be positive"
    );
    assert!(
        (snaps_d1[1].expected_portfolio_loss.d[0] - single_d1.expected_portfolio_loss.d[0]).abs()
            < 1e-15
    );

    // Forward CDO tranche vs European tranche swaption parity when extra_time_knots has 1.0 + 5e-12
    // adjacent to start / exercise / payment knot 1.0.
    let disc = MarkovDiscountCurve::Flat { rate: 0.03 };
    let cfg_close_extra = MarkovLossSolverConfig {
        extra_time_knots: vec![t_b, 1.5 + 5e-12],
        ..cfg
    };
    for conv in [
        ForwardTrancheConvention::SpotAttachmentForwardWindow,
        ForwardTrancheConvention::IncrementalLossReset,
    ] {
        let tr = price_markov_cdo_tranche(
            &model,
            &MarkovCdoTrancheSpec {
                side: ProtectionSide::Buyer,
                notional: 100.0,
                attachment: 0.03,
                detachment: 0.12,
                start_time: 1.0,
                forward_convention: conv,
                payment_times: vec![1.5, 2.0],
                accrual_fractions: Vec::new(),
                running_spread: 0.02,
                upfront_fraction: 0.0,
                settles_accrual: true,
            },
            &disc,
            &cfg_close_extra,
        )
        .unwrap();
        let make_swpt = |side| MarkovTrancheSwaptionSpec {
            side,
            notional: 100.0,
            attachment: 0.03,
            detachment: 0.12,
            forward_convention: conv,
            exercise_times: vec![1.0],
            payment_times: vec![1.5, 2.0],
            accrual_fractions: Vec::new(),
            strike_spread: 0.02,
            strike_upfront_fraction: 0.0,
            settles_accrual: true,
        };
        let pay = price_markov_tranche_swaption(
            &model,
            &make_swpt(MarkovOptionSide::Payer),
            &disc,
            &cfg_close_extra,
        )
        .unwrap();
        let rec = price_markov_tranche_swaption(
            &model,
            &make_swpt(MarkovOptionSide::Receiver),
            &disc,
            &cfg_close_extra,
        )
        .unwrap();
        assert!(pay.tower_law_error.unwrap() < 1e-12);
        assert!(rec.tower_law_error.unwrap() < 1e-12);
        assert!(
            ((pay.npv - rec.npv) - tr.npv).abs() < 1e-12,
            "{conv:?}: swaption put-call parity vs forward tranche mismatch under 5e-12 close knot: {:.3e} vs {:.3e}",
            pay.npv - rec.npv,
            tr.npv
        );
    }
}

#[test]
fn one_name_calibration_recovers_the_log_survival_hazard() {
    type J = ql_ad::Jet1<Dual2<1>>;
    let base = MarkovLossBaseSpec {
        pool_size: 1,
        spread_factor: SpreadFactorParams::deterministic(),
        downturn_lgd: DownturnLgdSpec::constant(J::from_f64(0.4)),
    };
    let target = MarkovEtlSliceTarget {
        maturity: 1.,
        detachments: vec![0.9],
        base_expected_tranche_losses: vec![J::variable(Dual2::variable(0.1, 0))],
        index_expected_loss: None,
    };
    let cfg = MarkovSliceCalibrationConfig {
        solver: MarkovLossSolverConfig::pure_birth_1d(8),
        ..Default::default()
    };
    let fit = calibrate_markov_local_contagion_slices(&base, &[target], &cfg).unwrap();
    // At 60% LGD the 0–90% tranche bears the entire default loss.
    // h = -log(1 - ETL / 0.6), up to the forward solver's time error.
    let h = fit.calibrated_model.slices[0].rates_by_default_count[0];
    assert!((h.v.val + (-0.1_f64 / 0.6).ln_1p()).abs() < 1e-12);
    assert!((h.dv.val - 2.).abs() < 1e-11);
    assert!((h.dv.d1[0] - 4.).abs() < 1e-9);
    assert!((h.dv.d2[0][0] - 16.).abs() < 1e-7, "{h:?}");
    assert!(fit.residuals[0].dv.d2[0][0].abs() < 1e-10);
}

#[test]
fn overdetermined_smile_carries_the_inner_slice_curvature() {
    fn solve<T: Real>(p: T) -> T {
        let c = T::from_f64;
        let mut model = MarkovLossSmileModel::homogeneous_binomial(6, c(0.03), c(0.40), 2.);
        model.spread_factor = SpreadFactorParams {
            mean_reversion: c(0.45),
            volatility: c(0.40),
            default_jump: c(0.05),
            initial_factor: c(0.),
            link: SpreadFactorLink::Exponential,
        };
        let slices = [MarkovEtlSliceTarget {
            maturity: 2.,
            detachments: vec![0.20],
            base_expected_tranche_losses: vec![c(0.035)],
            index_expected_loss: None,
        }];
        let cfg = MarkovSmileCalibrationConfig {
            slice_cfg: MarkovSliceCalibrationConfig {
                solver: MarkovLossSolverConfig {
                    x_grid_points: 7,
                    time_steps_per_year: 4,
                    positivity_cfl_cap: None,
                    ..Default::default()
                },
                ..Default::default()
            },
            calibrate_jump: false,
            ..Default::default()
        };
        let discount = MarkovDiscountCurve::Flat { rate: c(0.02) };
        let quotes = [(0.014, c(1.7)), (0.025, p)].map(|(k, y)| MarkovCdxOptionQuote {
            side: MarkovOptionSide::Payer,
            strike_spread: c(k),
            target_price: y,
            weight: c(1.),
        });
        let r = calibrate_markov_cdx_option_smile(
            &model,
            0.5,
            &[1., 1.5, 2.],
            &[],
            c(100.),
            true,
            true,
            &quotes,
            &discount,
            Some(&slices),
            &cfg,
        )
        .unwrap();
        // Two quotes for one parameter imply a nonzero residual. The second
        // derivative of the optimum thus uses third derivatives of slice prices.
        assert!(r.option_max_abs_error.val() > 0.01);
        assert!(r.slice_max_abs_error.unwrap().val() < 1e-10);
        r.calibrated_volatility
    }

    let p = 1.1;
    let y = solve(Dual2::<1>::variable(p, 0));
    let h = 2e-5;
    let up = solve(Dual2::<1>::variable(p + h, 0));
    let down = solve(Dual2::<1>::variable(p - h, 0));
    assert!((y.d1[0] - (up.val - down.val) / (2. * h)).abs() < 2e-8);
    assert!((y.d2[0][0] - (up.d1[0] - down.d1[0]) / (2. * h)).abs() < 2e-7);
    let third = solve(ql_ad::Jet1::<Dual2<1>>::variable(Dual2::variable(p, 0)))
        .dv
        .d2[0][0];
    assert!((third - (up.d2[0][0] - down.d2[0][0]) / (2. * h)).abs() < 2e-6);

    let guard = TapeScope::guard_with_hessian();
    let x = TapeScope::with_active(|t| t.input(p));
    let v = solve(x);
    let tape = guard.stop().unwrap();
    let (price, grad, hess) = tape.value_grad_and_hessian(&v, &[x]);
    assert!((price - y.val).abs() < 1e-12);
    assert!((grad[0] - y.d1[0]).abs() < 1e-11);
    assert!((hess[0][0] - y.d2[0][0]).abs() < 1e-10);
}

#[test]
fn one_node_follows_the_deterministic_ou_clock() {
    // One-name survival is exp(-0.2 * ∫ exp(beta * X0 * exp(-k t)) dt).
    // Independent high-precision quadrature, differentiating under the integral.
    let cfg = MarkovLossSolverConfig::pure_birth_1d(64);
    for (x0, beta_x, k, p, dp, ddp) in [
        (
            1.,
            1.,
            1.,
            0.3179443761319099,
            -0.0639157683150345,
            0.0493444103260325,
        ),
        (
            -2.,
            0.5,
            1.,
            0.10237812366036395,
            0.02731800250468675,
            -0.009752162059488503,
        ),
        (
            1.,
            1.,
            0.,
            0.4193785977026369,
            -0.1578292607079331,
            0.16753657313909417,
        ),
        (
            -2.,
            0.5,
            1e-14,
            0.07093436203460769,
            0.03417841477062981,
            -0.0012573536125946772,
        ),
        (
            1.,
            1.,
            250.,
            0.1821319976504373,
            -3.449183999687053e-6,
            2.757892579905179e-8,
        ),
    ] {
        let c = Dual2::<1>::from_value;
        let mut model = MarkovLossSmileModel::homogeneous_binomial(1, c(0.2), c(0.4), 1.);
        model.spread_factor.initial_factor = c(x0);
        model.spread_factor.link = SpreadFactorLink::ScaledExponential { beta_x };
        model.spread_factor.mean_reversion = Dual2::variable(k, 0);
        let snap = solve_markov_loss_distribution(&model, 1., &cfg).unwrap();
        let q = snap.expected_default_count;
        assert!((q.val - p).abs() < 5e-13, "{q:?}");
        assert!((q.d1[0] - dp).abs() < 5e-13, "{q:?}");
        assert!((q.d2[0][0] - ddp).abs() < 5e-13, "{q:?}");
        assert!((snap.x_grid[0].val - x0 * (-k).exp()).abs() < 2e-15);
        let terminal = evaluate_markov_backward_terminal(
            &model,
            &MarkovDiscountCurve::Flat { rate: c(0.) },
            1.,
            &[c(0.), c(1.)],
            &cfg,
        )
        .unwrap();
        assert!((terminal.value_at_zero.val - p).abs() < 5e-13);
        assert!(terminal.tower_law_error.val < 1e-13);
    }
    let mut model = MarkovLossSmileModel::homogeneous_binomial(1, 0.2, 0.4, 1.);
    model.spread_factor.initial_factor = 1.;
    model.spread_factor.mean_reversion = 1.;
    let snap = solve_markov_loss_distribution(&model, 1., &Default::default()).unwrap();
    assert_eq!(
        snap.x_grid.len(),
        MarkovLossSolverConfig::default().x_grid_points
    );
    assert!((snap.expected_default_count - 0.3179443761319099).abs() < 0.01);
    let mc = simulate_markov_loss_mc(
        &model,
        &MarkovMcConfig {
            solver_cfg: cfg,
            horizon: 1.,
            num_paths: 10000,
            ..Default::default()
        },
    )
    .unwrap();
    assert!((mc.mean_default_count - 0.3179443761319099).abs() < 4. * mc.se_default_count);
    assert!((mc.mean_spread_factor - (-1_f64).exp()).abs() < 2e-13);
    assert_eq!(mc.se_spread_factor, 0.);
}

#[test]
fn adjacent_markov_slices_keep_their_own_intensity() {
    let cfg = MarkovLossSolverConfig::pure_birth_1d(12);
    for (a, b) in [(0., 1e-16), (1., 1_f64.next_up()), (1., 1. + 5e-13)] {
        let rate = 0.1 / (b - a);
        let mut model = MarkovLossSmileModel::homogeneous_binomial(1, rate, 0.4, b);
        if a > 0. {
            model.slices.insert(
                0,
                LocalIntensitySlice {
                    maturity: a,
                    rates_by_default_count: vec![0.],
                },
            );
        }
        let snapshots = solve_markov_loss_distributions_at_times(&model, &[b, a], &cfg).unwrap();
        assert_eq!(snapshots[1].expected_default_count, 0.);
        let expected = -(-0.1_f64).exp_m1();
        assert!((snapshots[0].expected_default_count - expected).abs() < 2e-10);
        let mc = simulate_markov_loss_mc(
            &model,
            &MarkovMcConfig {
                solver_cfg: cfg.clone(),
                horizon: b,
                num_paths: 5000,
                ..Default::default()
            },
        )
        .unwrap();
        assert!((mc.mean_default_count - expected).abs() < 4. * mc.se_default_count);
    }
}

#[test]
fn markov_mc_keeps_ou_variance_and_rejects_nonfinite_rates() {
    let mut m = MarkovLossSmileModel::homogeneous_binomial(1, 0., 0.4, 1.);
    let mut cfg = MarkovMcConfig {
        mode: MarkovMcMode::ContinuousJumpDiffusion {
            time_steps_per_year: 1,
        },
        num_paths: 10000,
        horizon: 1e-7,
        ..Default::default()
    };
    m.spread_factor.mean_reversion = 1e-10;
    m.spread_factor.volatility = 1.;
    let mc = simulate_markov_loss_mc(&m, &cfg).unwrap();
    assert!((mc.se_spread_factor / 1e-11_f64.sqrt() - 1.).abs() < 0.03);
    m.spread_factor = SpreadFactorParams {
        initial_factor: 1e308,
        link: SpreadFactorLink::ScaledExponential { beta_x: 1e-308 },
        ..SpreadFactorParams::deterministic()
    };
    let mc = simulate_markov_loss_mc(&m, &cfg).unwrap();
    assert_eq!((mc.mean_spread_factor, mc.se_spread_factor), (1e308, 0.));
    m.slices[0].rates_by_default_count[0] = f64::MAX;
    for mode in [cfg.mode, MarkovMcMode::ExactCtmcGillespie] {
        cfg.mode = mode;
        cfg.solver_cfg = MarkovLossSolverConfig::pure_birth_1d(1);
        assert!(matches!(
            simulate_markov_loss_mc(&m, &cfg),
            Err(MarkovLossSmileError::NonFiniteResult(_))
        ));
    }
}

#[test]
fn saturated_markov_layer_keeps_its_width_and_detachment_tie() {
    let c = Dual::<1>::from_value;
    let m = MarkovLossSmileModel::homogeneous_binomial(1, c(0.2), c(0.4), 1.);
    let s =
        solve_markov_loss_distribution(&m, 1., &MarkovLossSolverConfig::pure_birth_1d(64)).unwrap();
    let loss = s.cumulative_losses[1].val;
    let p = s.default_count_pmf[1].val;
    for d in [1e-18, loss.next_down(), loss, loss.next_up()] {
        let etl = s.expected_tranche_loss(c(0.), Dual::variable(d, 0));
        assert_eq!(etl.val, p * loss.min(d));
        assert_eq!(etl.d[0], if d <= loss { p } else { 0. });
    }
}

#[test]
fn spread_iv_round_trips_small_positive_time_values() {
    for side in [MarkovOptionSide::Payer, MarkovOptionSide::Receiver] {
        let call = side == MarkovOptionSide::Payer;
        for (f, t, sigma) in [(0.02, 1., 1e-13), (0.02, 1e-8, 100.), (1e-100, 1., 0.2)] {
            let price = ql_vol::black76_price(f, f, sigma, t, 4., call);
            let iv = invert_black_spread_implied_vol(side, f, f, 4., t, price).unwrap();
            assert!((iv / sigma - 1.).abs() < 2e-13);
        }
        let p = Dual2::<1>::variable(1e-16, 0);
        let z = Dual2::from_value(0.);
        let iv =
            invert_bachelier_spread_implied_vol(side, z, z, Dual2::from_value(4.), 1., p).unwrap();
        let slope = std::f64::consts::TAU.sqrt() / 4.;
        assert!((iv.val / p.val - slope).abs() < 2e-15);
        assert!((iv.d1[0] - slope).abs() < 2e-15);
        assert_eq!(iv.d2[0][0], 0.);
        assert!(matches!(
            invert_black_spread_implied_vol(side, 0.02, 0.02, 4., 1., 0.),
            Err(MarkovLossSmileError::ArbitrageViolation(_))
        ));
        assert!(matches!(
            invert_black_spread_implied_vol(side, 0.02, 0.02, 4., 1., 0.08),
            Err(MarkovLossSmileError::ArbitrageViolation(_))
        ));
    }
}

#[test]
fn scaled_markov_units_leave_cash_and_deterministic_state_representable() {
    let mut m = MarkovLossSmileModel::homogeneous_binomial(1, 0., 0.4, 1.);
    let cfg = MarkovLossSolverConfig::pure_birth_1d(8);
    let price = |n| {
        price_markov_cdo_tranche(
            &m,
            &MarkovCdoTrancheSpec {
                side: ProtectionSide::Buyer,
                notional: n,
                attachment: 0.,
                detachment: 0.05,
                start_time: 0.,
                forward_convention: ForwardTrancheConvention::SpotAttachmentForwardWindow,
                payment_times: vec![1.],
                accrual_fractions: vec![],
                running_spread: 2.,
                upfront_fraction: 2.,
                settles_accrual: true,
            },
            &MarkovDiscountCurve::Flat { rate: 0. },
            &cfg,
        )
        .unwrap()
    };
    let unit = price(1.);
    let large = price(1e308);
    assert!((large.npv / 1e308 - unit.npv).abs() < 2e-15);
    assert!((large.scheduled_premium_pv / 1e308 - unit.scheduled_premium_pv).abs() < 2e-15);
    assert!((large.upfront_pv / 1e308 - unit.upfront_pv).abs() < 2e-15);

    m.spread_factor.initial_factor = 1e300;
    m.spread_factor.link = SpreadFactorLink::ScaledExponential { beta_x: 1e-300 };
    m.spread_factor.mean_reversion = 750.;
    let expected = (1e300 * (-375_f64).exp()) * (-375_f64).exp();
    let terminal = solve_markov_loss_distribution(&m, 1., &cfg).unwrap();
    assert!((terminal.x_grid[0] / expected - 1.).abs() < 5e-15);
    let c = Dual2::<1>::from_value;
    let mut live = MarkovLossSmileModel::homogeneous_binomial(1, c(0.), c(0.4), 1.);
    live.spread_factor.initial_factor = c(1e300);
    live.spread_factor.link = m.spread_factor.link;
    live.spread_factor.mean_reversion = Dual2::variable(750., 0);
    let x = solve_markov_loss_distribution(&live, 1., &cfg)
        .unwrap()
        .x_grid[0];
    assert!((x.d1[0] / expected + 1.).abs() < 5e-15);
    assert!((x.d2[0][0] / expected - 1.).abs() < 5e-15);
    for mode in [
        MarkovMcMode::ExactCtmcGillespie,
        MarkovMcMode::ContinuousJumpDiffusion {
            time_steps_per_year: 1,
        },
    ] {
        let v = simulate_markov_loss_mc(
            &m,
            &MarkovMcConfig {
                solver_cfg: cfg.clone(),
                mode,
                horizon: 1.,
                num_paths: 1,
                ..Default::default()
            },
        )
        .unwrap();
        assert!((v.mean_spread_factor / expected - 1.).abs() < 5e-15);
    }
}

#[test]
fn forward_protection_survives_when_both_cumulative_losses_round_to_the_limit() {
    // One surviving name in (1,1.1] pays 60% of face. The terminal
    // balance is small enough that subtracting cumulative losses loses it.
    let cfg = MarkovLossSolverConfig::pure_birth_1d(512);
    for h in [30., 40.] {
        let n = 1e20;
        let model = MarkovLossSmileModel::homogeneous_binomial(1, h, 0.4, 1.1);
        let disc = MarkovDiscountCurve::Flat { rate: 0. };
        let index = price_markov_index_cds(
            &model,
            &MarkovIndexCdsSpec {
                side: ProtectionSide::Buyer,
                notional: n,
                start_time: 1.,
                payment_times: vec![1.1],
                accrual_fractions: vec![0.1],
                running_spread: 0.,
                settles_accrual: false,
            },
            &disc,
            &cfg,
        )
        .unwrap();
        let protection = n * 0.6 * (-h).exp() * (-(-0.1 * h).exp_m1());
        let premium = n * 0.1 * (-1.1 * h).exp();
        let check = |x: f64, y: f64| assert!((x / y - 1.).abs() < 1e-9, "{x:e} {y:e}");
        check(index.protection_leg_pv, protection);
        check(index.risky_annuity, premium);
        check(index.fair_spread, protection / premium);
        let layer = price_markov_cdo_tranche(
            &model,
            &MarkovCdoTrancheSpec {
                side: ProtectionSide::Buyer,
                notional: n,
                attachment: 0.,
                detachment: 0.6,
                start_time: 1.,
                forward_convention: ForwardTrancheConvention::SpotAttachmentForwardWindow,
                payment_times: vec![1.1],
                accrual_fractions: vec![0.1],
                running_spread: 0.,
                upfront_fraction: 0.,
                settles_accrual: false,
            },
            &disc,
            &cfg,
        )
        .unwrap();
        check(layer.protection_leg_pv, protection);
        check(layer.risky_annuity, 0.6 * premium);
        check(layer.expected_tranche_loss_at_maturity, protection / n);
    }
}

#[test]
fn coarse_loss_steps_retain_nonnegative_probabilities_and_duality() {
    // At 125 names, one year and a 5% hazard the old signed sum had
    // total mass one despite a default-count probability of -1.68%.
    let cfg = MarkovLossSolverConfig::pure_birth_1d(1);
    let pool = 125;
    let rate = 0.05;
    let mut model = MarkovLossSmileModel::homogeneous_binomial(pool, rate, 0.4, 1.);
    let exact = exact_binomial_pmf(pool, rate, 1.);
    let snap = solve_markov_loss_distribution(&model, 1., &cfg).unwrap();
    assert!(snap.min_probability >= 0.);
    assert!((snap.total_mass - 1.).abs() < 1e-14);
    for (p, q) in snap.default_count_pmf.iter().zip(exact) {
        assert!((p - q).abs() < 2e-14, "{p:e} vs {q:e}");
    }
    let area = snap.expected_base_tranche_loss(0.03);
    assert!(
        (area + snap.expected_tranche_loss(0.03, 1.) - snap.expected_portfolio_loss).abs() < 1e-15
    );

    // Check an uncapped 2D step with diffusion and nonzero jump splitting.
    model.spread_factor.volatility = 0.2;
    model.spread_factor.default_jump = 0.09;
    model.spread_factor.mean_reversion = 0.5;
    let disc = MarkovDiscountCurve::Flat { rate: 0.03 };
    for integrator in [cfg.integrator, MarkovTimeIntegrator::LawsonSwayneDirk2] {
        let cfg = MarkovLossSolverConfig {
            x_grid_points: 7,
            integrator,
            ..cfg.clone()
        };
        let snap = solve_markov_loss_distribution(&model, 1., &cfg).unwrap();
        assert!(snap.min_probability >= 0.);
        assert!((snap.total_mass - 1.).abs() < 2e-13);
        let payoff: Vec<_> = (0..snap.joint_probabilities.len())
            .map(|i| (i % 31) as f64 / 31.)
            .collect();
        let backward = evaluate_markov_backward_terminal(&model, &disc, 1., &payoff, &cfg).unwrap();
        assert!(backward.tower_law_error < 1e-13);
    }
}

#[test]
fn uniformized_loss_clock_preserves_zero_hazard_risk_and_step_boundaries() {
    let c = Dual2::<1>::from_value;
    let cfg = MarkovLossSolverConfig::pure_birth_1d(1);
    for (t, r) in [
        (1., 0.),
        (1., 0.4),
        (1., 1. - 1e-12),
        (1., 1.),
        (1., 1. + 1e-12),
        (1e-308, 0.1),
    ] {
        let rate = Dual2::<1>::variable(r, 0);
        let model = MarkovLossSmileModel::homogeneous_binomial(16, rate / t, c(0.4), t);
        let snap = solve_markov_loss_distribution(&model, t, &cfg).unwrap();
        let no_default = (-rate * 16.).exp();
        let defaults = (c(1.) - (-rate).exp()) * 16.;
        for (x, y) in [
            (snap.default_count_pmf[0], no_default),
            (snap.expected_default_count, defaults),
            (snap.total_mass, c(1.)),
        ] {
            for (lhs, rhs) in [(x.val, y.val), (x.d1[0], y.d1[0]), (x.d2[0][0], y.d2[0][0])] {
                assert!(
                    (lhs - rhs).abs() < 1e-12 * rhs.abs().max(1.),
                    "{t:e} {r:e} {lhs:e} vs {rhs:e}"
                );
            }
        }
        let mut payoff = vec![c(0.); 17];
        payoff[0] = c(1.);
        let back = evaluate_markov_backward_terminal(
            &model,
            &MarkovDiscountCurve::Flat { rate: c(0.) },
            t,
            &payoff,
            &cfg,
        )
        .unwrap();
        assert!((back.value_at_zero.d2[0][0] - no_default.d2[0][0]).abs() < 1e-12);
    }
}

#[test]
fn excessive_markov_exit_rates_are_typed_and_restore_the_tape() {
    let _guard = TapeScope::guard_with_capacity(2048);
    let rate = TapeScope::with_active(|t| t.input(1e12));
    let model = MarkovLossSmileModel::homogeneous_binomial(4, rate, TapeVar::from_f64(0.4), 1.);
    let before = TapeScope::with_active(|t| t.len());
    let mut cfg = MarkovLossSolverConfig::pure_birth_1d(1);
    for integrator in [cfg.integrator, MarkovTimeIntegrator::LawsonSwayneDirk2] {
        cfg.integrator = integrator;
        assert!(matches!(
            solve_markov_loss_distribution(&model, 1., &cfg),
            Err(MarkovLossSmileError::GridCapExceeded(_))
        ));
        assert_eq!(before, TapeScope::with_active(|t| t.len()));
    }
}

#[test]
fn three_node_diffusion_does_not_depend_on_the_spread_units() {
    // At zero drift and dx = sigma the two outer nodes each carry
    // (1-exp(-1.5 t))/3, regardless of the scale of the spread axis.
    let c = Dual2::<1>::from_value;
    let vol = Dual2::<1>::variable(1., 0);
    let expected = (c(1.) - (-vol * vol * 1.5).exp()) / 3.;
    for dx in [1e-180, 1., 1e180] {
        let mut m = MarkovLossSmileModel::homogeneous_binomial(1, c(0.), c(0.4), 1.);
        m.spread_factor.volatility = vol * dx;
        m.spread_factor.link = SpreadFactorLink::ScaledExponential { beta_x: 1e-180 };
        let cfg = MarkovLossSolverConfig {
            x_grid_points: 3,
            x_bounds: Some((-dx, dx)),
            ..MarkovLossSolverConfig::pure_birth_1d(1)
        };
        let p = solve_markov_loss_distribution(&m, 1., &cfg).unwrap();
        for j in [0, 2] {
            let error = p.joint_probabilities[j] - expected;
            assert!(
                error.val.abs() < 1e-14
                    && error.d1[0].abs() < 1e-14
                    && error.d2[0][0].abs() < 1e-13,
                "{dx:e} {error:?}"
            );
        }
    }
}

#[test]
fn stiff_default_steps_keep_subnormal_probabilities_nonnegative() {
    // At 500 per year the DIRK stage enters the subnormal range.
    // The true survival is still representable by the exponential solver.
    let model = MarkovLossSmileModel::homogeneous_binomial(1, 500., 0.4, 1.);
    let mut cfg = MarkovLossSolverConfig::pure_birth_1d(1);
    let exact = (-500_f64).exp();
    let result = solve_markov_loss_distribution(&model, 1., &cfg).unwrap();
    assert!((result.default_count_pmf[0] / exact - 1.).abs() < 1e-12);
    cfg.integrator = MarkovTimeIntegrator::LawsonSwayneDirk2;
    let coarse = solve_markov_loss_distribution(&model, 1., &cfg).unwrap();
    assert!(coarse.min_probability >= 0. && (coarse.total_mass - 1.).abs() < 1e-13);
    let v = evaluate_markov_backward_terminal(
        &model,
        &MarkovDiscountCurve::Flat { rate: 0. },
        1.,
        &[1., 0.],
        &cfg,
    )
    .unwrap();
    assert!(v.value_at_zero >= 0. && v.tower_law_error < 1e-13);
}
