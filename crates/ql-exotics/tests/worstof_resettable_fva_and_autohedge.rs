#[macro_use]
mod common;

use common::assert_close;
use ql_ad::{ArenaTape, Dual, Dual2, Real, TapeScope, TapeVar};
use ql_exotics::{
    AnalyticAutoDeltaHedgedOptionEngine, AutoDeltaHedgePosition, DatedForwardVolatilityAgreement,
    DatedStrikeResettableOption, DatedWorstOfBasketSwap, FvaMarket, FvaPayoffStyle, FvaPosition,
    FvaStrikeBasis, FvaVolInput, StrikeResetDirection, StrikeResetGridConfig,
    WorstOfResettableFvaError, WorstOfSwapKnockInStyle, WorstOfSwapMarket, WorstOfSwapMcConfig,
    WorstOfSwapObsDate,
};
use ql_instruments::{DatedEquityMarket, EquityDiscountCurve, EquityVarianceCurve, OptionType};
use ql_math::norm_cdf;
use ql_mc::SobolGenerator;
use ql_time::{Date, DayCounter};
use ql_vol::black76_price;

fn d(y: i32, m: u8, day: u8) -> Date {
    Date::from_ymd(y, m, day).expect("valid date")
}

fn flat_equity_market<T: Real>(
    as_of: Date,
    horizon: Date,
    rate: T,
    div_yield: T,
    vol: T,
) -> DatedEquityMarket<T> {
    let dc = DayCounter::Act365Fixed;
    let t = dc.year_fraction(as_of, horizon, None, None);
    let rf = EquityDiscountCurve::from_log_discounts(as_of, dc.clone(), vec![(horizon, -rate * t)])
        .unwrap();
    let carry =
        EquityDiscountCurve::from_log_discounts(as_of, dc.clone(), vec![(horizon, -div_yield * t)])
            .unwrap();
    let var = EquityVarianceCurve::new(as_of, dc, vec![(horizon, vol * vol * t)]).unwrap();
    DatedEquityMarket {
        risk_free: rf,
        carry,
        variance: var,
    }
}

fn equicorr<T: Real>(dim: usize, rho: T) -> Vec<Vec<T>> {
    (0..dim)
        .map(|i| {
            (0..dim)
                .map(|j| if i == j { T::one() } else { rho })
                .collect()
        })
        .collect()
}

fn assert_dual_grad_vs_fd<F, G>(
    x0: &[f64],
    steps: &[f64],
    eval_f64: F,
    eval_dual: G,
    rel_tol: f64,
    label: &str,
) where
    F: Fn(&[f64]) -> f64,
    G: Fn(&[Dual<1>]) -> Dual<1>,
{
    for i in 0..x0.len() {
        let dual_in: Vec<Dual<1>> = x0
            .iter()
            .enumerate()
            .map(|(j, &v)| {
                if j == i {
                    Dual::variable(v, 0)
                } else {
                    Dual::from_value(v)
                }
            })
            .collect();
        let out = eval_dual(&dual_in);
        let mut xp = x0.to_vec();
        let mut xm = x0.to_vec();
        xp[i] += steps[i];
        xm[i] -= steps[i];
        let fd = (eval_f64(&xp) - eval_f64(&xm)) / (2.0 * steps[i]);
        assert_close(
            out.d[0],
            fd,
            rel_tol * fd.abs().max(1.0),
            &format!("{label} Dual grad[{i}] vs central FD"),
        );
    }
}

// =============================================================================
// 1. DatedWorstOfBasketSwap: Monotonicity, rho -> 1, Telescopic Funding, KI, AD
// =============================================================================

#[test]
fn worstof_swap_coupons_calls_and_knock_ins_share_an_observation() {
    let start = d(2025, 1, 2);
    let first = start.add_days(180);
    let end = start.add_days(365);
    let c = Dual::<1>::from_value;
    let mut market = WorstOfSwapMarket::from_flat(
        start,
        end,
        DayCounter::Act365Fixed,
        c(0.),
        &[Dual::variable(1., 0)],
        &[c(0.)],
        &[c(0.2)],
        equicorr(1, c(0.)),
    )
    .unwrap();
    market.assets[0].variance_curve =
        EquityVarianceCurve::new(start, DayCounter::Act365Fixed, vec![(end, c(0.))]).unwrap();
    let mut swap = DatedWorstOfBasketSwap::new(
        c(1.),
        vec![c(1.)],
        vec![
            WorstOfSwapObsDate::new(first, first, 1., c(1.), c(0.04), Some(c(1.)), c(0.)),
            WorstOfSwapObsDate::new(end, end, 1., c(0.), c(0.02), None, c(0.)),
        ],
        true,
        WorstOfSwapKnockInStyle::None,
        c(1.),
        c(1.5),
    )
    .unwrap();
    let cfg = |eps| WorstOfSwapMcConfig {
        num_paths: 5,
        indicator_eps: eps,
        ..Default::default()
    };
    let r = swap.price_qmc(&market, &cfg(0.01)).unwrap();
    // At the first date, either collect 4% or roll all of it into 6%.
    assert_close(r.structured_leg_npv.val, 0.05, 1e-14, "shared coupon");
    assert_close(
        r.structured_leg_npv.d[0],
        -0.5,
        1e-13,
        "shared coupon delta",
    );
    assert_close(
        swap.price_qmc(&market, &cfg(0.))
            .unwrap()
            .structured_leg_npv
            .val,
        0.04,
        1e-14,
        "call tie",
    );
    swap.schedule.pop();
    for (style, hard) in [
        (WorstOfSwapKnockInStyle::European, 0.5),
        (WorstOfSwapKnockInStyle::Bermudan, 0.),
    ] {
        swap.knock_in_style = style;
        swap.schedule[0].autocall_barrier = None;
        assert_close(
            swap.price_qmc(&market, &cfg(0.))
                .unwrap()
                .downside_put_npv
                .val,
            hard,
            1e-14,
            "KI tie",
        );
        swap.schedule[0].autocall_barrier = Some(c(1.));
        let r = swap.price_qmc(&market, &cfg(0.01)).unwrap();
        assert_close(
            r.downside_put_npv.val,
            0.25,
            1e-14,
            "shared survival and KI",
        );
        assert_close(r.downside_put_npv.d[0], -13., 1e-12, "joint put delta");
    }
}

#[test]
fn worstof_swap_preserves_small_funding_and_large_finite_redemptions() {
    let start = d(2025, 1, 2);
    let end = start.add_days(365);
    let market = WorstOfSwapMarket::from_flat(
        start,
        end,
        DayCounter::Act365Fixed,
        1e-20,
        &[1.],
        &[0.],
        &[0.2],
        equicorr(1, 0.),
    )
    .unwrap();
    let mut swap = DatedWorstOfBasketSwap::new(
        1.,
        vec![1.],
        vec![WorstOfSwapObsDate::new(end, end, 1., 0., 1., None, 0.)],
        false,
        WorstOfSwapKnockInStyle::None,
        0.,
        0.,
    )
    .unwrap();
    for amount in [1., 1e308] {
        swap.notional = amount;
        let out = swap
            .price_qmc(
                &market,
                &WorstOfSwapMcConfig {
                    num_paths: 5,
                    ..Default::default()
                },
            )
            .unwrap();
        assert_close(
            out.structured_leg_npv / amount,
            1.,
            1e-14,
            "unit redemption",
        );
        assert_close(out.funding_leg_npv / amount, 1e-20, 1e-34, "funding carry");
    }
}

#[test]
fn worstof_swap_uses_the_requested_sobol_path_prefix() {
    let start = d(2025, 1, 2);
    let end = start.add_days(365);
    let c = Dual::<1>::from_value;
    let obs = WorstOfSwapObsDate::new(end, end, 1.0, c(1.0), c(0.08), Some(c(1.0)), c(0.02));
    let swap = DatedWorstOfBasketSwap::new(
        c(100.0),
        vec![c(100.0)],
        vec![obs],
        false,
        WorstOfSwapKnockInStyle::European,
        c(1.0),
        c(1.0),
    )
    .unwrap();
    let market = WorstOfSwapMarket::from_flat(
        start,
        end,
        DayCounter::Act365Fixed,
        c(0.0),
        &[Dual::variable(100.0, 0)],
        &[c(0.0)],
        &[c(0.2)],
        equicorr(1, c(0.0)),
    )
    .unwrap();
    for num_paths in 1..=5 {
        let cfg = WorstOfSwapMcConfig {
            num_paths,
            ..Default::default()
        };
        let out = swap.price_qmc(&market, &cfg).unwrap();
        let mut sobol = SobolGenerator::try_new(1).unwrap();
        let mut stats = ql_math::sample_moments::AntitheticStats::new(true);
        let mut z = [0.0];
        let (mut calls, mut put, mut delta) = (0.0, 0.0, 0.0);
        for i in 0..num_paths {
            if i % 2 == 0 {
                sobol.try_next_normal_point(&mut z).unwrap();
            } else {
                z[0] = -z[0];
            }
            let perf = (-0.02 + 0.2 * z[0]).exp();
            let coupon = if perf >= 1.0 {
                calls += 1.0;
                8.0
            } else {
                delta += perf;
                0.0
            };
            let loss = 100.0 * (1.0 - perf).max(0.0);
            put += loss;
            stats.push(coupon - loss - 2.0).unwrap();
        }
        let (price, se) = stats.finish().unwrap();
        let n = num_paths as f64;
        assert_eq!(out.num_paths, num_paths);
        assert_close(out.swap_npv.val, price, 1e-12, "swap");
        assert_close(out.swap_npv.d[0], delta / n, 1e-14, "delta");
        assert_close(out.structured_leg_npv.val, 8.0 * calls / n, 1e-12, "coupon");
        assert_close(out.funding_leg_npv.val, 2.0, 1e-12, "funding");
        assert_close(out.downside_put_npv.val, put / n, 1e-12, "put");
        assert_close(
            out.autocall_probabilities[0].val,
            calls / n,
            1e-14,
            "autocall",
        );
        assert_close(out.std_error, se, 1e-12, "dispersion");
    }
}

#[test]
fn worstof_swap_d1_vs_d3_monotonicity_and_rho_to_1_convergence() {
    let as_of = d(2025, 1, 2);
    let dc = DayCounter::Act365Fixed;
    let horizon = as_of.add_days(760);

    // Quarterly schedule over 1 year (4 observations), no autocall for strict pathwise monotonicity.
    let mut sched_no_ac = Vec::new();
    let mut prev = as_of;
    for k in 1..=4 {
        let obs = as_of.add_days(90 * k);
        let tau = dc.year_fraction(prev, obs, None, None);
        sched_no_ac.push(WorstOfSwapObsDate::new(
            obs, obs, tau, 0.85, 0.025, None, 0.005,
        ));
        prev = obs;
    }

    let cfg = WorstOfSwapMcConfig {
        num_paths: 4_096,
        antithetic: true,
        indicator_eps: 0.0,
        smooth_min_temp: 0.0,
        ..Default::default()
    };

    let swap_d1 = DatedWorstOfBasketSwap::new(
        1_000_000.0,
        vec![100.0],
        sched_no_ac.clone(),
        false,
        WorstOfSwapKnockInStyle::European,
        0.75,
        1.0,
    )
    .unwrap();
    let mkt_d1 = WorstOfSwapMarket::from_flat(
        as_of,
        horizon,
        dc.clone(),
        0.04,
        &[100.0],
        &[0.015],
        &[0.24],
        equicorr(1, 0.0),
    )
    .unwrap();
    let val_d1 = swap_d1.price_qmc(&mkt_d1, &cfg).unwrap();

    let swap_d3 = DatedWorstOfBasketSwap::new(
        1_000_000.0,
        vec![100.0; 3],
        sched_no_ac,
        false,
        WorstOfSwapKnockInStyle::European,
        0.75,
        1.0,
    )
    .unwrap();

    let mut prev_struct = -f64::INFINITY;
    let mut prev_put = f64::INFINITY;
    for &rho in &[0.0, 0.4, 0.8, 0.99, 0.9999, 1.0] {
        let mkt_d3 = WorstOfSwapMarket::from_flat(
            as_of,
            horizon,
            dc.clone(),
            0.04,
            &[100.0; 3],
            &[0.015; 3],
            &[0.24; 3],
            equicorr(3, rho),
        )
        .unwrap();
        let val_d3 = swap_d3.price_qmc(&mkt_d3, &cfg).unwrap();

        // WorstOf(d=3) <= SingleAsset(d=1) for structured coupon value, >= for downside put.
        assert!(
            val_d3.structured_leg_npv <= val_d1.structured_leg_npv + 1e-9,
            "rho={rho}: d=3 structured {} > d=1 {}",
            val_d3.structured_leg_npv,
            val_d1.structured_leg_npv
        );
        assert!(
            val_d3.downside_put_npv >= val_d1.downside_put_npv - 1e-9,
            "rho={rho}: d=3 put {} < d=1 {}",
            val_d3.downside_put_npv,
            val_d1.downside_put_npv
        );
        assert!(
            val_d3.swap_npv <= val_d1.swap_npv + 1e-9,
            "rho={rho}: d=3 swap {} > d=1 {}",
            val_d3.swap_npv,
            val_d1.swap_npv
        );
        assert!(
            val_d3.structured_leg_npv >= prev_struct - 1e-6,
            "structured leg should be non-decreasing in rho"
        );
        assert!(
            val_d3.downside_put_npv <= prev_put + 1e-6,
            "downside put should be non-increasing in rho"
        );
        prev_struct = val_d3.structured_leg_npv;
        prev_put = val_d3.downside_put_npv;

        if rho == 1.0 {
            // Exact identity at rho = 1.0 (rank-1 PSD Cholesky + asset-major Sobol CRN).
            assert_close(val_d3.swap_npv, val_d1.swap_npv, 1e-9, "rho=1 swap vs d=1");
            assert_close(
                val_d3.structured_leg_npv,
                val_d1.structured_leg_npv,
                1e-9,
                "rho=1 structured vs d=1",
            );
            assert_close(
                val_d3.downside_put_npv,
                val_d1.downside_put_npv,
                1e-9,
                "rho=1 put vs d=1",
            );
            assert_close(
                val_d3.funding_leg_npv,
                val_d1.funding_leg_npv,
                1e-9,
                "rho=1 funding vs d=1",
            );
        }
    }

    // Also verify rho = 1.0 exact identity WITH autocall and memory coupons active.
    let mut sched_ac = Vec::new();
    let mut prev = as_of;
    for k in 1..=4 {
        let obs = as_of.add_days(90 * k);
        let tau = dc.year_fraction(prev, obs, None, None);
        sched_ac.push(WorstOfSwapObsDate::new(
            obs,
            obs,
            tau,
            0.85,
            0.025,
            Some(1.05),
            0.005,
        ));
        prev = obs;
    }
    let ac_d1 = DatedWorstOfBasketSwap::new(
        1_000_000.0,
        vec![100.0],
        sched_ac.clone(),
        true,
        WorstOfSwapKnockInStyle::Bermudan,
        0.75,
        1.0,
    )
    .unwrap()
    .price_qmc(&mkt_d1, &cfg)
    .unwrap();
    let mkt_d3_rho1 = WorstOfSwapMarket::from_flat(
        as_of,
        horizon,
        dc,
        0.04,
        &[100.0; 3],
        &[0.015; 3],
        &[0.24; 3],
        equicorr(3, 1.0),
    )
    .unwrap();
    let ac_d3 = DatedWorstOfBasketSwap::new(
        1_000_000.0,
        vec![100.0; 3],
        sched_ac,
        true,
        WorstOfSwapKnockInStyle::Bermudan,
        0.75,
        1.0,
    )
    .unwrap()
    .price_qmc(&mkt_d3_rho1, &cfg)
    .unwrap();
    assert_close(ac_d3.swap_npv, ac_d1.swap_npv, 1e-9, "autocall rho=1 swap");
    for (p3, p1) in ac_d3
        .autocall_probabilities
        .iter()
        .zip(&ac_d1.autocall_probabilities)
    {
        assert_close(*p3, *p1, 1e-12, "autocall rho=1 probabilities");
    }
}

#[test]
fn worstof_swap_telescopic_funding_analytic_single_period_and_memory_ki_orderings() {
    let as_of = d(2025, 3, 1);
    let dc = DayCounter::Act365Fixed;
    let horizon = as_of.add_days(500);
    let r = 0.045;
    let q = 0.015;
    let vol = 0.25;
    let notional = 1_000_000.0;

    // A. Single-asset, single-period analytic parity: digital call coupon + vanilla put + funding.
    let mat = as_of.add_days(365);
    let t = dc.year_fraction(as_of, mat, None, None);
    let df = (-r * t).exp();
    let b_cpn = 0.90;
    let cpn = 0.08;
    let k_put = 0.95;

    let swap_1p = DatedWorstOfBasketSwap::new(
        notional,
        vec![100.0],
        vec![WorstOfSwapObsDate::new(mat, mat, t, b_cpn, cpn, None, 0.0)],
        false,
        WorstOfSwapKnockInStyle::European,
        k_put,
        k_put,
    )
    .unwrap();
    let mkt_1 = WorstOfSwapMarket::from_flat(
        as_of,
        horizon,
        dc.clone(),
        r,
        &[100.0],
        &[q],
        &[vol],
        equicorr(1, 0.0),
    )
    .unwrap();
    let cfg = WorstOfSwapMcConfig {
        num_paths: 16_384,
        antithetic: true,
        ..Default::default()
    };
    let val_1p = swap_1p.price_qmc(&mkt_1, &cfg).unwrap();

    // Telescopic funding identity: zero spread, no autocall => PV = N * (1 - P(0, T)).
    assert_close(
        val_1p.funding_leg_npv,
        notional * (1.0 - df),
        1e-8,
        "telescopic funding leg PV",
    );

    // Analytic Black-76 digital call for structured coupon and vanilla put for downside.
    let fwd_ratio = ((r - q) * t).exp();
    let s = vol * t.sqrt();
    let d2_cpn = ((fwd_ratio / b_cpn).ln() - 0.5 * s * s) / s;
    let analytic_cpn = notional * cpn * df * norm_cdf(d2_cpn);
    let analytic_put = notional * black76_price(fwd_ratio, k_put, vol, t, df, false);

    assert_close(
        val_1p.structured_leg_npv,
        analytic_cpn,
        60.0,
        "single-period digital coupon QMC vs analytic",
    );
    assert_close(
        val_1p.downside_put_npv,
        analytic_put,
        40.0,
        "single-period European KI put QMC vs analytic",
    );
    assert_close(
        val_1p.swap_npv,
        val_1p.structured_leg_npv - val_1p.downside_put_npv - val_1p.funding_leg_npv,
        1e-9,
        "swap decomposition identity",
    );

    // B. Multi-period memory >= non-memory, Bermudan KI >= European KI >= None, autocall prob bounds.
    let mut sched = Vec::new();
    let mut prev = as_of;
    for k in 1..=4 {
        let obs = as_of.add_days(90 * k);
        let tau = dc.year_fraction(prev, obs, None, None);
        sched.push(WorstOfSwapObsDate::new(
            obs,
            obs,
            tau,
            0.90,
            0.03,
            Some(1.08),
            0.004,
        ));
        prev = obs;
    }
    let mkt_3 = WorstOfSwapMarket::from_flat(
        as_of,
        horizon,
        dc,
        r,
        &[100.0, 50.0, 200.0],
        &[0.01, 0.02, 0.015],
        &[0.22, 0.28, 0.25],
        vec![
            vec![1.0, 0.5, 0.3],
            vec![0.5, 1.0, 0.4],
            vec![0.3, 0.4, 1.0],
        ],
    )
    .unwrap();
    let cfg_mid = WorstOfSwapMcConfig {
        num_paths: 4_096,
        antithetic: true,
        ..Default::default()
    };

    let non_mem = DatedWorstOfBasketSwap::new(
        notional,
        vec![100.0, 50.0, 200.0],
        sched.clone(),
        false,
        WorstOfSwapKnockInStyle::European,
        0.75,
        1.0,
    )
    .unwrap()
    .price_qmc(&mkt_3, &cfg_mid)
    .unwrap();
    let mem = DatedWorstOfBasketSwap::new(
        notional,
        vec![100.0, 50.0, 200.0],
        sched.clone(),
        true,
        WorstOfSwapKnockInStyle::European,
        0.75,
        1.0,
    )
    .unwrap()
    .price_qmc(&mkt_3, &cfg_mid)
    .unwrap();
    let berm = DatedWorstOfBasketSwap::new(
        notional,
        vec![100.0, 50.0, 200.0],
        sched.clone(),
        true,
        WorstOfSwapKnockInStyle::Bermudan,
        0.75,
        1.0,
    )
    .unwrap()
    .price_qmc(&mkt_3, &cfg_mid)
    .unwrap();
    let no_ki = DatedWorstOfBasketSwap::new(
        notional,
        vec![100.0, 50.0, 200.0],
        sched,
        true,
        WorstOfSwapKnockInStyle::None,
        0.0,
        0.0,
    )
    .unwrap()
    .price_qmc(&mkt_3, &cfg_mid)
    .unwrap();

    assert!(mem.structured_leg_npv > non_mem.structured_leg_npv);
    assert!(berm.downside_put_npv > mem.downside_put_npv);
    assert!(mem.downside_put_npv > 0.0);
    assert_eq!(no_ki.downside_put_npv, 0.0);
    let total_ac: f64 = berm.autocall_probabilities.iter().sum();
    assert!(total_ac > 0.0 && total_ac <= 1.0 + 1e-12);
    assert!(
        berm.autocall_probabilities
            .iter()
            .all(|&p| (0.0..=1.0).contains(&p))
    );

    // C. Reject non-PSD, asymmetric, and non-unit-diagonal correlation matrices.
    let bad_non_psd = vec![
        vec![1.0, 0.9, 0.9],
        vec![0.9, 1.0, -0.9],
        vec![0.9, -0.9, 1.0],
    ];
    assert!(matches!(
        WorstOfSwapMarket::from_flat(
            as_of,
            horizon,
            DayCounter::Act365Fixed,
            r,
            &[100.0; 3],
            &[0.01; 3],
            &[0.2; 3],
            bad_non_psd,
        ),
        Err(WorstOfResettableFvaError::InvalidCorrelation(_))
    ));
    let bad_diag = vec![vec![0.99, 0.2], vec![0.2, 1.0]];
    assert!(matches!(
        WorstOfSwapMarket::from_flat(
            as_of,
            horizon,
            DayCounter::Act365Fixed,
            r,
            &[100.0; 2],
            &[0.01; 2],
            &[0.2; 2],
            bad_diag,
        ),
        Err(WorstOfResettableFvaError::InvalidCorrelation(_))
    ));
}

#[test]
fn worstof_swap_smooth_ad_dual_and_arena_vs_fd() {
    fn price<T: Real>(x: &[T], cfg: &WorstOfSwapMcConfig) -> T {
        let as_of = d(2025, 1, 2);
        let dc = DayCounter::Act365Fixed;
        let mut sched = Vec::new();
        let mut prev = as_of;
        for days in [120, 240, 360] {
            let obs = as_of.add_days(days);
            let tau = dc.year_fraction(prev, obs, None, None);
            sched.push(WorstOfSwapObsDate::new(
                obs,
                obs,
                tau,
                T::from_f64(0.88),
                x[5],
                Some(T::from_f64(1.06)),
                T::from_f64(0.005),
            ));
            prev = obs;
        }
        let swap = DatedWorstOfBasketSwap::new(
            T::from_f64(100_000.0),
            vec![T::from_f64(100.0); 2],
            sched,
            true,
            WorstOfSwapKnockInStyle::Bermudan,
            T::from_f64(0.78),
            T::one(),
        )
        .unwrap();
        let market = WorstOfSwapMarket::from_flat(
            as_of,
            as_of.add_days(400),
            dc,
            T::from_f64(0.04),
            &x[..2],
            &[T::from_f64(0.01), T::from_f64(0.02)],
            &x[2..4],
            equicorr(2, x[4]),
        )
        .unwrap();
        swap.price_qmc(&market, cfg).unwrap().swap_npv
    }

    let x0 = [100.0, 98.0, 0.22, 0.27, 0.45, 0.03];
    let steps = [1e-4, 1e-4, 1e-5, 1e-5, 1e-5, 1e-6];
    for num_paths in [3, 512] {
        let cfg = WorstOfSwapMcConfig {
            num_paths,
            antithetic: true,
            indicator_eps: 0.025,
            smooth_min_temp: 0.015,
            ..Default::default()
        };
        assert_dual_grad_vs_fd(
            &x0,
            &steps,
            |x| price(x, &cfg),
            |x| price(x, &cfg),
            1e-5,
            "WorstOfSwap smoothed QMC",
        );
        let guard = TapeScope::guard_with_capacity(65_536);
        let tv: [TapeVar; 6] =
            core::array::from_fn(|i| TapeScope::with_active(|t| t.variable(x0[i])));
        let out_tv = price(&tv, &cfg);
        let mut tape: ArenaTape = guard.stop().unwrap();
        let adj = tape.gradient_from(out_tv);
        for i in 0..6 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += steps[i];
            xm[i] -= steps[i];
            let fd = (price(&xp, &cfg) - price(&xm, &cfg)) / (2.0 * steps[i]);
            assert_close(
                adj.gradient(tv[i]),
                fd,
                1e-5 * fd.abs().max(1.0),
                &format!("WorstOfSwap ArenaTape grad[{i}] vs FD"),
            );
        }
        tape.clear();
    }

    let price_with = |indicator_eps, smooth_min_temp| {
        price(
            &x0,
            &WorstOfSwapMcConfig {
                num_paths: 1_024,
                antithetic: true,
                indicator_eps,
                smooth_min_temp,
                ..Default::default()
            },
        )
    };
    let crisp_val = price_with(0.0, 0.0);
    let err_coarse = (price_with(0.04, 0.02) - crisp_val).abs();
    let err_tight = (price_with(0.002, 0.001) - crisp_val).abs();
    let err_ultra = (price_with(1e-7, 1e-7) - crisp_val).abs();
    assert!(
        err_tight < err_coarse && err_ultra < 1e-2,
        "smooth QMC should converge to crisp mode: coarse={err_coarse}, tight={err_tight}, ultra={err_ultra}"
    );
}

// =============================================================================
// 2. DatedStrikeResettableOption: Single-Reset Closed-Form vs Quadrature, Multi-Date, AD
// =============================================================================

fn mc_strike_reset_price(
    opt: &DatedStrikeResettableOption<f64>,
    as_of: Date,
    spot: f64,
    market: &DatedEquityMarket<f64>,
    n_pairs: usize,
) -> (f64, f64) {
    let m = opt.reset_dates.len();
    let mut dates = vec![as_of];
    dates.extend_from_slice(&opt.reset_dates);
    dates.push(opt.expiry_date);
    let steps = dates.len() - 1;
    let mut drift = Vec::with_capacity(steps);
    let mut sig = Vec::with_capacity(steps);
    for r in 0..steps {
        let lr = market
            .risk_free
            .log_discount_change(dates[r], dates[r + 1])
            .unwrap();
        let lq = market
            .carry
            .log_discount_change(dates[r], dates[r + 1])
            .unwrap();
        let v = market
            .variance
            .variance_increment(dates[r], dates[r + 1])
            .unwrap();
        drift.push(lq - lr - 0.5 * v);
        sig.push(v.sqrt());
    }
    let df = market
        .risk_free
        .relative_discount(as_of, opt.settlement_date)
        .unwrap();
    let mut sobol = SobolGenerator::try_new(steps).unwrap();
    let mut z = vec![0.0; steps];
    let mut mean = 0.0;
    let mut m2 = 0.0;

    let eval_one = |z_arr: &[f64], sgn: f64| -> f64 {
        let mut s = spot;
        let mut k_eff = opt.initial_strike;
        for r in 0..steps {
            s *= (drift[r] + sig[r] * sgn * z_arr[r]).exp();
            if r < m {
                k_eff = match opt.reset_direction {
                    StrikeResetDirection::MinimumStrike => k_eff.min(opt.reset_proportion * s),
                    StrikeResetDirection::MaximumStrike => k_eff.max(opt.reset_proportion * s),
                };
            }
        }
        let pay = match opt.option_type {
            OptionType::Call => (s - k_eff).max(0.0),
            OptionType::Put => (k_eff - s).max(0.0),
        };
        df * pay
    };

    for p in 0..n_pairs {
        sobol.try_next_normal_point(&mut z).unwrap();
        let sample = 0.5 * (eval_one(&z, 1.0) + eval_one(&z, -1.0));
        let delta = sample - mean;
        mean += delta / (p + 1) as f64;
        m2 += delta * (sample - mean);
    }
    let stderr = (m2 / ((n_pairs - 1) as f64 * n_pairs as f64)).sqrt();
    (mean, stderr)
}

#[test]
fn a_single_favorable_reset_cannot_lower_the_low_volatility_vanilla_price() {
    let start = d(2025, 1, 2);
    let reset = start.add_days(180);
    let end = start.add_days(365);
    let t = 180. / 365_f64;
    // Small-volatility limit of max(0, B_1, B_1 - B_t) and its put reflection.
    let coefficient = (1. + t.sqrt() + (1. - t).sqrt()) / (2. * (2. * std::f64::consts::PI).sqrt());
    for option in [
        DatedStrikeResettableOption::new_call(1., vec![reset], end, end).unwrap(),
        DatedStrikeResettableOption::new_put(1., vec![reset], end, end).unwrap(),
    ] {
        for sigma in [1e-12, 1e-20] {
            let market = flat_equity_market(start, end, 0., 0., sigma);
            for v in [
                option
                    .price_analytic_single_reset(start, 1., &[], &market)
                    .unwrap(),
                option
                    .price_markov_quadrature(start, 1., &[], &market, &Default::default())
                    .unwrap(),
            ] {
                assert!(v.reset_premium > 0.);
                assert_close(v.price / sigma, coefficient, 2e-12, "low-volatility reset");
            }
        }
    }
}

#[test]
fn strike_reset_single_date_analytic_vs_quadrature_parity_and_mc() {
    let as_of = d(2025, 1, 2);
    let reset = as_of.add_days(150);
    let expiry = as_of.add_days(365);
    let horizon = as_of.add_days(400);
    let mkt = flat_equity_market(as_of, horizon, 0.045, 0.018, 0.26);
    let grid = StrikeResetGridConfig::default();
    let spot = 100.0;

    for &kind in &[OptionType::Call, OptionType::Put] {
        for &dir in &[
            StrikeResetDirection::MinimumStrike,
            StrikeResetDirection::MaximumStrike,
        ] {
            for &alpha in &[0.92, 1.0, 1.08] {
                for &k0 in &[88.0, 100.0, 114.0] {
                    let opt = DatedStrikeResettableOption::new(
                        kind,
                        dir,
                        k0,
                        alpha,
                        vec![reset],
                        expiry,
                        expiry,
                    )
                    .unwrap();
                    let ana = opt
                        .price_analytic_single_reset(as_of, spot, &[], &mkt)
                        .unwrap();
                    let quad = opt
                        .price_markov_quadrature(as_of, spot, &[], &mkt, &grid)
                        .unwrap();
                    assert_close(
                        ana.price,
                        quad.price,
                        1e-10,
                        &format!("m=1 analytic vs quad ({kind:?},{dir:?},a={alpha},K0={k0})"),
                    );
                    assert_close(
                        ana.vanilla_price,
                        quad.vanilla_price,
                        1e-13,
                        "vanilla baseline parity",
                    );
                    // Dominance checks: MinimumStrike Call >= Vanilla, MaximumStrike Put >= Vanilla.
                    match (kind, dir) {
                        (OptionType::Call, StrikeResetDirection::MinimumStrike)
                        | (OptionType::Put, StrikeResetDirection::MaximumStrike) => {
                            assert!(ana.price >= ana.vanilla_price - 1e-12);
                            assert!(ana.reset_premium >= -1e-12);
                        }
                        _ => {
                            assert!(ana.price <= ana.vanilla_price + 1e-12);
                        }
                    }
                }
            }
        }
    }

    // Independent Sobol MC verification for standard Call (MinimumStrike) and Put (MaximumStrike).
    for &(kind, dir, alpha, k0) in &[
        (
            OptionType::Call,
            StrikeResetDirection::MinimumStrike,
            1.0,
            102.0,
        ),
        (
            OptionType::Put,
            StrikeResetDirection::MaximumStrike,
            1.0,
            98.0,
        ),
        (
            OptionType::Call,
            StrikeResetDirection::MinimumStrike,
            0.95,
            105.0,
        ),
        (
            OptionType::Put,
            StrikeResetDirection::MaximumStrike,
            1.05,
            95.0,
        ),
    ] {
        let opt =
            DatedStrikeResettableOption::new(kind, dir, k0, alpha, vec![reset], expiry, expiry)
                .unwrap();
        let ana = opt
            .price_analytic_single_reset(as_of, spot, &[], &mkt)
            .unwrap();
        let (mc_val, mc_se) = mc_strike_reset_price(&opt, as_of, spot, &mkt, 16_384);
        assert_close(
            ana.price,
            mc_val,
            4.0 * mc_se.max(5e-3),
            &format!("m=1 analytic vs MC ({kind:?},a={alpha},K0={k0})"),
        );
    }

    // Zero-variance leg checks (v1 = 0 and v12 = 0): analytic matches Markov quadrature.
    let dc = DayCounter::Act365Fixed;
    let t1 = dc.year_fraction(as_of, reset, None, None);
    let t2 = dc.year_fraction(as_of, expiry, None, None);
    let rf_c =
        EquityDiscountCurve::from_log_discounts(as_of, dc.clone(), vec![(expiry, -0.04 * t2)])
            .unwrap();
    let q_c =
        EquityDiscountCurve::from_log_discounts(as_of, dc.clone(), vec![(expiry, -0.01 * t2)])
            .unwrap();
    let mkt_v1_zero = DatedEquityMarket {
        risk_free: rf_c.clone(),
        carry: q_c.clone(),
        variance: EquityVarianceCurve::new(as_of, dc.clone(), vec![(reset, 0.0), (expiry, 0.04)])
            .unwrap(),
    };
    let mkt_v12_zero = DatedEquityMarket {
        risk_free: rf_c,
        carry: q_c,
        variance: EquityVarianceCurve::new(
            as_of,
            dc,
            vec![(reset, 0.04 * t1), (expiry, 0.04 * t1)],
        )
        .unwrap(),
    };
    for mkt_deg in [&mkt_v1_zero, &mkt_v12_zero] {
        for &(kind, dir) in &[
            (OptionType::Call, StrikeResetDirection::MinimumStrike),
            (OptionType::Put, StrikeResetDirection::MaximumStrike),
        ] {
            let opt = DatedStrikeResettableOption::new(
                kind,
                dir,
                102.0,
                0.98,
                vec![reset],
                expiry,
                expiry,
            )
            .unwrap();
            let a = opt
                .price_analytic_single_reset(as_of, spot, &[], mkt_deg)
                .unwrap()
                .price;
            let q = opt
                .price_markov_quadrature(as_of, spot, &[], mkt_deg, &grid)
                .unwrap()
                .price;
            assert_close(a, q, 1e-10, "degenerate zero-variance leg analytic vs quad");
        }
    }

    // Exact put-call parity for MinimumStrike: C_min - P_min = D * E[S_T - min(K0, alpha * S_{t1})].
    let c_min = DatedStrikeResettableOption::new(
        OptionType::Call,
        StrikeResetDirection::MinimumStrike,
        104.0,
        0.98,
        vec![reset],
        expiry,
        expiry,
    )
    .unwrap()
    .price_analytic_single_reset(as_of, spot, &[], &mkt)
    .unwrap()
    .price;
    let p_min = DatedStrikeResettableOption::new(
        OptionType::Put,
        StrikeResetDirection::MinimumStrike,
        104.0,
        0.98,
        vec![reset],
        expiry,
        expiry,
    )
    .unwrap()
    .price_analytic_single_reset(as_of, spot, &[], &mkt)
    .unwrap()
    .price;
    // E[min(K0, alpha * S_{t1})] = K0 - E[(K0 - alpha * S_{t1})^+] = K0 - alpha * PutBS(F1, K0/alpha).
    let df_pay = mkt.risk_free.relative_discount(as_of, expiry).unwrap();
    let r1 = (mkt.carry.log_discount_change(as_of, reset).unwrap()
        - mkt.risk_free.log_discount_change(as_of, reset).unwrap())
    .exp();
    let r2 = (mkt.carry.log_discount_change(as_of, expiry).unwrap()
        - mkt.risk_free.log_discount_change(as_of, expiry).unwrap())
    .exp();
    let v1 = mkt.variance.variance_increment(as_of, reset).unwrap();
    let put_on_s1 = black76_price(spot * r1, 104.0 / 0.98, v1.sqrt(), 1.0, 1.0, false);
    let expected_parity = df_pay * (spot * r2 - (104.0 - 0.98 * put_on_s1));
    assert_close(
        c_min - p_min,
        expected_parity,
        1e-11,
        "MinimumStrike put-call parity",
    );
}

#[test]
fn strike_reset_multi_date_dominance_mc_parity_and_seasoning() {
    let as_of = d(2025, 1, 2);
    let expiry = as_of.add_days(365);
    let horizon = as_of.add_days(400);
    let mkt = flat_equity_market(as_of, horizon, 0.04, 0.015, 0.25);
    let grid = StrikeResetGridConfig::default();
    let spot = 100.0;

    // Nested reset schedules: m = 1 subset of m = 2 subset of m = 4 => strict price monotonicity.
    let d_q1 = as_of.add_days(90);
    let d_q2 = as_of.add_days(180);
    let d_q3 = as_of.add_days(270);
    let d_m10 = as_of.add_days(315);

    for &(kind, dir, k0) in &[
        (OptionType::Call, StrikeResetDirection::MinimumStrike, 102.0),
        (OptionType::Put, StrikeResetDirection::MaximumStrike, 98.0),
    ] {
        let p1 = DatedStrikeResettableOption::new(kind, dir, k0, 1.0, vec![d_q2], expiry, expiry)
            .unwrap()
            .price(as_of, spot, &[], &mkt, &grid)
            .unwrap();
        let p2 =
            DatedStrikeResettableOption::new(kind, dir, k0, 1.0, vec![d_q1, d_q2], expiry, expiry)
                .unwrap()
                .price(as_of, spot, &[], &mkt, &grid)
                .unwrap();
        let opt4 = DatedStrikeResettableOption::new(
            kind,
            dir,
            k0,
            1.0,
            vec![d_q1, d_q2, d_q3, d_m10],
            expiry,
            expiry,
        )
        .unwrap();
        let p4 = opt4.price(as_of, spot, &[], &mkt, &grid).unwrap();

        assert!(p1.price > p1.vanilla_price, "{kind:?}: m=1 > vanilla");
        assert!(p2.price > p1.price, "{kind:?}: m=2 > m=1");
        assert!(p4.price > p2.price, "{kind:?}: m=4 > m=2");

        // Compare m = 4 Markov spline against independent Sobol MC.
        let (mc_val, mc_se) = mc_strike_reset_price(&opt4, as_of, spot, &mkt, 16_384);
        assert_close(
            p4.price,
            mc_val,
            4.0 * mc_se.max(1e-2),
            &format!("{kind:?} m=4 Markov quadrature vs MC"),
        );
    }

    // Seasoning test: valuation mid-life after 2 resets have already fixed, leaving 1 future reset.
    let val_date = d_q2.add_days(5);
    let mkt_mid = flat_equity_market(val_date, horizon, 0.04, 0.015, 0.25);
    let opt_3 =
        DatedStrikeResettableOption::new_call(105.0, vec![d_q1, d_q2, d_q3], expiry, expiry)
            .unwrap();
    let fixings = vec![(d_q1, 96.0), (d_q2, 91.5)];
    let res_ana = opt_3
        .price_analytic_single_reset(val_date, 97.0, &fixings, &mkt_mid)
        .unwrap();
    let res_quad = opt_3
        .price_markov_quadrature(val_date, 97.0, &fixings, &mkt_mid, &grid)
        .unwrap();
    assert_close(
        res_ana.effective_initial_strike,
        91.5,
        1e-14,
        "seasoned strike",
    );
    assert_close(res_ana.price, res_quad.price, 1e-10, "seasoned m=1 parity");

    // Missing historical fixing returns MissingFixing.
    assert_eq!(
        opt_3.price_analytic_single_reset(val_date, 97.0, &[(d_q1, 96.0)], &mkt_mid),
        Err(WorstOfResettableFvaError::MissingFixing(d_q2))
    );

    // Fully seasoned (all reset dates passed) => exact vanilla option at effective strike.
    let late_date = d_q3.add_days(10);
    let mkt_late = flat_equity_market(late_date, horizon, 0.04, 0.015, 0.25);
    let res_full = opt_3
        .price(
            late_date,
            99.0,
            &[(d_q1, 96.0), (d_q2, 91.5), (d_q3, 94.0)],
            &mkt_late,
            &grid,
        )
        .unwrap();
    assert_close(
        res_full.effective_initial_strike,
        91.5,
        1e-14,
        "fully seasoned K_eff",
    );
    assert_close(
        res_full.reset_premium,
        0.0,
        1e-14,
        "fully seasoned zero reset premium",
    );
    assert_close(
        res_full.price,
        res_full.vanilla_price,
        1e-14,
        "fully seasoned == vanilla",
    );
}

#[test]
fn strike_reset_dual_and_arena_ad_single_and_multi_date() {
    let as_of = d(2025, 1, 2);
    let r1 = as_of.add_days(90);
    let r2 = as_of.add_days(180);
    let r3 = as_of.add_days(270);
    let expiry = as_of.add_days(365);
    let horizon = as_of.add_days(400);
    let grid = StrikeResetGridConfig {
        grid_points: 120,
        gl_points: 20,
        gh_points: 24,
        n_std: 8.5,
    };

    // [spot, k0, alpha, rate, div_yield, vol]
    let x0 = [100.0, 102.0, 0.98, 0.045, 0.015, 0.24];
    let steps = [1e-4, 1e-4, 1e-5, 1e-6, 1e-6, 1e-5];

    // A. Single-reset closed-form Call & Put Dual AD vs FD.
    for &(kind, dir) in &[
        (OptionType::Call, StrikeResetDirection::MinimumStrike),
        (OptionType::Put, StrikeResetDirection::MaximumStrike),
    ] {
        assert_dual_grad_vs_fd(
            &x0,
            &steps,
            |p| {
                let m = flat_equity_market(as_of, horizon, p[3], p[4], p[5]);
                DatedStrikeResettableOption::new(kind, dir, p[1], p[2], vec![r2], expiry, expiry)
                    .unwrap()
                    .price_analytic_single_reset(as_of, p[0], &[], &m)
                    .unwrap()
                    .price
            },
            |p| {
                let m = flat_equity_market(as_of, horizon, p[3], p[4], p[5]);
                DatedStrikeResettableOption::new(kind, dir, p[1], p[2], vec![r2], expiry, expiry)
                    .unwrap()
                    .price_analytic_single_reset(as_of, p[0], &[], &m)
                    .unwrap()
                    .price
            },
            1e-6,
            &format!("Single-reset analytic ({kind:?})"),
        );
        check_ad_vs_fd!(
            [100.0, 102.0, 0.98, 0.24],
            [1e-3, 1e-3, 1e-4, 1e-4],
            |p| {
                let m = flat_equity_market(
                    as_of,
                    horizon,
                    Real::from_f64(0.045),
                    Real::from_f64(0.015),
                    p[3],
                );
                DatedStrikeResettableOption::new(kind, dir, p[1], p[2], vec![r2], expiry, expiry)
                    .unwrap()
                    .price_analytic_single_reset(as_of, p[0], &[], &m)
                    .unwrap()
                    .price
            },
            1e-5,
            5e-3,
            &format!("Single-reset analytic Dual+Dual2 ({kind:?})")
        );
    }

    // B. Multi-date (m = 3) Markov spline Dual AD & ArenaTape AD vs FD for Call and Put.
    for &(kind, dir) in &[
        (OptionType::Call, StrikeResetDirection::MinimumStrike),
        (OptionType::Put, StrikeResetDirection::MaximumStrike),
    ] {
        let eval_multi = |p: &[f64]| {
            let m = flat_equity_market(as_of, horizon, p[3], p[4], p[5]);
            DatedStrikeResettableOption::new(
                kind,
                dir,
                p[1],
                p[2],
                vec![r1, r2, r3],
                expiry,
                expiry,
            )
            .unwrap()
            .price_markov_quadrature(as_of, p[0], &[], &m, &grid)
            .unwrap()
            .price
        };
        assert_dual_grad_vs_fd(
            &x0,
            &steps,
            eval_multi,
            |p| {
                let m = flat_equity_market(as_of, horizon, p[3], p[4], p[5]);
                DatedStrikeResettableOption::new(
                    kind,
                    dir,
                    p[1],
                    p[2],
                    vec![r1, r2, r3],
                    expiry,
                    expiry,
                )
                .unwrap()
                .price_markov_quadrature(as_of, p[0], &[], &m, &grid)
                .unwrap()
                .price
            },
            5e-5,
            &format!("Multi-date m=3 Markov spline ({kind:?})"),
        );

        let guard = TapeScope::guard_with_capacity(65_536);
        let tv: [TapeVar; 6] =
            core::array::from_fn(|i| TapeScope::with_active(|t| t.variable(x0[i])));
        let m_tv = flat_equity_market(as_of, horizon, tv[3], tv[4], tv[5]);
        let price_tv = DatedStrikeResettableOption::new(
            kind,
            dir,
            tv[1],
            tv[2],
            vec![r1, r2, r3],
            expiry,
            expiry,
        )
        .unwrap()
        .price_markov_quadrature(as_of, tv[0], &[], &m_tv, &grid)
        .unwrap()
        .price;
        let mut tape: ArenaTape = guard.stop().unwrap();
        let adj = tape.gradient_from(price_tv);
        for i in 0..6 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += steps[i];
            xm[i] -= steps[i];
            let fd = (eval_multi(&xp) - eval_multi(&xm)) / (2.0 * steps[i]);
            assert_close(
                adj.gradient(tv[i]),
                fd,
                5e-5 * fd.abs().max(1.0),
                &format!("Multi-date m=3 ArenaTape ({kind:?}) grad[{i}] vs FD"),
            );
        }
        tape.clear();
    }
}

// =============================================================================
// 3. DatedForwardVolatilityAgreement: Fair-Vol Roundtrip, Arbitrage Rejection, AD
// =============================================================================

fn fva_from_spot_vols<T: Real>(
    vol_start: T,
    vol_expiry: T,
    years: i32,
) -> Result<ql_exotics::FvaValuation<T>, WorstOfResettableFvaError> {
    let c = T::from_f64;
    let as_of = d(2025, 1, 2);
    let start = as_of.add_days(365);
    let expiry = as_of.add_days(years * 365);
    let flat = flat_equity_market(as_of, expiry, c(0.), c(0.), c(0.));
    let fva = DatedForwardVolatilityAgreement::new(
        FvaPosition::Long,
        FvaPayoffStyle::ForwardVolDiff,
        FvaStrikeBasis::Forward,
        start,
        expiry,
        expiry,
        c(1.),
        c(0.2),
        c(1.),
    )
    .unwrap();
    fva.price(&FvaMarket {
        as_of,
        day_counter: DayCounter::Act365Fixed,
        spot: c(1.),
        discount_curve: &flat.risk_free,
        carry_curve: &flat.carry,
        vol_input: FvaVolInput::SpotVols {
            vol_start,
            vol_expiry,
        },
    })
}

#[test]
fn fva_zero_spot_vols_preserve_only_zero_variance_directions() {
    fn boundary<T: Real>(v: T) {
        for start in [T::zero(), v] {
            assert_eq!(
                fva_from_spot_vols(start, v, 2).unwrap_err(),
                WorstOfResettableFvaError::DeterministicKink
            );
        }
    }
    assert_eq!(fva_from_spot_vols(0., 0., 2).unwrap().fair_forward_vol, 0.);
    boundary(Dual::<1>::variable(0., 0));
    let v = Dual2::<1>::variable(0., 0);
    boundary(v);
    // At T1=1 and T2=4, the variance spread along (2v,v) is identically zero.
    assert_eq!(
        fva_from_spot_vols(v * 2., v, 4)
            .unwrap()
            .fair_forward_vol
            .into_parts(),
        Dual2::zero().into_parts()
    );
    let guard = TapeScope::guard_with_hessian();
    let x = TapeScope::with_active(|t| t.variable(0.));
    let n = TapeScope::with_active(|t| t.len());
    boundary(x);
    assert_eq!(TapeScope::with_active(|t| t.len()), n);
    assert_eq!(
        fva_from_spot_vols(x * 2., x, 4)
            .unwrap()
            .fair_forward_vol
            .val(),
        0.
    );
    drop(guard.stop());
}

#[test]
fn fva_spot_variance_cancellation_and_low_volatility_vega() {
    type D = Dual2<2>;
    let c = D::from_value;
    let value = |a, b| fva_from_spot_vols(a, b, 2);
    // The rounded spot variances coincide. Their product residuals do not.
    let (a, b) = (0.3_f64, 0.21213203435596426_f64);
    let forward = (2. * b.mul_add(b, -b * b) - a.mul_add(a, -a * a)).sqrt();
    let p = value(c(a), c(b)).unwrap();
    assert_close(
        p.fair_forward_vol.val,
        forward,
        1e-22,
        "forward spot variance",
    );
    assert!(matches!(
        value(c(a), c(b.next_down())),
        Err(WorstOfResettableFvaError::CalendarVarianceArbitrage)
    ));
    for vol in [1e-15, 1e-16, 1e-200] {
        let sigma = D::variable(vol, 0);
        let p = value(sigma, sigma).unwrap();
        assert_close(p.fair_forward_vol.val / vol, 1., 1e-14, "flat volatility");
        assert_close(
            p.fair_forward_vol.d1[0],
            1.,
            1e-14,
            "flat volatility tangent",
        );
        assert_close(
            p.fair_straddle_premium.val / vol,
            (2. / std::f64::consts::PI).sqrt(),
            1e-14,
            "small ATM premium",
        );
        let marks = value(sigma, D::variable(vol, 1)).unwrap().fair_forward_vol;
        assert_close(
            marks.d2[0][1] * vol,
            2.,
            1e-14,
            "scaled forward-vol cross derivative",
        );
    }
}

#[test]
fn fva_retains_the_forward_variance_of_a_short_flattening_curve_segment() {
    let as_of = d(2025, 1, 2);
    let start = as_of.add_days(365);
    let expiry = start.add_days(1);
    let end = start.add_days(365);
    let dc = DayCounter::Act365Fixed;
    let flat = flat_equity_market(as_of, end, 0., 0., 0.);
    let vc = EquityVarianceCurve::new(
        as_of,
        dc.clone(),
        vec![(start, 1.), (end, 1. + f64::EPSILON)],
    )
    .unwrap();
    let market = FvaMarket {
        as_of,
        day_counter: dc,
        spot: 100.,
        discount_curve: &flat.risk_free,
        carry_curve: &flat.carry,
        vol_input: FvaVolInput::VarianceCurve(&vc),
    };
    let fva = DatedForwardVolatilityAgreement::new(
        FvaPosition::Long,
        FvaPayoffStyle::ForwardVolDiff,
        FvaStrikeBasis::Forward,
        start,
        expiry,
        start,
        1.,
        0.2,
        1.,
    )
    .unwrap();
    // The local annual variance is exactly the slope of the second segment.
    assert_close(
        fva.price(&market).unwrap().fair_forward_vol,
        f64::EPSILON.sqrt(),
        1e-20,
        "forward variance increment",
    );
}

#[test]
fn fva_fair_vol_zero_npv_roundtrip_straddle_identity_and_calendar_arbitrage() {
    let as_of = d(2025, 1, 2);
    let start = as_of.add_days(180);
    let expiry = as_of.add_days(365);
    let horizon = as_of.add_days(400);
    let dc = DayCounter::Act365Fixed;
    let r = 0.04;
    let q = 0.018;
    let spot = 105.0;
    let notional = 10_000.0;
    let t1 = dc.year_fraction(as_of, start, None, None);
    let t2 = dc.year_fraction(as_of, expiry, None, None);
    let tau = t2 - t1;
    let vol1 = 0.21;
    let vol2 = 0.25;
    let expected_fwd_vol = ((vol2 * vol2 * t2 - vol1 * vol1 * t1) / tau).sqrt();

    let eq_mkt = flat_equity_market(as_of, horizon, r, q, vol2);
    let fva_mkt = FvaMarket {
        as_of,
        day_counter: dc.clone(),
        spot,
        discount_curve: &eq_mkt.risk_free,
        carry_curve: &eq_mkt.carry,
        vol_input: FvaVolInput::SpotVols {
            vol_start: vol1,
            vol_expiry: vol2,
        },
    };

    // A. ForwardStraddlePriceDiff ATMF: verify exact closed form 4*Phi(s/2) - 2 & zero-NPV roundtrip.
    let fva_atmf_t1 = DatedForwardVolatilityAgreement::new(
        FvaPosition::Long,
        FvaPayoffStyle::ForwardStraddlePriceDiff,
        FvaStrikeBasis::Forward,
        start,
        expiry,
        start,
        1.0,
        0.22,
        notional,
    )
    .unwrap();
    let res_t1 = fva_atmf_t1.price(&fva_mkt).unwrap();
    assert_close(
        res_t1.fair_forward_vol,
        expected_fwd_vol,
        1e-15,
        "fair_forward_vol",
    );
    let expected_straddle = notional
        * spot
        * (-q * t2).exp()
        * (4.0 * norm_cdf(0.5 * expected_fwd_vol * tau.sqrt()) - 2.0);
    assert_close(
        res_t1.fair_straddle_premium,
        expected_straddle,
        1e-10,
        "ATMF forward straddle exact closed-form",
    );

    // Settling discounted straddle at t1 equals settling undiscounted forward straddle at t2.
    let fva_atmf_t2 = DatedForwardVolatilityAgreement::new(
        FvaPosition::Long,
        FvaPayoffStyle::ForwardStraddlePriceDiff,
        FvaStrikeBasis::Forward,
        start,
        expiry,
        expiry,
        1.0,
        0.22,
        notional,
    )
    .unwrap();
    let res_t2 = fva_atmf_t2.price(&fva_mkt).unwrap();
    assert_close(
        res_t1.npv,
        res_t2.npv,
        1e-12,
        "t1 vs t2 straddle settlement equivalence",
    );

    // Roundtrip: contracting at fair_forward_vol yields exact NPV == 0 for both strike bases.
    for &basis in &[FvaStrikeBasis::Forward, FvaStrikeBasis::Spot] {
        for &m in &[0.95, 1.0, 1.07] {
            let fair = DatedForwardVolatilityAgreement::new(
                FvaPosition::Long,
                FvaPayoffStyle::ForwardStraddlePriceDiff,
                basis,
                start,
                expiry,
                start,
                m,
                res_t1.fair_forward_vol,
                notional,
            )
            .unwrap()
            .price(&fva_mkt)
            .unwrap();
            assert_close(
                fair.npv,
                0.0,
                1e-13,
                &format!("Straddle FVA zero NPV ({basis:?}, m={m})"),
            );
        }
    }

    // B. ForwardVolDiff with and without vol-of-vol convexity adjustment.
    let xi = 0.45;
    let fva_vol_adj = DatedForwardVolatilityAgreement::new(
        FvaPosition::Long,
        FvaPayoffStyle::ForwardVolDiff,
        FvaStrikeBasis::Forward,
        start,
        expiry,
        expiry,
        1.0,
        0.22,
        500_000.0,
    )
    .unwrap()
    .with_convexity_vol_of_vol(xi)
    .unwrap();
    let res_adj = fva_vol_adj.price(&fva_mkt).unwrap();
    let expected_adj_vol = expected_fwd_vol * (-0.125 * xi * xi * t1).exp();
    assert_close(
        res_adj.fair_forward_vol,
        expected_adj_vol,
        1e-15,
        "convexity-adjusted fair forward vol",
    );
    assert!(res_adj.fair_forward_vol < res_adj.unadjusted_forward_vol);

    let fva_vol_zero = DatedForwardVolatilityAgreement::new(
        FvaPosition::Short,
        FvaPayoffStyle::ForwardVolDiff,
        FvaStrikeBasis::Forward,
        start,
        expiry,
        expiry,
        1.0,
        res_adj.fair_forward_vol,
        500_000.0,
    )
    .unwrap()
    .with_convexity_vol_of_vol(xi)
    .unwrap()
    .price(&fva_mkt)
    .unwrap();
    assert_close(
        fva_vol_zero.npv,
        0.0,
        1e-13,
        "ForwardVolDiff fair strike zero NPV",
    );

    // Equivalent TotalVariances and VarianceCurve inputs match SpotVols identically,
    // and post-expiry settlement discounts by D_r(t2, t_settle).
    let vc = EquityVarianceCurve::new(
        as_of,
        dc.clone(),
        vec![(start, vol1 * vol1 * t1), (expiry, vol2 * vol2 * t2)],
    )
    .unwrap();
    let mkt_vc = FvaMarket {
        vol_input: FvaVolInput::VarianceCurve(&vc),
        ..fva_mkt.clone()
    };
    let mkt_tv = FvaMarket {
        vol_input: FvaVolInput::TotalVariances {
            var_start: vol1 * vol1 * t1,
            var_expiry: vol2 * vol2 * t2,
        },
        ..fva_mkt.clone()
    };
    assert_close(
        fva_atmf_t1.price(&mkt_vc).unwrap().npv,
        res_t1.npv,
        1e-13,
        "FVA VarianceCurve parity",
    );
    assert_close(
        fva_atmf_t1.price(&mkt_tv).unwrap().npv,
        res_t1.npv,
        1e-13,
        "FVA TotalVariances parity",
    );

    let delayed_settle = expiry.add_days(30);
    let fva_delayed = DatedForwardVolatilityAgreement::new(
        FvaPosition::Long,
        FvaPayoffStyle::ForwardStraddlePriceDiff,
        FvaStrikeBasis::Forward,
        start,
        expiry,
        delayed_settle,
        1.0,
        0.22,
        notional,
    )
    .unwrap()
    .price(&fva_mkt)
    .unwrap();
    let df_lag = eq_mkt
        .risk_free
        .relative_discount(expiry, delayed_settle)
        .unwrap();
    assert_close(
        fva_delayed.npv,
        res_t1.npv * df_lag,
        1e-11,
        "FVA delayed post-expiry discount",
    );

    // C. Calendar-variance arbitrage rejection when sigma(t2)^2 * t2 < sigma(t1)^2 * t1.
    let bad_mkt = FvaMarket {
        as_of,
        day_counter: dc.clone(),
        spot,
        discount_curve: &eq_mkt.risk_free,
        carry_curve: &eq_mkt.carry,
        vol_input: FvaVolInput::SpotVols {
            vol_start: 0.40,
            vol_expiry: 0.25, // 0.40^2 * 0.493 = 0.0789 > 0.25^2 * 1.0 = 0.0625
        },
    };
    assert_eq!(
        fva_atmf_t1.price(&bad_mkt),
        Err(WorstOfResettableFvaError::CalendarVarianceArbitrage)
    );

    let bad_var_mkt = FvaMarket {
        as_of,
        day_counter: dc,
        spot,
        discount_curve: &eq_mkt.risk_free,
        carry_curve: &eq_mkt.carry,
        vol_input: FvaVolInput::TotalVariances {
            var_start: 0.06,
            var_expiry: 0.055,
        },
    };
    assert_eq!(
        fva_vol_adj.price(&bad_var_mkt),
        Err(WorstOfResettableFvaError::CalendarVarianceArbitrage)
    );
}

#[test]
fn fva_dual_and_arena_ad_vs_fd() {
    let as_of = d(2025, 1, 2);
    let start = as_of.add_days(150);
    let expiry = as_of.add_days(365);
    let horizon = as_of.add_days(400);
    let dc = DayCounter::Act365Fixed;

    // [spot, vol1, vol2, strike_vol, moneyness, xi]
    let x0 = [100.0, 0.20, 0.25, 0.23, 1.03, 0.40];
    let steps = [1e-4, 1e-6, 1e-6, 1e-6, 1e-5, 1e-5];

    for &(style, basis) in &[
        (
            FvaPayoffStyle::ForwardStraddlePriceDiff,
            FvaStrikeBasis::Spot,
        ),
        (FvaPayoffStyle::ForwardVolDiff, FvaStrikeBasis::Forward),
    ] {
        let eval_f64 = |p: &[f64]| {
            let eq = flat_equity_market(as_of, horizon, 0.04, 0.015, p[2]);
            let mkt = FvaMarket {
                as_of,
                day_counter: dc.clone(),
                spot: p[0],
                discount_curve: &eq.risk_free,
                carry_curve: &eq.carry,
                vol_input: FvaVolInput::SpotVols {
                    vol_start: p[1],
                    vol_expiry: p[2],
                },
            };
            DatedForwardVolatilityAgreement::new(
                FvaPosition::Long,
                style,
                basis,
                start,
                expiry,
                expiry,
                p[4],
                p[3],
                10_000.0,
            )
            .unwrap()
            .with_convexity_vol_of_vol(p[5])
            .unwrap()
            .price(&mkt)
            .unwrap()
            .npv
        };
        assert_dual_grad_vs_fd(
            &x0,
            &steps,
            eval_f64,
            |p| {
                let eq = flat_equity_market(
                    as_of,
                    horizon,
                    Real::from_f64(0.04),
                    Real::from_f64(0.015),
                    p[2],
                );
                let mkt = FvaMarket {
                    as_of,
                    day_counter: dc.clone(),
                    spot: p[0],
                    discount_curve: &eq.risk_free,
                    carry_curve: &eq.carry,
                    vol_input: FvaVolInput::SpotVols {
                        vol_start: p[1],
                        vol_expiry: p[2],
                    },
                };
                DatedForwardVolatilityAgreement::new(
                    FvaPosition::Long,
                    style,
                    basis,
                    start,
                    expiry,
                    expiry,
                    p[4],
                    p[3],
                    Real::from_f64(10_000.0),
                )
                .unwrap()
                .with_convexity_vol_of_vol(p[5])
                .unwrap()
                .price(&mkt)
                .unwrap()
                .npv
            },
            1e-6,
            &format!("FVA ({style:?})"),
        );

        let guard = TapeScope::guard();
        let tv: [TapeVar; 6] =
            core::array::from_fn(|i| TapeScope::with_active(|t| t.variable(x0[i])));
        let eq = flat_equity_market(
            as_of,
            horizon,
            Real::from_f64(0.04),
            Real::from_f64(0.015),
            tv[2],
        );
        let mkt = FvaMarket {
            as_of,
            day_counter: dc.clone(),
            spot: tv[0],
            discount_curve: &eq.risk_free,
            carry_curve: &eq.carry,
            vol_input: FvaVolInput::SpotVols {
                vol_start: tv[1],
                vol_expiry: tv[2],
            },
        };
        let npv_tv = DatedForwardVolatilityAgreement::new(
            FvaPosition::Long,
            style,
            basis,
            start,
            expiry,
            expiry,
            tv[4],
            tv[3],
            Real::from_f64(10_000.0),
        )
        .unwrap()
        .with_convexity_vol_of_vol(tv[5])
        .unwrap()
        .price(&mkt)
        .unwrap()
        .npv;
        let mut tape: ArenaTape = guard.stop().unwrap();
        let adj = tape.gradient_from(npv_tv);
        for i in 0..6 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += steps[i];
            xm[i] -= steps[i];
            let fd = (eval_f64(&xp) - eval_f64(&xm)) / (2.0 * steps[i]);
            assert_close(
                adj.gradient(tv[i]),
                fd,
                1e-6 * fd.abs().max(1.0),
                &format!("FVA ({style:?}) ArenaTape grad[{i}] vs FD"),
            );
        }
        tape.clear();
    }
    // Dual + Dual2 2nd-order Hessian check on FVA straddle & expected auto-delta-hedge P&L.
    check_ad_vs_fd!(
        [100.0, 0.20, 0.25, 0.23],
        [1e-3, 1e-4, 1e-4, 1e-4],
        |p| {
            let eq = flat_equity_market(
                as_of,
                horizon,
                Real::from_f64(0.04),
                Real::from_f64(0.015),
                p[2],
            );
            let mkt = FvaMarket {
                as_of,
                day_counter: dc.clone(),
                spot: p[0],
                discount_curve: &eq.risk_free,
                carry_curve: &eq.carry,
                vol_input: FvaVolInput::SpotVols {
                    vol_start: p[1],
                    vol_expiry: p[2],
                },
            };
            DatedForwardVolatilityAgreement::new(
                FvaPosition::Long,
                FvaPayoffStyle::ForwardStraddlePriceDiff,
                FvaStrikeBasis::Forward,
                start,
                expiry,
                expiry,
                Real::one(),
                p[3],
                Real::from_f64(10_000.0),
            )
            .unwrap()
            .price(&mkt)
            .unwrap()
            .npv
        },
        1e-5,
        5e-3,
        "FVA ForwardStraddlePriceDiff Dual+Dual2"
    );
}

// =============================================================================
// 4. AnalyticAutoDeltaHedgedOptionEngine: El Karoui Convergence, Expected P&L, AD
// =============================================================================

#[test]
fn a_short_hedge_still_buys_and_finances_the_option_premium() {
    for (time, vol) in [(1e-16, 0.2), (1., 1e-20)] {
        let engine = AnalyticAutoDeltaHedgedOptionEngine::new(
            OptionType::Call,
            AutoDeltaHedgePosition::Long,
            1.,
            time,
            0.,
            0.,
            vol,
        )
        .unwrap();
        let out = engine
            .evaluate_path(&[(0., 1.), (time, 1.)], Some(vol))
            .unwrap();
        let sd = vol * time.sqrt();
        let price = sd / (2. * std::f64::consts::PI).sqrt();
        assert_close(
            out.initial_option_value / price,
            1.,
            1e-13,
            "option premium",
        );
        assert_close(out.terminal_pnl / price, -1., 1e-13, "funded loss");
        assert_close(out.steps[1].step_pnl / price, -1., 1e-13, "step P&L");
        assert_close(
            out.steps[0].gamma * sd,
            1. / (2. * std::f64::consts::PI).sqrt(),
            1e-13,
            "live gamma",
        );
    }
}

#[test]
fn auto_delta_hedge_forward_identity_step_accounting_and_transaction_costs() {
    let maturity = 1.0;
    let r = 0.05;
    let q = 0.02;
    let k = 102.0;
    let vol_h = 0.22;
    let path = vec![(0.0, 100.0), (0.3, 108.5), (0.7, 94.0), (1.0, 106.0)];

    // A. Zero-gamma forward identity (Call - Put = Forward): exact 0 P&L difference on ANY path!
    let call_eng = AnalyticAutoDeltaHedgedOptionEngine::new(
        OptionType::Call,
        AutoDeltaHedgePosition::Long,
        k,
        maturity,
        r,
        q,
        vol_h,
    )
    .unwrap();
    let put_eng = AnalyticAutoDeltaHedgedOptionEngine::new(
        OptionType::Put,
        AutoDeltaHedgePosition::Long,
        k,
        maturity,
        r,
        q,
        vol_h,
    )
    .unwrap();
    let rep_c = call_eng.evaluate_path(&path, Some(vol_h)).unwrap();
    let rep_p = put_eng.evaluate_path(&path, Some(vol_h)).unwrap();
    assert_close(
        rep_c.terminal_pnl - rep_p.terminal_pnl,
        0.0,
        1e-12,
        "Call - Put zero-gamma forward replication identity",
    );
    assert_close(
        rep_c.expected_pnl_terminal.unwrap(),
        0.0,
        1e-14,
        "zero expected P&L when sigma_real == sigma_hedge",
    );

    // B. Step-by-step compounded P&L identity and transaction-cost monotonicity for Long & Short.
    for &pos in &[AutoDeltaHedgePosition::Long, AutoDeltaHedgePosition::Short] {
        let eng0 = AnalyticAutoDeltaHedgedOptionEngine::new(
            OptionType::Call,
            pos,
            k,
            maturity,
            r,
            q,
            vol_h,
        )
        .unwrap()
        .with_notional(250.0)
        .unwrap();
        let eng_tc = eng0.with_transaction_cost_rate(0.0025).unwrap();
        let r0 = eng0.evaluate_path(&path, None).unwrap();
        let rtc = eng_tc.evaluate_path(&path, None).unwrap();

        let sum_step_pnl: f64 = rtc
            .steps
            .iter()
            .skip(1)
            .map(|st| st.step_pnl * (r * (maturity - st.time)).exp())
            .sum();
        assert_close(
            rtc.terminal_pnl,
            sum_step_pnl,
            1e-10,
            &format!("compounded step_pnl sum == terminal_pnl ({pos:?})"),
        );
        assert!(rtc.total_transaction_costs_terminal > 0.0);
        assert_close(
            r0.terminal_pnl - rtc.terminal_pnl,
            rtc.total_transaction_costs_terminal,
            1e-10,
            &format!("transaction cost drag ({pos:?})"),
        );
    }
}

#[test]
fn auto_delta_hedge_el_karoui_convergence_and_expected_pnl_monte_carlo() {
    let maturity = 1.0;
    let r = 0.04;
    let q = 0.015;
    let s0 = 100.0;
    let k = 100.0;
    let vol_h = 0.18;
    let vol_r = 0.28;

    // A. Fixed continuous Brownian path subsampled at N = 16, 64, 256, 1024, 4096.
    let n_fine = 4_096_usize;
    let dt_fine = maturity / n_fine as f64;
    let rng = ql_math::PhiloxRng::new(0xDE17_A4ED_6E01);
    let mut fine_path = Vec::with_capacity(n_fine + 1);
    let mut s = s0;
    fine_path.push((0.0, s));
    let mut step_idx = 0_u32;
    let mut buf = [0.0; 4];
    for step in 0..n_fine {
        if step % 4 == 0 {
            buf = rng.normal4(42, step_idx);
            step_idx += 1;
        }
        let z = buf[step % 4];
        s *= ((r - q - 0.5 * vol_r * vol_r) * dt_fine + vol_r * dt_fine.sqrt() * z).exp();
        fine_path.push(((step + 1) as f64 * dt_fine, s));
    }

    let eng = AnalyticAutoDeltaHedgedOptionEngine::new(
        OptionType::Call,
        AutoDeltaHedgePosition::Long,
        k,
        maturity,
        r,
        q,
        vol_h,
    )
    .unwrap();

    // Compute fine El Karoui-Jeanblanc-Shreve pathwise variance integral:
    // I = int_0^T 0.5 * e^{r(T-t)} * Gamma_h(t, S_t) * S_t^2 * (vol_r^2 - vol_h^2) dt.
    let fine_rep = eng.evaluate_path(&fine_path, Some(vol_r)).unwrap();
    let el_karoui_integral: f64 = fine_rep
        .steps
        .iter()
        .take(n_fine)
        .map(|st| {
            0.5 * (r * (maturity - st.time)).exp()
                * st.gamma
                * st.spot
                * st.spot
                * (vol_r * vol_r - vol_h * vol_h)
                * dt_fine
        })
        .sum();

    let mut residuals = Vec::new();
    for &n in &[16_usize, 64, 256, 1024, 4096] {
        let stride = n_fine / n;
        let sub_path: Vec<(f64, f64)> = (0..=n).map(|i| fine_path[i * stride]).collect();
        let rep = eng.evaluate_path(&sub_path, Some(vol_r)).unwrap();
        residuals.push(rep.hedging_residual_terminal.abs());
    }
    // Hedging residual |terminal_pnl - gamma_theta_attribution| decays sharply as dt -> 0.
    assert!(
        residuals[4] < 0.02 && residuals[4] < residuals[0] * 0.05,
        "residual failed to decay as dt -> 0: {residuals:?}"
    );
    // Fine terminal P&L and gamma-theta attribution both converge to the El Karoui integral.
    assert_close(
        fine_rep.terminal_pnl,
        fine_rep.gamma_theta_attribution_terminal,
        0.02,
        "fine terminal_pnl vs gamma_theta_attribution",
    );
    assert_close(
        fine_rep.terminal_pnl,
        el_karoui_integral,
        0.5,
        "fine terminal_pnl vs El Karoui integral (pathwise realized vol noise O(1/sqrt(N)))",
    );

    // B. Exact analytical expected P&L sign & MC ensemble verification.
    let exp_long_cheap = eng.expected_terminal_pnl(s0, vol_r).unwrap();
    assert!(
        exp_long_cheap > 0.0,
        "long option hedged at vol_h < vol_r has E[PnL] > 0"
    );
    let exp_equal = eng.expected_terminal_pnl(s0, vol_h).unwrap();
    assert_close(
        exp_equal,
        0.0,
        1e-14,
        "sigma_real == sigma_hedge => E[PnL] == 0",
    );
    let exp_long_rich = eng.expected_terminal_pnl(s0, 0.12).unwrap();
    assert!(
        exp_long_rich < 0.0,
        "long option hedged at vol_h > vol_r has E[PnL] < 0"
    );

    // Ensemble mean over 512 antithetic GBM paths (N = 24 steps) matches exact expected_terminal_pnl!
    let n_steps = 24_usize;
    let dt = maturity / n_steps as f64;
    let mut sobol = SobolGenerator::try_new(n_steps).unwrap();
    let mut z = vec![0.0; n_steps];
    let n_pairs = 512_usize;
    let mut mean_pnl = 0.0;
    let mut m2_pnl = 0.0;
    let mut path_buf = vec![(0.0, s0); n_steps + 1];

    for p in 0..n_pairs {
        sobol.try_next_normal_point(&mut z).unwrap();
        let mut eval_dir = |sgn: f64| -> f64 {
            let mut spot = s0;
            path_buf[0] = (0.0, spot);
            for k_idx in 0..n_steps {
                spot *=
                    ((r - q - 0.5 * vol_r * vol_r) * dt + vol_r * dt.sqrt() * sgn * z[k_idx]).exp();
                path_buf[k_idx + 1] = ((k_idx + 1) as f64 * dt, spot);
            }
            eng.evaluate_path(&path_buf, None).unwrap().terminal_pnl
        };
        let pair_avg = 0.5 * (eval_dir(1.0) + eval_dir(-1.0));
        let delta = pair_avg - mean_pnl;
        mean_pnl += delta / (p + 1) as f64;
        m2_pnl += delta * (pair_avg - mean_pnl);
    }
    let se = (m2_pnl / ((n_pairs - 1) as f64 * n_pairs as f64)).sqrt();
    assert_close(
        mean_pnl,
        exp_long_cheap,
        3.5 * se.max(0.05),
        "MC ensemble mean discrete delta-hedged P&L == exact analytical expected_terminal_pnl",
    );
}

#[test]
fn auto_delta_hedge_dual_and_arena_ad_vs_fd() {
    let maturity = 1.0;
    let times = [0.0, 0.25, 0.5, 0.75, 1.0];
    let spots = [100.0, 104.0, 97.5, 103.5, 108.0];
    // [strike, rate, div_yield, hedge_vol, kappa, spot_0]
    let x0 = [100.0, 0.04, 0.015, 0.22, 0.002, 100.0];
    let steps = [1e-4, 1e-6, 1e-6, 1e-5, 1e-6, 1e-4];

    let eval_f64 = |p: &[f64]| {
        let eng = AnalyticAutoDeltaHedgedOptionEngine::new(
            OptionType::Call,
            AutoDeltaHedgePosition::Long,
            p[0],
            maturity,
            p[1],
            p[2],
            p[3],
        )
        .unwrap()
        .with_transaction_cost_rate(p[4])
        .unwrap();
        let path: Vec<(f64, f64)> = times
            .iter()
            .enumerate()
            .map(|(i, &t)| (t, if i == 0 { p[5] } else { spots[i] }))
            .collect();
        let rep = eng.evaluate_path(&path, None).unwrap();
        rep.terminal_pnl + rep.gamma_theta_attribution_terminal
    };

    assert_dual_grad_vs_fd(
        &x0,
        &steps,
        eval_f64,
        |p| {
            let eng = AnalyticAutoDeltaHedgedOptionEngine::new(
                OptionType::Call,
                AutoDeltaHedgePosition::Long,
                p[0],
                maturity,
                p[1],
                p[2],
                p[3],
            )
            .unwrap()
            .with_transaction_cost_rate(p[4])
            .unwrap();
            let path: Vec<(f64, Dual<1>)> = times
                .iter()
                .enumerate()
                .map(|(i, &t)| {
                    (
                        t,
                        if i == 0 {
                            p[5]
                        } else {
                            Real::from_f64(spots[i])
                        },
                    )
                })
                .collect();
            let rep = eng.evaluate_path(&path, None).unwrap();
            rep.terminal_pnl + rep.gamma_theta_attribution_terminal
        },
        1e-5,
        "AutoDeltaHedge pathwise PnL + attribution",
    );

    let guard = TapeScope::guard();
    let tv: [TapeVar; 6] = core::array::from_fn(|i| TapeScope::with_active(|t| t.variable(x0[i])));
    let eng_tv = AnalyticAutoDeltaHedgedOptionEngine::new(
        OptionType::Call,
        AutoDeltaHedgePosition::Long,
        tv[0],
        maturity,
        tv[1],
        tv[2],
        tv[3],
    )
    .unwrap()
    .with_transaction_cost_rate(tv[4])
    .unwrap();
    let path_tv: Vec<(f64, TapeVar)> = times
        .iter()
        .enumerate()
        .map(|(i, &t)| {
            (
                t,
                if i == 0 {
                    tv[5]
                } else {
                    Real::from_f64(spots[i])
                },
            )
        })
        .collect();
    let rep_tv = eng_tv.evaluate_path(&path_tv, None).unwrap();
    let out_tv = rep_tv.terminal_pnl + rep_tv.gamma_theta_attribution_terminal;
    let mut tape: ArenaTape = guard.stop().unwrap();
    let adj = tape.gradient_from(out_tv);
    for i in 0..6 {
        let mut xp = x0;
        let mut xm = x0;
        xp[i] += steps[i];
        xm[i] -= steps[i];
        let fd = (eval_f64(&xp) - eval_f64(&xm)) / (2.0 * steps[i]);
        assert_close(
            adj.gradient(tv[i]),
            fd,
            1e-5 * fd.abs().max(1.0),
            &format!("AutoDeltaHedge ArenaTape grad[{i}] vs FD"),
        );
    }
    check_ad_vs_fd!(
        [100.0, 100.0, 0.20, 0.26],
        [1e-3, 1e-3, 1e-4, 1e-4],
        |p| {
            AnalyticAutoDeltaHedgedOptionEngine::new(
                OptionType::Call,
                AutoDeltaHedgePosition::Long,
                p[1],
                maturity,
                Real::from_f64(0.04),
                Real::from_f64(0.015),
                p[2],
            )
            .unwrap()
            .expected_terminal_pnl(p[0], p[3])
            .unwrap()
        },
        1e-5,
        5e-3,
        "AutoDeltaHedge expected_terminal_pnl Dual+Dual2"
    );
    tape.clear();
}

// =============================================================================
// 5. TapeScope::rollback_on_err Zero-Leak Invariance Across All Four Modules
// =============================================================================

#[test]
fn tape_scope_rollback_on_err_zero_leak_across_all_modules() {
    let as_of = d(2025, 1, 2);
    let d1 = as_of.add_days(120);
    let d2 = as_of.add_days(240);
    let expiry = as_of.add_days(365);
    let horizon = as_of.add_days(400);
    let dc = DayCounter::Act365Fixed;

    let guard = TapeScope::guard();
    let s_tv = TapeScope::with_active(|t| t.variable(100.0));
    let neg_tv = TapeScope::with_active(|t| t.variable(-1.0));
    let r_tv = TapeScope::with_active(|t| t.variable(0.04));
    let q_tv = TapeScope::with_active(|t| t.variable(0.015));
    let v_hi = TapeScope::with_active(|t| t.variable(0.42));
    let v_lo = TapeScope::with_active(|t| t.variable(0.22));
    let eq_tv = flat_equity_market(as_of, horizon, r_tv, q_tv, v_lo);

    // 1) WorstOfSwapMarket::from_flat non-PSD correlation error (after curves built on tape!)
    let len0 = TapeScope::with_active(|t| t.len());
    let bad_corr = vec![
        vec![Real::one(), Real::from_f64(0.9), Real::from_f64(0.9)],
        vec![Real::from_f64(0.9), Real::one(), Real::from_f64(-0.9)],
        vec![Real::from_f64(0.9), Real::from_f64(-0.9), Real::one()],
    ];
    assert!(
        WorstOfSwapMarket::from_flat(
            as_of,
            horizon,
            dc.clone(),
            r_tv,
            &[s_tv, s_tv, s_tv],
            &[q_tv, q_tv, q_tv],
            &[v_lo, v_lo, v_lo],
            bad_corr,
        )
        .is_err()
    );
    assert_eq!(
        TapeScope::with_active(|t| t.len()),
        len0,
        "WorstOfSwapMarket::from_flat must roll back tape on non-PSD correlation"
    );

    // 2) DatedWorstOfBasketSwap::price_qmc error (bad config after valid swap construction)
    let good_swap = DatedWorstOfBasketSwap::new(
        Real::from_f64(10_000.0),
        vec![s_tv],
        vec![WorstOfSwapObsDate::new(
            d1,
            d1,
            0.33,
            Real::from_f64(0.9),
            Real::from_f64(0.03),
            None,
            Real::zero(),
        )],
        false,
        WorstOfSwapKnockInStyle::None,
        Real::zero(),
        Real::zero(),
    )
    .unwrap();
    let good_mkt = WorstOfSwapMarket::from_flat(
        as_of,
        horizon,
        dc.clone(),
        r_tv,
        &[s_tv],
        &[q_tv],
        &[v_lo],
        equicorr(1, Real::zero()),
    )
    .unwrap();
    let len1 = TapeScope::with_active(|t| t.len());
    assert!(
        good_swap
            .price_qmc(
                &good_mkt,
                &WorstOfSwapMcConfig {
                    num_paths: 0,
                    ..Default::default()
                },
            )
            .is_err()
    );
    assert_eq!(
        TapeScope::with_active(|t| t.len()),
        len1,
        "DatedWorstOfBasketSwap::price_qmc must roll back tape on invalid config"
    );

    // 3) DatedStrikeResettableOption::price_analytic_single_reset error (2 future resets)
    let opt_2 = DatedStrikeResettableOption::new_call(s_tv, vec![d1, d2], expiry, expiry).unwrap();
    let len2 = TapeScope::with_active(|t| t.len());
    assert!(
        opt_2
            .price_analytic_single_reset(as_of, s_tv, &[], &eq_tv)
            .is_err()
    );
    assert_eq!(
        TapeScope::with_active(|t| t.len()),
        len2,
        "DatedStrikeResettableOption::price_analytic_single_reset must roll back tape"
    );

    // 4) DatedForwardVolatilityAgreement::price calendar arbitrage error (after w1, w2 computed on tape!)
    let fva_tv = DatedForwardVolatilityAgreement::new(
        FvaPosition::Long,
        FvaPayoffStyle::ForwardStraddlePriceDiff,
        FvaStrikeBasis::Forward,
        d2,
        expiry,
        expiry,
        Real::one(),
        v_lo,
        Real::from_f64(10_000.0),
    )
    .unwrap();
    let arb_fva_mkt = FvaMarket {
        as_of,
        day_counter: dc,
        spot: s_tv,
        discount_curve: &eq_tv.risk_free,
        carry_curve: &eq_tv.carry,
        vol_input: FvaVolInput::SpotVols {
            vol_start: v_hi,
            vol_expiry: v_lo,
        },
    };
    let len3 = TapeScope::with_active(|t| t.len());
    assert_eq!(
        fva_tv.price(&arb_fva_mkt),
        Err(WorstOfResettableFvaError::CalendarVarianceArbitrage)
    );
    assert_eq!(
        TapeScope::with_active(|t| t.len()),
        len3,
        "DatedForwardVolatilityAgreement::price must roll back tape on calendar arbitrage"
    );

    // 5) AnalyticAutoDeltaHedgedOptionEngine::evaluate_path error (non-positive spot mid-path)
    let hedge_tv = AnalyticAutoDeltaHedgedOptionEngine::new(
        OptionType::Call,
        AutoDeltaHedgePosition::Long,
        s_tv,
        1.0,
        r_tv,
        q_tv,
        v_lo,
    )
    .unwrap();
    let len4 = TapeScope::with_active(|t| t.len());
    assert!(
        hedge_tv
            .evaluate_path(&[(0.0, s_tv), (0.5, neg_tv), (1.0, s_tv)], None)
            .is_err()
    );
    assert_eq!(
        TapeScope::with_active(|t| t.len()),
        len4,
        "AnalyticAutoDeltaHedgedOptionEngine::evaluate_path must roll back tape on bad path"
    );

    let mut tape: ArenaTape = guard.stop().unwrap();
    tape.clear();
}

#[test]
fn duplicate_row_psd_corr_and_zero_var_increment_smooth_ad_without_false_kink() {
    let as_of = d(2025, 1, 2);
    let dc = DayCounter::Act365Fixed;
    let horizon = as_of.add_days(400);

    // 1. Rank-2 duplicate-row PSD correlation [[1, rho, rho], [rho, 1, 1], [rho, 1, 1]] at rho=0.5:
    //    L(rho) is C^infinity with s22(rho) === 0 (roundoff ~ -2.22e-16). Must succeed on Dual,
    //    Dual2, and ArenaTape with exact derivatives matching central FD (and 2-asset equivalence).
    let obs_dates = [as_of.add_days(120), as_of.add_days(240)];
    let cfg = WorstOfSwapMcConfig {
        num_paths: 256,
        antithetic: true,
        indicator_eps: 0.025,
        smooth_min_temp: 0.015,
        ..Default::default()
    };
    let make_sched = |n_dates: &[Date]| -> Vec<WorstOfSwapObsDate<f64>> {
        let mut out = Vec::new();
        let mut prev = as_of;
        for &obs in n_dates {
            let tau = dc.year_fraction(prev, obs, None, None);
            out.push(WorstOfSwapObsDate::new(
                obs,
                obs,
                tau,
                0.88,
                0.03,
                Some(1.06),
                0.005,
            ));
            prev = obs;
        }
        out
    };
    let make_sched_t = |n_dates: &[Date]| -> Vec<WorstOfSwapObsDate<Dual<1>>> {
        let mut out = Vec::new();
        let mut prev = as_of;
        for &obs in n_dates {
            let tau = dc.year_fraction(prev, obs, None, None);
            out.push(WorstOfSwapObsDate::new(
                obs,
                obs,
                tau,
                Real::from_f64(0.88),
                Real::from_f64(0.03),
                Some(Real::from_f64(1.06)),
                Real::from_f64(0.005),
            ));
            prev = obs;
        }
        out
    };
    let dup_corr = |rho: f64| {
        vec![
            vec![1.0, rho, rho],
            vec![rho, 1.0, 1.0],
            vec![rho, 1.0, 1.0],
        ]
    };
    let eval_dup_f64 = |rho: f64| {
        let sw = DatedWorstOfBasketSwap::new(
            100_000.0,
            vec![100.0; 3],
            make_sched(&obs_dates),
            false,
            WorstOfSwapKnockInStyle::European,
            0.78,
            1.0,
        )
        .unwrap();
        let mkt = WorstOfSwapMarket::from_flat(
            as_of,
            horizon,
            dc.clone(),
            0.04,
            &[100.0, 98.0, 98.0],
            &[0.01, 0.02, 0.02],
            &[0.22, 0.26, 0.26],
            dup_corr(rho),
        )
        .unwrap();
        sw.price_qmc(&mkt, &cfg).unwrap().swap_npv
    };
    let rho0 = 0.5;
    let h = 1e-4;
    let fd_d1 = (eval_dup_f64(rho0 + h) - eval_dup_f64(rho0 - h)) / (2.0 * h);
    let fd_d2 =
        (eval_dup_f64(rho0 + h) - 2.0 * eval_dup_f64(rho0) + eval_dup_f64(rho0 - h)) / (h * h);

    // Dual<1>
    let rho_d1 = Dual::<1>::variable(rho0, 0);
    let sw_d1 = DatedWorstOfBasketSwap::new(
        Real::from_f64(100_000.0),
        vec![Real::from_f64(100.0); 3],
        make_sched_t(&obs_dates),
        false,
        WorstOfSwapKnockInStyle::European,
        Real::from_f64(0.78),
        Real::one(),
    )
    .unwrap();
    let mkt_d1 = WorstOfSwapMarket::from_flat(
        as_of,
        horizon,
        dc.clone(),
        Real::from_f64(0.04),
        &[
            Real::from_f64(100.0),
            Real::from_f64(98.0),
            Real::from_f64(98.0),
        ],
        &[
            Real::from_f64(0.01),
            Real::from_f64(0.02),
            Real::from_f64(0.02),
        ],
        &[
            Real::from_f64(0.22),
            Real::from_f64(0.26),
            Real::from_f64(0.26),
        ],
        vec![
            vec![Real::one(), rho_d1, rho_d1],
            vec![rho_d1, Real::one(), Real::one()],
            vec![rho_d1, Real::one(), Real::one()],
        ],
    )
    .unwrap();
    let npv_d1 = sw_d1.price_qmc(&mkt_d1, &cfg).unwrap().swap_npv;
    assert_close(
        npv_d1.d[0],
        fd_d1,
        1e-5 * fd_d1.abs().max(1.0),
        "rank-2 duplicate-row PSD Dual<1> grad vs FD",
    );

    // Dual2<1>
    let rho_d2 = Dual2::<1>::variable(rho0, 0);
    let mut sched_d2 = Vec::new();
    let mut prev = as_of;
    for &obs in &obs_dates {
        let tau = dc.year_fraction(prev, obs, None, None);
        sched_d2.push(WorstOfSwapObsDate::new(
            obs,
            obs,
            tau,
            Real::from_f64(0.88),
            Real::from_f64(0.03),
            Some(Real::from_f64(1.06)),
            Real::from_f64(0.005),
        ));
        prev = obs;
    }
    let sw_d2 = DatedWorstOfBasketSwap::new(
        Real::from_f64(100_000.0),
        vec![Real::from_f64(100.0); 3],
        sched_d2,
        false,
        WorstOfSwapKnockInStyle::European,
        Real::from_f64(0.78),
        Real::one(),
    )
    .unwrap();
    let mkt_d2 = WorstOfSwapMarket::from_flat(
        as_of,
        horizon,
        dc.clone(),
        Real::from_f64(0.04),
        &[
            Real::from_f64(100.0),
            Real::from_f64(98.0),
            Real::from_f64(98.0),
        ],
        &[
            Real::from_f64(0.01),
            Real::from_f64(0.02),
            Real::from_f64(0.02),
        ],
        &[
            Real::from_f64(0.22),
            Real::from_f64(0.26),
            Real::from_f64(0.26),
        ],
        vec![
            vec![Real::one(), rho_d2, rho_d2],
            vec![rho_d2, Real::one(), Real::one()],
            vec![rho_d2, Real::one(), Real::one()],
        ],
    )
    .unwrap();
    let npv_d2 = sw_d2.price_qmc(&mkt_d2, &cfg).unwrap().swap_npv;
    assert_close(
        npv_d2.d1[0],
        fd_d1,
        1e-5 * fd_d1.abs().max(1.0),
        "rank-2 duplicate-row PSD Dual2<1> d1 vs FD",
    );
    assert_close(
        npv_d2.d2[0][0],
        fd_d2,
        5e-3 * fd_d2.abs().max(1.0),
        "rank-2 duplicate-row PSD Dual2<1> d2 vs FD",
    );

    // ArenaTape
    let guard = TapeScope::guard_with_capacity(65_536);
    let rho_tv = TapeScope::with_active(|t| t.variable(rho0));
    let mut sched_tv = Vec::new();
    let mut prev = as_of;
    for &obs in &obs_dates {
        let tau = dc.year_fraction(prev, obs, None, None);
        sched_tv.push(WorstOfSwapObsDate::new(
            obs,
            obs,
            tau,
            Real::from_f64(0.88),
            Real::from_f64(0.03),
            Some(Real::from_f64(1.06)),
            Real::from_f64(0.005),
        ));
        prev = obs;
    }
    let sw_tv = DatedWorstOfBasketSwap::new(
        Real::from_f64(100_000.0),
        vec![Real::from_f64(100.0); 3],
        sched_tv,
        false,
        WorstOfSwapKnockInStyle::European,
        Real::from_f64(0.78),
        Real::one(),
    )
    .unwrap();
    let mkt_tv = WorstOfSwapMarket::from_flat(
        as_of,
        horizon,
        dc.clone(),
        Real::from_f64(0.04),
        &[
            Real::from_f64(100.0),
            Real::from_f64(98.0),
            Real::from_f64(98.0),
        ],
        &[
            Real::from_f64(0.01),
            Real::from_f64(0.02),
            Real::from_f64(0.02),
        ],
        &[
            Real::from_f64(0.22),
            Real::from_f64(0.26),
            Real::from_f64(0.26),
        ],
        vec![
            vec![Real::one(), rho_tv, rho_tv],
            vec![rho_tv, Real::one(), Real::one()],
            vec![rho_tv, Real::one(), Real::one()],
        ],
    )
    .unwrap();
    let npv_tv = sw_tv.price_qmc(&mkt_tv, &cfg).unwrap().swap_npv;
    // Genuine kink: equicorr(3, rho) with active rho = 1.0 must still return DeterministicKink & roll back.
    let rho_kink = TapeScope::with_active(|t| t.variable(1.0));
    let len_before_kink = TapeScope::with_active(|t| t.len());
    assert_eq!(
        WorstOfSwapMarket::from_flat(
            as_of,
            horizon,
            dc.clone(),
            Real::from_f64(0.04),
            &[
                Real::from_f64(100.0),
                Real::from_f64(98.0),
                Real::from_f64(98.0),
            ],
            &[
                Real::from_f64(0.01),
                Real::from_f64(0.02),
                Real::from_f64(0.02),
            ],
            &[
                Real::from_f64(0.22),
                Real::from_f64(0.26),
                Real::from_f64(0.26),
            ],
            equicorr(3, rho_kink),
        )
        .unwrap_err(),
        WorstOfResettableFvaError::DeterministicKink
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), len_before_kink);
    let mut tape = guard.stop().unwrap();
    assert_close(
        tape.gradient_from(npv_tv).gradient(rho_tv),
        npv_d1.d[0],
        1e-9,
        "rank-2 duplicate-row PSD ArenaTape grad vs Dual<1>",
    );
    tape.clear();

    // Also verify Dual<1> rejects genuine equicorr(3, rho=1) kink.
    assert_eq!(
        WorstOfSwapMarket::from_flat(
            as_of,
            horizon,
            dc.clone(),
            Real::from_f64(0.04),
            &[
                Real::from_f64(100.0),
                Real::from_f64(98.0),
                Real::from_f64(98.0),
            ],
            &[
                Real::from_f64(0.01),
                Real::from_f64(0.02),
                Real::from_f64(0.02),
            ],
            &[
                Real::from_f64(0.22),
                Real::from_f64(0.26),
                Real::from_f64(0.26),
            ],
            equicorr(3, Dual::<1>::variable(1.0, 0)),
        )
        .unwrap_err(),
        WorstOfResettableFvaError::DeterministicKink
    );

    // 2. DatedStrikeResettableOption on ArenaTape with flat post-reset variance knots
    //    [(reset, w1), (expiry, w1)], w1 = vol^2 * t1: v12 = w1 - w1 has primal 0 and grad 0.
    let reset = as_of.add_days(150);
    let expiry = as_of.add_days(365);
    let t1 = dc.year_fraction(as_of, reset, None, None);
    let t2 = dc.year_fraction(as_of, expiry, None, None);
    let eval_flat_v12 = |vol: f64| {
        let mkt = DatedEquityMarket {
            risk_free: EquityDiscountCurve::from_log_discounts(
                as_of,
                dc.clone(),
                vec![(expiry, -0.04 * t2)],
            )
            .unwrap(),
            carry: EquityDiscountCurve::from_log_discounts(
                as_of,
                dc.clone(),
                vec![(expiry, -0.01 * t2)],
            )
            .unwrap(),
            variance: EquityVarianceCurve::new(
                as_of,
                dc.clone(),
                vec![(reset, vol * vol * t1), (expiry, vol * vol * t1)],
            )
            .unwrap(),
        };
        DatedStrikeResettableOption::new(
            OptionType::Call,
            StrikeResetDirection::MinimumStrike,
            102.0,
            0.98,
            vec![reset],
            expiry,
            expiry,
        )
        .unwrap()
        .price_analytic_single_reset(as_of, 100.0, &[], &mkt)
        .unwrap()
        .price
    };
    let vol0 = 0.24;
    let fd_v = (eval_flat_v12(vol0 + 1e-5) - eval_flat_v12(vol0 - 1e-5)) / 2e-5;

    let guard2 = TapeScope::guard();
    let vol_tv = TapeScope::with_active(|t| t.variable(vol0));
    let w1_tv = vol_tv * vol_tv * t1;
    let mkt_flat_tv = DatedEquityMarket {
        risk_free: EquityDiscountCurve::from_log_discounts(
            as_of,
            dc.clone(),
            vec![(expiry, Real::from_f64(-0.04 * t2))],
        )
        .unwrap(),
        carry: EquityDiscountCurve::from_log_discounts(
            as_of,
            dc.clone(),
            vec![(expiry, Real::from_f64(-0.01 * t2))],
        )
        .unwrap(),
        variance: EquityVarianceCurve::new(
            as_of,
            dc.clone(),
            vec![(reset, w1_tv), (expiry, w1_tv)],
        )
        .unwrap(),
    };
    let opt_tv = DatedStrikeResettableOption::new(
        OptionType::Call,
        StrikeResetDirection::MinimumStrike,
        Real::from_f64(102.0),
        Real::from_f64(0.98),
        vec![reset],
        expiry,
        expiry,
    )
    .unwrap();
    let p_ana_tv = opt_tv
        .price_analytic_single_reset(as_of, Real::from_f64(100.0), &[], &mkt_flat_tv)
        .unwrap()
        .price;
    let p_quad_tv = opt_tv
        .price_markov_quadrature(
            as_of,
            Real::from_f64(100.0),
            &[],
            &mkt_flat_tv,
            &StrikeResetGridConfig::default(),
        )
        .unwrap()
        .price;
    // Genuine variance kink (independent active w1 == w2) must still return DeterministicKink & roll back.
    let w2_indep = TapeScope::with_active(|t| t.variable(vol0 * vol0 * t1));
    let mkt_kink_tv = DatedEquityMarket {
        variance: EquityVarianceCurve::new(
            as_of,
            dc.clone(),
            vec![(reset, w1_tv), (expiry, w2_indep)],
        )
        .unwrap(),
        ..mkt_flat_tv
    };
    let len_before_vkink = TapeScope::with_active(|t| t.len());
    assert_eq!(
        opt_tv.price_analytic_single_reset(as_of, Real::from_f64(100.0), &[], &mkt_kink_tv),
        Err(WorstOfResettableFvaError::DeterministicKink)
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), len_before_vkink);
    let mut tape2 = guard2.stop().unwrap();
    assert_close(
        tape2.gradient_from(p_ana_tv).gradient(vol_tv),
        fd_v,
        1e-5 * fd_v.abs().max(1.0),
        "flat v12 = w1 - w1 analytic ArenaTape grad vs FD",
    );
    assert_close(
        tape2.gradient_from(p_quad_tv).gradient(vol_tv),
        fd_v,
        1e-4 * fd_v.abs().max(1.0),
        "flat v12 = w1 - w1 quadrature ArenaTape grad vs FD",
    );
    tape2.clear();
}

#[test]
fn fva_mid_settlement_lag_discount_and_autohedge_terminal_atm_kink() {
    // 1. DatedForwardVolatilityAgreement ForwardStraddlePriceDiff with start < settlement < expiry
    //    applies P_r(start, settlement) consistently with ForwardVolDiff (and AD wrt rate).
    let as_of = d(2025, 1, 2);
    let start = as_of.add_days(180);
    let settle_t2 = start.add_days(2);
    let settle_mid = start.add_days(60);
    let expiry = as_of.add_days(365);
    let horizon = as_of.add_days(400);
    let dc = DayCounter::Act365Fixed;
    let (r, q, spot, vol1, vol2, notional) = (0.045, 0.015, 105.0, 0.21, 0.25, 10_000.0);
    let eq_mkt = flat_equity_market(as_of, horizon, r, q, vol2);
    let fva_mkt = FvaMarket {
        as_of,
        day_counter: dc.clone(),
        spot,
        discount_curve: &eq_mkt.risk_free,
        carry_curve: &eq_mkt.carry,
        vol_input: FvaVolInput::SpotVols {
            vol_start: vol1,
            vol_expiry: vol2,
        },
    };
    for &basis in &[FvaStrikeBasis::Forward, FvaStrikeBasis::Spot] {
        let base_strad = DatedForwardVolatilityAgreement::new(
            FvaPosition::Long,
            FvaPayoffStyle::ForwardStraddlePriceDiff,
            basis,
            start,
            expiry,
            start,
            1.02,
            0.22,
            notional,
        )
        .unwrap()
        .price(&fva_mkt)
        .unwrap();
        let base_vol = DatedForwardVolatilityAgreement::new(
            FvaPosition::Long,
            FvaPayoffStyle::ForwardVolDiff,
            basis,
            start,
            expiry,
            start,
            1.02,
            0.22,
            notional,
        )
        .unwrap()
        .price(&fva_mkt)
        .unwrap();
        for &settle in &[settle_t2, settle_mid] {
            let df_lag = eq_mkt.risk_free.relative_discount(start, settle).unwrap();
            let lag_strad = DatedForwardVolatilityAgreement::new(
                FvaPosition::Long,
                FvaPayoffStyle::ForwardStraddlePriceDiff,
                basis,
                start,
                expiry,
                settle,
                1.02,
                0.22,
                notional,
            )
            .unwrap()
            .price(&fva_mkt)
            .unwrap();
            let lag_vol = DatedForwardVolatilityAgreement::new(
                FvaPosition::Long,
                FvaPayoffStyle::ForwardVolDiff,
                basis,
                start,
                expiry,
                settle,
                1.02,
                0.22,
                notional,
            )
            .unwrap()
            .price(&fva_mkt)
            .unwrap();
            assert_close(
                lag_strad.npv,
                base_strad.npv * df_lag,
                1e-10,
                "ForwardStraddlePriceDiff mid-settlement lag discount",
            );
            assert_close(
                lag_strad.fair_straddle_premium,
                base_strad.fair_straddle_premium * df_lag,
                1e-10,
                "fair_straddle_premium mid-settlement lag discount",
            );
            assert_close(
                lag_strad.npv / base_strad.npv,
                lag_vol.npv / base_vol.npv,
                1e-14,
                "ForwardStraddlePriceDiff vs ForwardVolDiff lag ratio parity",
            );
        }
    }
    // Dual<1> rate sensitivity through P_r(start, settle_mid) vs central FD.
    let eval_fva_r = |rv: f64| {
        let eq = flat_equity_market(as_of, horizon, rv, q, vol2);
        let m = FvaMarket {
            as_of,
            day_counter: dc.clone(),
            spot,
            discount_curve: &eq.risk_free,
            carry_curve: &eq.carry,
            vol_input: FvaVolInput::SpotVols {
                vol_start: vol1,
                vol_expiry: vol2,
            },
        };
        DatedForwardVolatilityAgreement::new(
            FvaPosition::Long,
            FvaPayoffStyle::ForwardStraddlePriceDiff,
            FvaStrikeBasis::Forward,
            start,
            expiry,
            settle_mid,
            1.0,
            0.22,
            notional,
        )
        .unwrap()
        .price(&m)
        .unwrap()
        .npv
    };
    let eq_r = flat_equity_market(
        as_of,
        horizon,
        Dual::<1>::variable(r, 0),
        Dual::from_value(q),
        Dual::from_value(vol2),
    );
    let m_r = FvaMarket {
        as_of,
        day_counter: dc.clone(),
        spot: Dual::from_value(spot),
        discount_curve: &eq_r.risk_free,
        carry_curve: &eq_r.carry,
        vol_input: FvaVolInput::SpotVols {
            vol_start: Dual::from_value(vol1),
            vol_expiry: Dual::from_value(vol2),
        },
    };
    let npv_r = DatedForwardVolatilityAgreement::new(
        FvaPosition::Long,
        FvaPayoffStyle::ForwardStraddlePriceDiff,
        FvaStrikeBasis::Forward,
        start,
        expiry,
        settle_mid,
        Dual::one(),
        Dual::from_value(0.22),
        Dual::from_value(notional),
    )
    .unwrap()
    .price(&m_r)
    .unwrap()
    .npv;
    let fd_r = (eval_fva_r(r + 1e-6) - eval_fva_r(r - 1e-6)) / 2e-6;
    assert_close(
        npv_r.d[0],
        fd_r,
        1e-6 * fd_r.abs().max(1.0),
        "FVA mid-settlement lag Dual<1> dNPV/dr vs FD",
    );

    // 2. AnalyticAutoDeltaHedgedOptionEngine::bs_value_delta_gamma at tau <= 1e-15:
    //    rejects moving AD spot/strike at exact ATM terminal kink, allows f64 & non-moving spot/strike.
    let eng_f64 = AnalyticAutoDeltaHedgedOptionEngine::new(
        OptionType::Call,
        AutoDeltaHedgePosition::Long,
        100.0,
        1.0,
        0.04,
        0.015,
        0.22,
    )
    .unwrap();
    let evaluate = |end| eng_f64.evaluate_path(&[(0.0, 100.0), (0.5, 104.0), (end, 100.0)], None);
    let at_expiry = evaluate(1.0).unwrap();
    for end in [1.0 - 5e-13, 1.0 + 5e-13] {
        assert_eq!(evaluate(end).unwrap(), at_expiry);
    }
    assert!(
        eng_f64
            .evaluate_path(&[(1.0, 104.0), (1.0 + 5e-13, 100.0)], None)
            .is_err()
    );

    // Moving strike at ATM terminal spot -> DeterministicKink on Dual<1>.
    let eng_k_d1 = AnalyticAutoDeltaHedgedOptionEngine::new(
        OptionType::Call,
        AutoDeltaHedgePosition::Long,
        Dual::<1>::variable(100.0, 0),
        1.0,
        Dual::from_value(0.04),
        Dual::from_value(0.015),
        Dual::from_value(0.22),
    )
    .unwrap();
    assert_eq!(
        eng_k_d1.evaluate_path(
            &[
                (0.0, Dual::from_value(100.0)),
                (0.5, Dual::from_value(104.0)),
                (1.0, Dual::from_value(100.0)),
            ],
            None,
        ),
        Err(WorstOfResettableFvaError::DeterministicKink)
    );

    // Moving rate while terminal spot == strike are constants -> succeeds smoothly.
    let eng_r_d1 = AnalyticAutoDeltaHedgedOptionEngine::new(
        OptionType::Call,
        AutoDeltaHedgePosition::Long,
        Dual::from_value(100.0),
        1.0,
        Dual::<1>::variable(0.04, 0),
        Dual::from_value(0.015),
        Dual::from_value(0.22),
    )
    .unwrap();
    assert!(
        eng_r_d1
            .evaluate_path(
                &[
                    (0.0, Dual::from_value(100.0)),
                    (0.5, Dual::from_value(104.0)),
                    (1.0, Dual::from_value(100.0)),
                ],
                None,
            )
            .is_ok()
    );

    // ArenaTape: moving terminal spot at ATM -> DeterministicKink with zero tape leak;
    // identical TapeVar spot == strike (zero gradient on spot - strike) -> succeeds without false kink.
    let guard = TapeScope::guard();
    let k_tv = TapeScope::with_active(|t| t.variable(100.0));
    let s_term_tv = TapeScope::with_active(|t| t.variable(100.0));
    let eng_tv = AnalyticAutoDeltaHedgedOptionEngine::new(
        OptionType::Put,
        AutoDeltaHedgePosition::Long,
        k_tv,
        1.0,
        TapeVar::from_f64(0.04),
        TapeVar::from_f64(0.015),
        TapeVar::from_f64(0.22),
    )
    .unwrap();
    let len0 = TapeScope::with_active(|t| t.len());
    assert_eq!(
        eng_tv.evaluate_path(
            &[
                (0.0, TapeVar::from_f64(100.0)),
                (0.5, TapeVar::from_f64(96.0)),
                (1.0, s_term_tv),
            ],
            None,
        ),
        Err(WorstOfResettableFvaError::DeterministicKink)
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), len0);
    assert!(
        eng_tv
            .evaluate_path(
                &[
                    (0.0, TapeVar::from_f64(100.0)),
                    (0.5, TapeVar::from_f64(96.0)),
                    (1.0, k_tv),
                ],
                None,
            )
            .is_ok()
    );
    let mut tape = guard.stop().unwrap();
    tape.clear();
}

#[test]
fn one_ulp_below_perfect_correlation_keeps_the_independent_sobol_shock() {
    let a = d(2025, 1, 2);
    let t = a.add_days(365);
    let c = Dual::<1>::from_value;
    let rho = 1_f64.next_down();
    let r = Dual::variable(rho, 0);
    let m = WorstOfSwapMarket::from_flat(
        a,
        t,
        DayCounter::Act365Fixed,
        c(0.),
        &[c(1.); 2],
        &[c(0.); 2],
        &[c(0.2); 2],
        vec![vec![c(1.), r], vec![r, c(1.)]],
    )
    .unwrap();
    let swap = DatedWorstOfBasketSwap::new(
        c(1.),
        vec![c(1.); 2],
        vec![WorstOfSwapObsDate::new(t, t, 1., c(1.), c(0.), None, c(0.))],
        false,
        WorstOfSwapKnockInStyle::European,
        c(10.),
        c(2.),
    )
    .unwrap();
    let num_paths = 10;
    let p = swap
        .price_qmc(
            &m,
            &WorstOfSwapMcConfig {
                num_paths,
                ..Default::default()
            },
        )
        .unwrap()
        .swap_npv;
    let mut sobol = SobolGenerator::try_new(2).unwrap();
    let sd = ((1. - rho) * (1. + rho)).sqrt();
    let (mut value, mut cega) = (0., 0.);
    for _ in 0..num_paths / 2 {
        let mut z = [0.; 2];
        sobol.try_next_normal_point(&mut z).unwrap();
        for sign in [1., -1.] {
            let (x, y) = (sign * z[0], sign * z[1]);
            let second = rho * x + sd * y;
            let asset = |z: f64| (-0.5 * 0.2 * 0.2 + 0.2 * z).exp();
            let perf = asset(x).min(asset(second));
            value += perf - 2.;
            // The first pair rounds onto a performance tie. The first minimum wins.
            if asset(second) < asset(x) {
                cega += perf * 0.2 * (x - rho * y / sd);
            }
        }
    }
    assert_close(p.val, value / num_paths as f64, 1e-14, "one-ulp price");
    assert_close(
        p.d[0] / cega * num_paths as f64,
        1.,
        1e-13,
        "one-ulp correlation derivative",
    );
    let bad = vec![vec![1., 1., 0.], vec![1., 1., 1e-8], vec![0., 1e-8, 1.]];
    assert!(matches!(
        WorstOfSwapMarket::from_flat(
            a,
            t,
            DayCounter::Act365Fixed,
            0.,
            &[1.; 3],
            &[0.; 3],
            &[0.2; 3],
            bad
        ),
        Err(WorstOfResettableFvaError::InvalidCorrelation(_))
    ));
}

#[test]
fn swap_retains_sub_ulp_trigger_moves_and_nets_cash_before_rounding_legs() {
    let a = d(2025, 1, 2);
    let t = a.add_days(365);
    let cfg = WorstOfSwapMcConfig {
        num_paths: 5,
        ..Default::default()
    };
    let market = |r| {
        let mut m = WorstOfSwapMarket::from_flat(
            a,
            t,
            DayCounter::Act365Fixed,
            r,
            &[1.],
            &[0.],
            &[0.2],
            vec![vec![1.]],
        )
        .unwrap();
        m.assets[0].variance_curve =
            EquityVarianceCurve::new(a, DayCounter::Act365Fixed, vec![(t, 0.)]).unwrap();
        m
    };
    let swap = DatedWorstOfBasketSwap::new(
        1.,
        vec![1.],
        vec![WorstOfSwapObsDate::new(t, t, 1., 1., 0.25, Some(1.), 0.)],
        false,
        WorstOfSwapKnockInStyle::Bermudan,
        1.,
        1.5,
    )
    .unwrap();
    for (r, price, call) in [(-1e-20, -0.5, 0.), (0., 0.25, 1.), (1e-20, 0.25, 1.)] {
        let p = swap.price_qmc(&market(r), &cfg).unwrap();
        assert_eq!(p.swap_npv, price);
        assert_eq!(p.autocall_probabilities, [call]);
    }
    let net = DatedWorstOfBasketSwap::new(
        1.,
        vec![1.],
        vec![
            WorstOfSwapObsDate::new(a.add_days(180), t, 1., 1., 1e30, None, 1e30),
            WorstOfSwapObsDate::new(t, t, 1., 1., 1., None, 0.),
        ],
        false,
        WorstOfSwapKnockInStyle::None,
        0.,
        0.,
    )
    .unwrap();
    let p = net.price_qmc(&market(0.), &cfg).unwrap();
    assert_eq!(p.structured_leg_npv, p.funding_leg_npv);
    assert_eq!(p.swap_npv, 1.);
}

#[test]
fn adjacent_volatility_marks_agree_with_integrated_vega_for_a_straddle_and_both_hedges() {
    let a = d(2025, 1, 2);
    let t = a.add_days(365);
    let e = t.add_days(365);
    let c = Dual::<1>::from_value;
    for (rate, vol, k) in [(0., 0.2_f64, 1.), (0., 0.2, 0.1), (1e-20, 1e-20, 1.)] {
        let m = flat_equity_market(a, e, c(rate), c(0.), c(vol));
        let x = Dual::variable(vol.next_up(), 0);
        let vega = ql_math::norm_pdf((rate - k.ln()) / vol + vol * 0.5);
        let expected = vega * (x.val - vol);
        let fva = DatedForwardVolatilityAgreement::new(
            FvaPosition::Long,
            FvaPayoffStyle::ForwardStraddlePriceDiff,
            FvaStrikeBasis::Spot,
            t,
            e,
            e,
            c(k),
            c(vol),
            c(1.),
        )
        .unwrap();
        let p = fva
            .price(&FvaMarket {
                as_of: a,
                day_counter: DayCounter::Act365Fixed,
                spot: c(1.),
                discount_curve: &m.risk_free,
                carry_curve: &m.carry,
                vol_input: FvaVolInput::SpotVols {
                    vol_start: x,
                    vol_expiry: x,
                },
            })
            .unwrap();
        assert_close(p.npv.val / (2. * expected), 1., 1e-12, "straddle change");
        assert_close(p.npv.d[0] / (2. * vega), 1., 1e-12, "straddle vega");
        for kind in [OptionType::Call, OptionType::Put] {
            let engine = AnalyticAutoDeltaHedgedOptionEngine::new(
                kind,
                AutoDeltaHedgePosition::Long,
                c(k),
                1.,
                c(rate),
                c(0.),
                c(vol),
            )
            .unwrap();
            let price = engine.expected_discounted_pnl(c(1.), x).unwrap();
            assert_close(price.val / expected, 1., 1e-12, "hedge change");
            assert_close(price.d[0] / vega, 1., 1e-12, "hedge vega");
        }
    }
}

#[test]
fn reset_tiny_carry_low_variance_and_narrow_terminal_transition() {
    use StrikeResetDirection::{MaximumStrike, MinimumStrike};
    let a = d(2025, 1, 2);
    let t = a.add_days(365);
    let e = t.add_days(365);
    let h = e.add_days(365);
    let cfg = StrikeResetGridConfig::default();
    for (kind, sign, good, bad) in [
        (OptionType::Call, 1., MinimumStrike, MaximumStrike),
        (OptionType::Put, -1., MaximumStrike, MinimumStrike),
    ] {
        let r = sign * 1e-20;
        let m = flat_equity_market(a, e, r, 0., 0.);
        for (dir, expected) in [(good, 2e-20), (bad, 1e-20)] {
            let b = DatedStrikeResettableOption::new(kind, dir, 1., 1., vec![t], e, e).unwrap();
            for p in [
                b.price_analytic_single_reset(a, 1., &[], &m).unwrap(),
                b.price_markov_quadrature(a, 1., &[], &m, &cfg).unwrap(),
            ] {
                assert_close(p.price / expected, 1., 1e-14, "deterministic reset");
            }
            assert_close(
                b.price(t, 1., &[], &m, &cfg).unwrap().price / 1e-20,
                1.,
                1e-14,
                "seasoned reset",
            );
        }
        let b = DatedStrikeResettableOption::new(kind, good, 1., 1., vec![t, e], h, h).unwrap();
        let sigma = 1e-20;
        let m = flat_equity_market(a, h, 0., 0., sigma);
        // Spitzer's identity for the maximum of a three-step Gaussian walk.
        let limit = (1. + 1. / 2_f64.sqrt() + 1. / 3_f64.sqrt()) * ql_math::norm_pdf(0.);
        assert_close(
            b.price(a, 1., &[], &m, &cfg).unwrap().price / sigma,
            limit,
            2e-7,
            "two-reset limit",
        );
    }
    let b =
        DatedStrikeResettableOption::new(OptionType::Call, MaximumStrike, 0.95, 0.8, vec![t], e, h)
            .unwrap();
    let mut m = flat_equity_market(a, h, 0., 0., 0.2);
    m.variance = EquityVarianceCurve::new(
        a,
        DayCounter::Act365Fixed,
        vec![(t, 0.04), (e, 0.04 + 1e-8)],
    )
    .unwrap();
    let analytic = b.price_analytic_single_reset(a, 1., &[], &m).unwrap().price;
    let grid = b
        .price_markov_quadrature(a, 1., &[], &m, &cfg)
        .unwrap()
        .price;
    assert_close(grid, analytic, 2e-13, "sharp terminal exercise");
}

#[test]
fn hedge_constant_spot_finances_both_option_and_delta() {
    let sigma = 1e-20;
    for rate in [-sigma, sigma] {
        for kind in [OptionType::Call, OptionType::Put] {
            let engine = AnalyticAutoDeltaHedgedOptionEngine::new(
                kind,
                AutoDeltaHedgePosition::Long,
                1.,
                1.,
                rate,
                0.,
                sigma,
            )
            .unwrap();
            let p = engine.evaluate_path(&[(0., 1.), (1., 1.)], None).unwrap();
            // The one-step delta hedge cancels the leading intrinsic part
            // of either premium, leaving -sigma phi(rate/sigma).
            for cash in [p.terminal_pnl, p.steps[1].step_pnl] {
                assert_close(
                    cash / sigma,
                    -ql_math::norm_pdf(1.),
                    1e-14,
                    "financed hedge",
                );
            }
        }
    }
}

#[test]
fn forward_vol_adjustment_survives_equal_rounded_marks() {
    let a = d(2025, 1, 2);
    let t = a.add_days(365);
    let e = t.add_days(365);
    let c = Dual::<1>::from_value;
    let m = flat_equity_market(a, e, c(0.), c(0.), c(0.2));
    let xi = Dual::variable(1e-10, 0);
    let trade = DatedForwardVolatilityAgreement::new(
        FvaPosition::Long,
        FvaPayoffStyle::ForwardVolDiff,
        FvaStrikeBasis::Forward,
        t,
        e,
        e,
        c(1.),
        c(0.2),
        c(1.),
    )
    .unwrap()
    .with_convexity_vol_of_vol(xi)
    .unwrap();
    let p = trade
        .price(&FvaMarket {
            as_of: a,
            day_counter: DayCounter::Act365Fixed,
            spot: c(1.),
            discount_curve: &m.risk_free,
            carry_curve: &m.carry,
            vol_input: FvaVolInput::SpotVols {
                vol_start: c(0.2),
                vol_expiry: c(0.2),
            },
        })
        .unwrap();
    assert_eq!(p.fair_forward_vol.val, trade.strike_vol.val);
    assert_close(
        p.npv.val / (-0.2 * xi.val * xi.val / 8.),
        1.,
        1e-13,
        "adjustment",
    );
    assert_close(
        p.npv.d[0] / (-0.2 * xi.val / 4.),
        1.,
        1e-13,
        "vol-of-vol risk",
    );
}
