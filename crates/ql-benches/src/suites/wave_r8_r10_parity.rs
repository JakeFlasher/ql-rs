//! Extended statistical timing and hard numerical-parity benchmark suites covering
//! multi-curve SOFR quote-Hessian IFT, Markov-functional / Andreasen–Huge / Dodgson–Kainth
//! inflation, cross-asset CAM AMC exposure cubes, Savine DSL lowering, and multi-curve
//! portfolio DAG incremental risk.
//!
//! Exposed with the full extended parity catalog via [`extended_parity_suite_registry`]
//! and [`run_extended_parity_suites`], separate from the frozen 210-suite
//! [`crate::benchmark_suite_registry`].

use std::hint::black_box;
use std::sync::Arc;

use crate::harness::{
    BenchConfig, ComparisonRow, def_ordered_forwarders, patch_row_parity, run_comparison_ordered,
    zero_sample_row,
};
use ql_ad::{Dual, Dual2, Real};
use ql_curves::{
    DiscountCurve, DiscountedIrsMultiHelper, FixingPolicy, FlatForwardCurve,
    GlobalBootstrapOptions, IndexFixings, IrsSwapInstrument, MultiCurveHelper, MultiCurveSystem,
    OisSwapInstrument, RateIndex, SingleCurveMultiAdapter, SwapValuationDates, TodayFixing,
    YieldTermStructure, ZeroCurve,
};
use ql_inflation::{
    AnalyticDkCpiCapFloorEngine, CpiForwardBase, CpiInterpolation, CpiOptionBase, CpiRatioStrike,
    DatedCpiOption, DatedCpiOptionTerms, DatedForwardCpiCapFloor, DatedForwardCpiCapFloorTerms,
    DatedMultiplicativeSeasonality, DkCpiCalibrationInstrument, DkCpiMarketQuote, DkNominalParam,
    DodgsonKainthModel, DodgsonKainthParams, MonthlyCpiHistory, MonthlyCpiIndex,
    MonthlyZeroExtrapolation, MonthlyZeroInflationCurve, MonthlyZeroTerms, cpi_month_offset,
};
use ql_instruments::{
    DatedOvernightFuture, DatedOvernightFutureRateHelper, IborCoupon, IndexMarket,
    OvernightFutureConvexity, SofrFutureTenor, SwapType,
};
use ql_math::{PhiloxRng, probabilist_gauss_hermite};
use ql_models::{
    AndreasenHugeCalibration, AndreasenHugeConfig, AndreasenHugeQuote, CrossAssetModel,
    CrossAssetStepPropagator, FxBsComponent, IrLgm1fParametrization,
};
use ql_portfolio::{
    DslScenarioSpec, MultiCurveGroupSpec, MultiCurveInstrument, MultiCurveMarketSnapshot,
    MultiCurvePortfolioDag, MultiCurveTrade, XccyLegKind as DagXccyLegKind, XccyLegSpec,
};
use ql_rates::{
    DatedCapFloor, DatedCapFloorStrike, DatedCapFloorlet, DatedMarkovFunctional,
    Gaussian1dCapFloorEngine, MfModelSettings, MfPayoffExtrapolation, MfSmilePretreatment,
    MfSmileSource,
};
use ql_scripting::{
    AssetDomainSpec, HistoricalFixings, ScriptDomainEnv, ScriptLoweringConfig, compile_dsl_fuzzy,
    evaluate_dsl_generic, fold_constant_conditions, lower_to_compiled_multi_asset,
    parse_script_dsl,
};
use ql_time::{
    BitsetCalendar, BusinessDayConvention, Date, DateGenerationRule, DayCounter, Frequency, Period,
    ScheduleBuilder,
};
use ql_xva::{
    BermudanSettlement, BilateralFundingSpec, CamAmcBasisKind, CamAmcBermudanSwaption,
    CamAmcCubeConfig, CamConstNotionalXccyFixedFloat, CamFxForward, CamMarketData, CamNettingTrade,
    CamPathGenerator, CamVanillaSwap, CrossAssetAmcCubeEngine, CsaTerms, NpvCube,
    XccyLegKind as CamXccyLegKind, XvaCloseOutConvention, compute_bilateral_xva,
};

fn ymd(y: i32, m: u8, d: u8) -> Date {
    Date::from_ymd(y, m, d).expect("valid calendar date")
}

// ============================================================================
// Suite 1: Multi-Curve SOFR Future + OIS + IRS Quote Hessian IFT
// ============================================================================

struct SofrHessianFixture {
    as_of: Date,
    dc: DayCounter,
    fixings: Arc<IndexFixings>,
    policy: FixingPolicy,
    futures: Vec<(DatedOvernightFuture, OvernightFutureConvexity<f64>)>,
    ois_ends: Vec<Date>,
    irs_ends: Vec<Date>,
    quotes: Vec<f64>,
    options: GlobalBootstrapOptions,
}

impl SofrHessianFixture {
    fn new(wide: bool) -> Self {
        let as_of = ymd(2026, 2, 2);
        let dc = DayCounter::Act365Fixed;
        let sofr = Arc::new(RateIndex::sofr());
        let fixings = Arc::new(IndexFixings::empty(&sofr));
        let policy = FixingPolicy::default();
        let hw_conv = OvernightFutureConvexity::HullWhite {
            mean_reversion: 0.05,
            sigma: 0.0090,
        };
        let mut futures = vec![
            (
                DatedOvernightFuture::sofr(2026, 3, SofrFutureTenor::Monthly).unwrap(),
                hw_conv,
            ),
            (
                DatedOvernightFuture::sofr(2026, 6, SofrFutureTenor::Quarterly).unwrap(),
                hw_conv,
            ),
            (
                DatedOvernightFuture::sofr(2026, 9, SofrFutureTenor::Quarterly).unwrap(),
                OvernightFutureConvexity::Constant(0.0002),
            ),
        ];
        let mut quotes = vec![95.65, 95.50, 95.35];
        if wide {
            futures.push((
                DatedOvernightFuture::sofr(2026, 12, SofrFutureTenor::Quarterly).unwrap(),
                hw_conv,
            ));
            quotes.push(95.25);
        }

        let ois_ends = vec![
            as_of.add_period(Period::Years(1), false),
            as_of.add_period(Period::Years(2), false),
        ];
        quotes.extend_from_slice(&[0.0448, 0.0432]);

        let mut irs_ends = vec![
            as_of.add_period(Period::Years(1), false),
            as_of.add_period(Period::Years(2), false),
        ];
        quotes.extend_from_slice(&[0.0472, 0.0456]);
        if wide {
            irs_ends.push(as_of.add_period(Period::Years(3), false));
            quotes.push(0.0449);
        }

        let options = GlobalBootstrapOptions {
            accuracy: 1e-14,
            ..GlobalBootstrapOptions::default()
        };

        Self {
            as_of,
            dc,
            fixings,
            policy,
            futures,
            ois_ends,
            irs_ends,
            quotes,
            options,
        }
    }

    fn build_system(&self, q: &[f64]) -> MultiCurveSystem {
        let mut helpers: Vec<Box<dyn MultiCurveHelper>> = Vec::with_capacity(q.len());
        let mut idx = 0;

        for (fut, conv) in &self.futures {
            let h = DatedOvernightFutureRateHelper::try_new(
                fut.clone(),
                self.as_of,
                Arc::clone(&self.fixings),
                self.policy,
                TodayFixing::Forecast,
                self.dc.clone(),
                q[idx],
                *conv,
            )
            .expect("valid SOFR future helper");
            if idx % 2 == 0 {
                helpers.push(Box::new(h.with_curve_index(0)));
            } else {
                helpers.push(Box::new(SingleCurveMultiAdapter::from_owned(0, h)));
            }
            idx += 1;
        }

        for &end in &self.ois_ends {
            helpers.push(Box::new(SingleCurveMultiAdapter::from_owned(
                0,
                OisSwapInstrument {
                    start: self.as_of,
                    end,
                    fixed_rate: q[idx],
                    frequency: Frequency::Annual,
                    day_counter: self.dc.clone(),
                },
            )));
            idx += 1;
        }

        for &end in &self.irs_ends {
            helpers.push(Box::new(DiscountedIrsMultiHelper::new(
                1,
                0,
                IrsSwapInstrument {
                    start: self.as_of,
                    end,
                    fixed_rate: q[idx],
                    frequency: Frequency::Semiannual,
                    day_counter: self.dc.clone(),
                },
            )));
            idx += 1;
        }

        debug_assert_eq!(idx, q.len());
        MultiCurveSystem::from_helpers_with_options(self.as_of, 2, &helpers, &self.options)
            .expect("SOFR multi-curve bootstrap succeeds")
    }

    fn fd_step(&self, quote_idx: usize) -> f64 {
        if quote_idx < self.futures.len() {
            1e-2 // 1bp in price-point space (~95.5)
        } else {
            1e-4 // 1bp in decimal rate space (~0.045)
        }
    }
}

fn sofr_portfolio_pv<T: Real>(c0: &DiscountCurve<T>, c1: &DiscountCurve<T>) -> T {
    let d0_a = c0.discount_factor(0.45);
    let d0_b = c0.discount_factor(1.35);
    let d1_a = c1.discount_factor(0.85);
    let d1_b = c1.discount_factor(1.75);
    let u0 = d0_a - T::from_f64(0.980);
    let u1 = d1_b - T::from_f64(0.922);
    T::from_f64(0.35) * d0_a
        + T::from_f64(0.45) * d1_a
        + T::from_f64(0.30) * d0_b
        + T::from_f64(0.25) * d1_b
        + T::from_f64(0.40) * d0_a * d1_b
        + T::from_f64(0.30) * u0 * u1
        + T::from_f64(0.20) * (d0_b - d1_a) * (d0_b - d1_a)
}

#[derive(Default, Clone)]
struct QuoteRiskOutput {
    npv: f64,
    delta: Vec<f64>,
    gamma: Vec<Vec<f64>>,
}

impl QuoteRiskOutput {
    fn summary(&self) -> f64 {
        let mut acc = self.npv;
        for (i, &d) in self.delta.iter().enumerate() {
            let wi = 1.0 + 0.05 * (i as f64);
            acc += wi * d;
            for (j, &g) in self.gamma[i].iter().enumerate() {
                let wij = 0.05 * (1.0 + 0.02 * ((i + j) as f64));
                acc += wij * g;
            }
        }
        acc
    }
}

pub fn benchmark_multicurve_sofr_future_quote_hessian_ift_ordered(
    scale: usize,
    reversed: bool,
) -> ComparisonRow {
    let id = "r8r10_01_multicurve_sofr_future_quote_hessian_ift";
    let desc = "MultiCurveSystem + DatedOvernightFutureRateHelper quote Hessian: O(Q^2) full FD re-bootstraps vs 1-solve equilibrated IFT + Dual2<2> row-jet";
    let tol = 1e-7;
    let cfg = BenchConfig::one_per_sample(1, 5);
    if cfg.samples == 0 {
        return zero_sample_row(id, desc, tol);
    }

    let fx = SofrHessianFixture::new(scale >= 5);
    let q_len = fx.quotes.len();
    let mut fd = QuoteRiskOutput::default();
    let mut ad = QuoteRiskOutput::default();

    let mut row = run_comparison_ordered(
        id,
        desc,
        cfg,
        tol,
        reversed,
        || {
            let q0 = black_box(fx.quotes.as_slice());
            let eval_pv = |qv: &[f64]| -> f64 {
                let sys = fx.build_system(qv);
                sofr_portfolio_pv(&sys.curves[0], &sys.curves[1])
            };

            let npv = eval_pv(q0);
            let mut q_buf = q0.to_vec();
            let mut delta = vec![0.0_f64; q_len];
            let mut gamma = vec![vec![0.0_f64; q_len]; q_len];

            for i in 0..q_len {
                let hi = fx.fd_step(i);
                let orig = q_buf[i];
                q_buf[i] = orig + hi;
                let fp = eval_pv(&q_buf);
                q_buf[i] = orig - hi;
                let fm = eval_pv(&q_buf);
                q_buf[i] = orig;

                delta[i] = (fp - fm) / (2.0 * hi);
                gamma[i][i] = (fp - 2.0 * npv + fm) / (hi * hi);
            }

            for i in 0..q_len {
                let hi = fx.fd_step(i);
                let orig_i = q_buf[i];
                for j in (i + 1)..q_len {
                    let hj = fx.fd_step(j);
                    let orig_j = q_buf[j];

                    q_buf[i] = orig_i + hi;
                    q_buf[j] = orig_j + hj;
                    let fpp = eval_pv(&q_buf);

                    q_buf[i] = orig_i + hi;
                    q_buf[j] = orig_j - hj;
                    let fpm = eval_pv(&q_buf);

                    q_buf[i] = orig_i - hi;
                    q_buf[j] = orig_j + hj;
                    let fmp = eval_pv(&q_buf);

                    q_buf[i] = orig_i - hi;
                    q_buf[j] = orig_j - hj;
                    let fmm = eval_pv(&q_buf);

                    q_buf[i] = orig_i;
                    q_buf[j] = orig_j;

                    let hij = (fpp - fpm - fmp + fmm) / (4.0 * hi * hj);
                    gamma[i][j] = hij;
                    gamma[j][i] = hij;
                }
            }

            let out = QuoteRiskOutput { npv, delta, gamma };
            let summary = out.summary();
            fd = out;
            summary
        },
        || {
            let q0 = black_box(fx.quotes.as_slice());
            let sys = fx.build_system(q0);
            let t0 = sys.curves[0].times.clone();
            let t1 = sys.curves[1].times.clone();
            let k0 = t0.len();
            let as_of = fx.as_of;
            let (npv, delta, gamma_mat) = sys
                .try_value_par_dv01_and_gamma(|params| {
                    let c0 = DiscountCurve::new(as_of, t0.clone(), params[..k0].to_vec());
                    let c1 = DiscountCurve::new(as_of, t1.clone(), params[k0..].to_vec());
                    sofr_portfolio_pv(&c0, &c1)
                })
                .expect("IFT + Dual2<2> quote Hessian succeeds");

            let gamma: Vec<Vec<f64>> = (0..q_len)
                .map(|i| (0..q_len).map(|j| gamma_mat[(i, j)]).collect())
                .collect();
            let out = QuoteRiskOutput { npv, delta, gamma };
            let summary = out.summary();
            ad = out;
            summary
        },
    );

    let mut max_diff = (fd.npv - ad.npv).abs();
    assert!(
        max_diff < 1e-12,
        "Suite 1 NPV mismatch: fd={:.15e}, ad={:.15e}, diff={max_diff:.3e}",
        fd.npv,
        ad.npv
    );
    for i in 0..q_len {
        let d_err = (fd.delta[i] - ad.delta[i]).abs();
        assert!(
            d_err < tol,
            "Suite 1 Delta[{i}] mismatch: fd={:.12e}, ad={:.12e}, err={d_err:.3e}",
            fd.delta[i],
            ad.delta[i]
        );
        max_diff = max_diff.max(d_err);
        for j in 0..q_len {
            let g_err = (fd.gamma[i][j] - ad.gamma[i][j]).abs();
            assert!(
                g_err < tol,
                "Suite 1 Cross-Gamma[({i},{j})] mismatch: fd={:.12e}, ad={:.12e}, err={g_err:.3e}",
                fd.gamma[i][j],
                ad.gamma[i][j]
            );
            max_diff = max_diff.max(g_err);
        }
    }

    patch_row_parity(&mut row, max_diff);
    row
}

// ============================================================================
// Suite 2: DatedMarkovFunctional + AndreasenHugeCalibration + DodgsonKainth
// ============================================================================

struct MfAhDkFixture {
    // Markov Functional
    mf_ref: Date,
    mf_dc: DayCounter,
    mf_ibor: Arc<RateIndex>,
    mf_fixings: IndexFixings,
    mf_expiries: Vec<Date>,
    mf_step_dates: Vec<Date>,
    mf_settings: MfModelSettings,
    mf_sched_dates: Vec<Date>,
    mf_params: [f64; 3], // [r_flat, black_vol, step_vol]

    // Andreasen-Huge
    ah_iv: ql_models::AndreasenHugeImpliedVolSurface,
    ah_lv: ql_models::AndreasenHugeLocalVolSurface,
    ah_queries: Vec<(f64, f64)>,

    // Dodgson-Kainth inflation
    dk_as_of: Date,
    dk_dc: DayCounter,
    dk_idx: MonthlyCpiIndex,
    dk_history: MonthlyCpiHistory,
    dk_seasonality: DatedMultiplicativeSeasonality,
    dk_base_month: Date,
    dk_knot_dates: Vec<Date>,
    dk_base_rates: [f64; 7],
    dk_cal_specs: Vec<(Date, Date, f64, bool, f64, f64)>,
    dk_params: [f64; 7], // [quote_bump, z_shift, r_nom, kappa_i, kappa_n, sigma_n, rho_ni]
}

impl MfAhDkFixture {
    fn new(wide: bool) -> Self {
        let mf_ref = ymd(2024, 6, 14);
        let mf_dc = DayCounter::Act365Fixed;
        let mf_ibor = Arc::new(
            RateIndex::ibor(
                "CleanIbor6M",
                Period::Months(6),
                Arc::new(BitsetCalendar::null_calendar()),
                0,
                BusinessDayConvention::Unadjusted,
                false,
                DayCounter::Act365Fixed,
            )
            .unwrap(),
        );
        let mf_fixings = IndexFixings::empty(&mf_ibor);
        let mf_expiries = if wide {
            vec![
                ymd(2024, 12, 14),
                ymd(2025, 6, 14),
                ymd(2025, 12, 14),
                ymd(2026, 6, 14),
            ]
        } else {
            vec![ymd(2024, 12, 14), ymd(2025, 6, 14)]
        };
        let mf_step_dates = if wide {
            vec![ymd(2024, 12, 14), ymd(2025, 6, 14)]
        } else {
            vec![ymd(2024, 12, 14)]
        };
        let mf_settings = MfModelSettings::default()
            .with_y_grid_points(if wide { 16 } else { 12 })
            .with_y_std_devs(7.0)
            .with_gauss_hermite_points(if wide { 32 } else { 24 })
            .with_market_rate_accuracy(1e-12)
            .with_smile_pretreatment(MfSmilePretreatment::None)
            .with_payoff_extrapolation(MfPayoffExtrapolation::Cubic);
        let cap_end = if wide {
            ymd(2026, 12, 14)
        } else {
            ymd(2025, 12, 14)
        };
        let cal = Arc::new(BitsetCalendar::null_calendar());
        let mf_sched_dates =
            ScheduleBuilder::new(ymd(2024, 12, 14), cap_end, Period::Months(6), cal)
                .convention(BusinessDayConvention::Unadjusted)
                .termination_convention(BusinessDayConvention::Unadjusted)
                .rule(DateGenerationRule::Forward)
                .build()
                .dates()
                .to_vec();
        let mf_params = [0.030, 0.22, 0.012];

        // Andreasen-Huge local/implied vol calibration
        let ah_today = ymd(2025, 1, 6);
        let ah_dc = DayCounter::Act365Fixed;
        let r_curve = FlatForwardCurve::with_day_counter(ah_today, 0.035, ah_dc.clone());
        let q_curve = FlatForwardCurve::with_day_counter(ah_today, 0.015, ah_dc.clone());
        let spot = 100.0;
        let expiries: &[f64] = if wide {
            &[0.25, 0.50, 1.00, 1.50]
        } else {
            &[0.25, 0.75]
        };
        let strikes: &[f64] = if wide {
            &[75.0, 85.0, 95.0, 100.0, 105.0, 115.0, 125.0]
        } else {
            &[80.0, 92.0, 100.0, 108.0, 120.0]
        };
        let mut ah_quotes = Vec::with_capacity(expiries.len() * strikes.len());
        for &t in expiries {
            let fwd = spot * q_curve.discount_factor(t) / r_curve.discount_factor(t);
            for &k in strikes {
                let m = (k / fwd).ln() / t.sqrt();
                let vol = 0.24 - 0.035 * m + 0.012 * m * m + 0.01 * t;
                ah_quotes.push(AndreasenHugeQuote::from_timed_vol(t, k, vol));
            }
        }
        let ah_cal = AndreasenHugeCalibration::calibrate_with_curves(
            &ah_quotes,
            spot,
            &r_curve,
            &q_curve,
            ah_dc,
            AndreasenHugeConfig::default(),
        )
        .expect("Andreasen-Huge calibration succeeds");
        let (ah_iv, ah_lv) = ah_cal.into_surfaces();
        let ah_queries: Vec<(f64, f64)> = if wide {
            let q_t = [0.35, 0.65, 0.90, 1.25];
            let q_k = [86.0, 93.0, 98.0, 103.0, 109.0, 116.0];
            q_t.into_iter()
                .flat_map(|t| q_k.into_iter().map(move |k| (t, k)))
                .collect()
        } else {
            vec![
                (0.35, 90.0),
                (0.35, 102.0),
                (0.55, 95.0),
                (0.55, 106.0),
                (0.65, 98.0),
                (0.65, 110.0),
            ]
        };

        // Dodgson-Kainth CPI inflation calibration fixture
        let dk_as_of = ymd(2024, 6, 1);
        let dk_dc = DayCounter::Act365Fixed;
        let dk_idx = MonthlyCpiIndex::eu_hicpxt();
        let dk_base_month = ymd(2024, 4, 1);
        let base_cpi = 125.0;
        let mut hist_rows = Vec::new();
        for m_off in -24..=0 {
            let m_date = cpi_month_offset(dk_base_month, m_off).unwrap();
            let lvl = base_cpi * (1.022_f64).powf(f64::from(m_off) / 12.0);
            hist_rows.push((m_date, lvl));
        }
        let dk_history = MonthlyCpiHistory::try_new(&dk_idx, hist_rows).unwrap();
        let dk_knot_dates = vec![
            dk_base_month,
            ymd(2025, 4, 1),
            ymd(2026, 4, 1),
            ymd(2027, 4, 1),
            ymd(2029, 4, 1),
            ymd(2034, 4, 1),
            ymd(2039, 4, 1),
        ];
        let dk_base_rates = [0.021, 0.0215, 0.0225, 0.0232, 0.0240, 0.0248, 0.0252];
        let raw_season = [
            0.996, 0.998, 1.001, 1.003, 1.004, 1.002, 0.999, 0.998, 1.001, 1.002, 0.999, 0.997,
        ];
        let dk_seasonality =
            DatedMultiplicativeSeasonality::from_unnormalized(dk_base_month, raw_season).unwrap();

        let ref_terms = MonthlyZeroTerms {
            reference_date: dk_as_of,
            base_month: dk_base_month,
            base_cpi,
            clock: dk_dc.clone(),
            seasonality: None,
            extrapolation: MonthlyZeroExtrapolation::Flat,
        };
        let ref_zc = MonthlyZeroInflationCurve::new(
            ref_terms,
            dk_knot_dates.clone(),
            dk_base_rates.to_vec(),
        )
        .unwrap();
        let ref_disc = FlatForwardCurve::with_day_counter(dk_as_of, 0.032, dk_dc.clone());
        let ref_model = DodgsonKainthModel::new(DodgsonKainthParams {
            reference_date: dk_as_of,
            clock: dk_dc.clone(),
            nominal: DkNominalParam::hull_white_constant(0.010, 0.03),
            step_dates: if wide {
                vec![ymd(2025, 6, 1), ymd(2027, 6, 1), ymd(2030, 6, 1)]
            } else {
                vec![ymd(2025, 6, 1), ymd(2027, 6, 1)]
            },
            alphas_i: if wide {
                vec![0.012, 0.014, 0.016, 0.018]
            } else {
                vec![0.012, 0.015, 0.018]
            },
            kappa_i: 0.04,
            rho_nominal_inflation: -0.35,
        })
        .unwrap();
        let ref_eng = AnalyticDkCpiCapFloorEngine::new(&ref_model);
        let dates = SwapValuationDates::at(dk_as_of);

        let raw_specs: Vec<(Date, Date, f64, bool, f64)> = if wide {
            vec![
                (ymd(2025, 6, 1), ymd(2025, 6, 10), 0.021, true, 1.0),
                (ymd(2027, 6, 1), ymd(2027, 6, 12), 0.024, false, 0.8),
                (ymd(2030, 6, 1), ymd(2030, 6, 15), 0.025, true, 1.2),
                (ymd(2034, 6, 1), ymd(2034, 6, 15), 0.023, false, 0.9),
            ]
        } else {
            vec![
                (ymd(2025, 6, 1), ymd(2025, 6, 10), 0.021, true, 1.0),
                (ymd(2027, 6, 1), ymd(2027, 6, 12), 0.024, false, 0.8),
                (ymd(2030, 6, 1), ymd(2030, 6, 15), 0.025, true, 1.2),
            ]
        };

        let dk_cal_specs = raw_specs
            .into_iter()
            .map(|(mat, pay, k, is_cap, w)| {
                let opt = DatedCpiOption::new(
                    dk_idx.clone(),
                    DatedCpiOptionTerms {
                        start: dk_as_of,
                        maturity: mat,
                        payment: pay,
                        accrual_clock: dk_dc.clone(),
                        lag_months: 2,
                        interpolation: CpiInterpolation::Flat,
                        base: CpiOptionBase::KnownStart,
                        annual_strike: k,
                        notional: 10.0,
                        is_cap,
                    },
                )
                .unwrap();
                let pv0 = ref_eng
                    .price_cpi_option(
                        &opt,
                        dk_as_of,
                        &dk_history,
                        &ref_zc,
                        Some(&dk_seasonality),
                        &ref_disc,
                        &dk_dc,
                        dates,
                    )
                    .unwrap()
                    .npv;
                (mat, pay, k, is_cap, pv0, w)
            })
            .collect();

        let dk_params = [0.0, 0.0, 0.032, 0.04, 0.03, 0.010, -0.35];

        Self {
            mf_ref,
            mf_dc,
            mf_ibor,
            mf_fixings,
            mf_expiries,
            mf_step_dates,
            mf_settings,
            mf_sched_dates,
            mf_params,
            ah_iv,
            ah_lv,
            ah_queries,
            dk_as_of,
            dk_dc,
            dk_idx,
            dk_history,
            dk_seasonality,
            dk_base_month,
            dk_knot_dates,
            dk_base_rates,
            dk_cal_specs,
            dk_params,
        }
    }

    fn eval_mf<T: Real>(&self, p: [T; 3]) -> T {
        let curve = FlatForwardCurve::new(self.mf_ref, p[0]);
        let slices: Vec<_> = self
            .mf_expiries
            .iter()
            .map(|&e| (e, MfSmileSource::flat_black(p[1])))
            .collect();
        let vols: Vec<T> = (0..=self.mf_step_dates.len())
            .map(|k| p[2] + T::from_f64(0.001 * k as f64))
            .collect();
        let mf = DatedMarkovFunctional::from_caplet_smiles(
            &curve,
            self.mf_dc.clone(),
            T::from_f64(0.025),
            self.mf_step_dates.clone(),
            vols,
            &slices,
            &self.mf_ibor,
            self.mf_settings.clone(),
        )
        .expect("Markov Functional calibration succeeds");

        let coupons: Vec<_> = self
            .mf_sched_dates
            .windows(2)
            .map(|w| DatedCapFloorlet {
                coupon: IborCoupon::resolve(
                    Arc::clone(&self.mf_ibor),
                    w[0],
                    w[1],
                    w[1],
                    DayCounter::Act365Fixed,
                    None,
                    Default::default(),
                )
                .unwrap(),
                notional: 10.0,
                gearing: T::one(),
                spread: T::zero(),
                strikes: DatedCapFloorStrike::Cap(T::from_f64(0.032)),
                timing: None,
            })
            .collect();
        let cap = DatedCapFloor::new(coupons).unwrap();
        let market = IndexMarket {
            as_of: self.mf_ref,
            history: &self.mf_fixings,
            policy: FixingPolicy::default(),
            forward: &curve,
            curve_clock: &self.mf_dc,
        };
        let eng = Gaussian1dCapFloorEngine::default();
        eng.price(
            &cap,
            &mf,
            &market,
            &curve,
            &self.mf_dc,
            SwapValuationDates::at(self.mf_ref),
        )
        .unwrap()
        .npv
    }

    fn eval_dk<T: Real>(&self, p: [T; 7]) -> T {
        let rates: Vec<T> = self
            .dk_base_rates
            .iter()
            .map(|&r| T::from_f64(r) + p[1])
            .collect();
        let zc = MonthlyZeroInflationCurve::new(
            MonthlyZeroTerms {
                reference_date: self.dk_as_of,
                base_month: self.dk_base_month,
                base_cpi: 125.0,
                clock: self.dk_dc.clone(),
                seasonality: None,
                extrapolation: MonthlyZeroExtrapolation::Flat,
            },
            self.dk_knot_dates.clone(),
            rates,
        )
        .unwrap();
        let disc = FlatForwardCurve::with_day_counter(self.dk_as_of, p[2], self.dk_dc.clone());
        let dates = SwapValuationDates::at(self.dk_as_of);

        let instruments: Vec<DkCpiCalibrationInstrument<T>> = self
            .dk_cal_specs
            .iter()
            .map(|&(mat, pay, k, is_cap, pv0, w)| {
                let opt = DatedCpiOption::new(
                    self.dk_idx.clone(),
                    DatedCpiOptionTerms {
                        start: self.dk_as_of,
                        maturity: mat,
                        payment: pay,
                        accrual_clock: self.dk_dc.clone(),
                        lag_months: 2,
                        interpolation: CpiInterpolation::Flat,
                        base: CpiOptionBase::KnownStart,
                        annual_strike: T::from_f64(k),
                        notional: T::from_f64(10.0),
                        is_cap,
                    },
                )
                .unwrap();
                DkCpiCalibrationInstrument {
                    option: opt,
                    quote: DkCpiMarketQuote::Premium(T::from_f64(pv0) + p[0] * w),
                }
            })
            .collect();

        let model = DodgsonKainthModel::calibrate_cpi_capfloors(
            self.dk_as_of,
            self.dk_dc.clone(),
            DkNominalParam::hull_white_constant(p[5], p[4]),
            p[3],
            p[6],
            &instruments,
            &self.dk_history,
            &zc,
            Some(&self.dk_seasonality),
            &disc,
            &self.dk_dc,
            dates,
        )
        .expect("Dodgson-Kainth calibration succeeds");

        let eng = AnalyticDkCpiCapFloorEngine::new(&model);
        let fwd_opt = DatedForwardCpiCapFloor::new(
            self.dk_idx.clone(),
            DatedForwardCpiCapFloorTerms {
                start: ymd(2026, 6, 1),
                maturity: ymd(2029, 6, 1),
                payment: ymd(2029, 9, 1),
                accrual_clock: self.dk_dc.clone(),
                lag_months: 2,
                interpolation: CpiInterpolation::Flat,
                base: CpiForwardBase::ObservedStart,
                strike: CpiRatioStrike::AnnualRate(T::from_f64(0.023)),
                notional: T::from_f64(10.0),
                is_cap: true,
            },
        )
        .unwrap();
        let spot_opt = DatedCpiOption::new(
            self.dk_idx.clone(),
            DatedCpiOptionTerms {
                start: self.dk_as_of,
                maturity: ymd(2028, 6, 1),
                payment: ymd(2028, 6, 15),
                accrual_clock: self.dk_dc.clone(),
                lag_months: 2,
                interpolation: CpiInterpolation::Flat,
                base: CpiOptionBase::KnownStart,
                annual_strike: T::from_f64(0.022),
                notional: T::from_f64(10.0),
                is_cap: false,
            },
        )
        .unwrap();

        let fwd_pv = eng
            .price_forward_cpi_option(
                &fwd_opt,
                self.dk_as_of,
                &self.dk_history,
                &zc,
                Some(&self.dk_seasonality),
                &disc,
                &self.dk_dc,
                dates,
            )
            .unwrap()
            .npv;
        let spot_pv = eng
            .price_cpi_option(
                &spot_opt,
                self.dk_as_of,
                &self.dk_history,
                &zc,
                Some(&self.dk_seasonality),
                &disc,
                &self.dk_dc,
                dates,
            )
            .unwrap()
            .npv;
        fwd_pv + spot_pv
    }
}

pub fn benchmark_markov_functional_andreasen_huge_dk_inflation_ordered(
    scale: usize,
    reversed: bool,
) -> ComparisonRow {
    let id = "r8r10_02_markov_functional_andreasen_huge_dk_inflation";
    let desc = "DatedMarkovFunctional + AndreasenHugeCalibration + DodgsonKainth CPI: numerical FD bumps vs analytical Dual/Dual2 IFT sensitivities";
    let tol = 1e-5;
    let cfg = BenchConfig::one_per_sample(1, 5);
    if cfg.samples == 0 {
        return zero_sample_row(id, desc, tol);
    }

    let fx = MfAhDkFixture::new(scale >= 5);
    let mut fd = Vec::<f64>::new();
    let mut ad = Vec::<f64>::new();

    let pack_summary = |v: &[f64]| -> f64 {
        let inv_n = 1.0 / (v.len().max(1) as f64);
        v.iter()
            .enumerate()
            .map(|(i, &x)| x * (1.0 + 0.03 * ((i % 11) as f64)) * inv_n)
            .sum()
    };

    let mut row = run_comparison_ordered(
        id,
        desc,
        cfg,
        tol,
        reversed,
        || {
            let mf_p = black_box(fx.mf_params);
            let dk_p = black_box(fx.dk_params);
            let mut comps = Vec::with_capacity(4 + 8 * fx.ah_queries.len() + 8);

            // 1. DatedMarkovFunctional central FD across 3 parameters
            let mf0 = fx.eval_mf(mf_p);
            comps.push(mf0);
            let h_mf = 1e-6;
            for i in 0..3 {
                let mut pp = mf_p;
                let mut pm = mf_p;
                pp[i] += h_mf;
                pm[i] -= h_mf;
                let g = (fx.eval_mf(pp) - fx.eval_mf(pm)) / (2.0 * h_mf);
                comps.push(g);
            }

            // 2. AndreasenHugeCalibration central FD strike sensitivities
            let h_k = 1e-3;
            for &(t, k) in &fx.ah_queries {
                let p0 = fx.ah_iv.option_price(t, k, true).unwrap();
                let pp = fx.ah_iv.option_price(t, k + h_k, true).unwrap();
                let pm = fx.ah_iv.option_price(t, k - h_k, true).unwrap();
                let dp = (pp - pm) / (2.0 * h_k);
                let d2p = (pp - 2.0 * p0 + pm) / (h_k * h_k);

                let iv0 = fx.ah_iv.implied_vol(t, k).unwrap();
                let ivp = fx.ah_iv.implied_vol(t, k + h_k).unwrap();
                let ivm = fx.ah_iv.implied_vol(t, k - h_k).unwrap();
                let div = (ivp - ivm) / (2.0 * h_k);
                let d2iv = (ivp - 2.0 * iv0 + ivm) / (h_k * h_k);

                let lv0 = fx.ah_lv.local_vol_at(t, k).unwrap();
                let lvp = fx.ah_lv.local_vol_at(t, k + h_k).unwrap();
                let lvm = fx.ah_lv.local_vol_at(t, k - h_k).unwrap();
                let dlv = (lvp - lvm) / (2.0 * h_k);

                comps.extend_from_slice(&[p0, dp, d2p, iv0, div, d2iv, lv0, dlv]);
            }

            // 3. DodgsonKainthModel + AnalyticDkCpiCapFloorEngine central FD across 7 parameters
            let dk0 = fx.eval_dk(dk_p);
            comps.push(dk0);
            let h_dk = 2e-5;
            for i in 0..7 {
                let mut pp = dk_p;
                let mut pm = dk_p;
                pp[i] += h_dk;
                pm[i] -= h_dk;
                let g = (fx.eval_dk(pp) - fx.eval_dk(pm)) / (2.0 * h_dk);
                comps.push(g);
            }

            let summary = pack_summary(&comps);
            fd = comps;
            summary
        },
        || {
            let mf_p = black_box(fx.mf_params);
            let dk_p = black_box(fx.dk_params);
            let mut comps = Vec::with_capacity(4 + 8 * fx.ah_queries.len() + 8);

            // 1. DatedMarkovFunctional single-pass Dual<3> AD
            let mf_in: [Dual<3>; 3] = std::array::from_fn(|i| Dual::variable(mf_p[i], i));
            let mf_ad = fx.eval_mf(mf_in);
            comps.push(mf_ad.val);
            comps.extend_from_slice(&mf_ad.d);

            // 2. AndreasenHugeCalibration single-pass Dual2<1> / Dual<1> AD + Black IFT
            for &(t, k) in &fx.ah_queries {
                let k2 = Dual2::<1>::variable(k, 0);
                let p_jet = fx.ah_iv.try_option_price_ad(t, k2, true).unwrap();
                let iv_jet = fx.ah_iv.try_implied_vol_ad(t, k2).unwrap();
                let lv_d = fx
                    .ah_lv
                    .try_local_vol_ad(t, Dual::<1>::variable(k, 0))
                    .unwrap();
                comps.extend_from_slice(&[
                    p_jet.val,
                    p_jet.d1[0],
                    p_jet.d2[0][0],
                    iv_jet.val,
                    iv_jet.d1[0],
                    iv_jet.d2[0][0],
                    lv_d.val,
                    lv_d.d[0],
                ]);
            }

            // 3. DodgsonKainthModel + AnalyticDkCpiCapFloorEngine single-pass Dual<7> IFT
            let dk_in: [Dual<7>; 7] = std::array::from_fn(|i| Dual::variable(dk_p[i], i));
            let dk_ad = fx.eval_dk(dk_in);
            comps.push(dk_ad.val);
            comps.extend_from_slice(&dk_ad.d);

            let summary = pack_summary(&comps);
            ad = comps;
            summary
        },
    );

    assert_eq!(fd.len(), ad.len());
    // Verify positive Breeden-Litzenberger density on every Andreasen-Huge query
    for q in 0..fx.ah_queries.len() {
        let d2p = ad[4 + 8 * q + 2];
        assert!(d2p > 0.0, "AH Breeden-Litzenberger density must be > 0");
    }
    let mut max_rel_diff = 0.0_f64;
    for (idx, (&b, &s)) in fd.iter().zip(&ad).enumerate() {
        let scale_denom = b.abs().max(s.abs()).max(1.0);
        let rel = (b - s).abs() / scale_denom;
        assert!(
            rel <= tol,
            "Suite 2 component[{idx}] parity failed: fd={b:.10e}, ad={s:.10e}, rel={rel:.3e}"
        );
        max_rel_diff = max_rel_diff.max(rel);
    }

    patch_row_parity(&mut row, max_rel_diff);
    row
}

// ============================================================================
// Suite 3: Cross-Asset CAM + 2-Pass Chebyshev AMC Exposure Cube & Bilateral XVA
// ============================================================================

struct CamAmcCubeFixture {
    dom_curve: ZeroCurve<f64>,
    for_curve: FlatForwardCurve<f64>,
    cam: CrossAssetModel<f64>,
    swap: CamVanillaSwap<f64>,
    fx_fwd: CamFxForward<f64>,
    xccy: CamConstNotionalXccyFixedFloat<f64>,
    berm: CamAmcBermudanSwaption<f64>,
    trades: Vec<CamNettingTrade<f64>>,
    grid: Vec<f64>,
    ois_dfs: Vec<f64>,
    cpty_surv: Vec<f64>,
    own_surv: Vec<f64>,
    csa: CsaTerms<f64>,
    funding_spec: BilateralFundingSpec<f64>,
    n_paths: usize,
    n_train: usize,
    val_seed: u64,
    train_seed: u64,
}

impl CamAmcCubeFixture {
    fn new(wide: bool) -> Self {
        let ref_date = ymd(2025, 1, 2);
        let dom_curve = ZeroCurve::new(
            ref_date,
            vec![0.5, 1.0, 2.0, 3.0, 4.0, 5.0],
            vec![0.030, 0.032, 0.035, 0.037, 0.039, 0.040],
        );
        let for_curve = FlatForwardCurve::new(ref_date, 0.026);
        let ir0 = IrLgm1fParametrization::from_hull_white_constant(0.06, 0.011).unwrap();
        let ir1 = IrLgm1fParametrization::from_hull_white_constant(0.045, 0.0095).unwrap();
        let fx1 = FxBsComponent::constant(1.10, 0.13).unwrap();
        let corr = vec![
            vec![1.0, 0.40, -0.20],
            vec![0.40, 1.0, 0.15],
            vec![-0.20, 0.15, 1.0],
        ];
        let cam = CrossAssetModel::try_ir_fx(vec![ir0, ir1], vec![fx1], corr).unwrap();

        let swap = CamVanillaSwap {
            ccy_idx: 0,
            notional: 100.0,
            fixed_rate: 0.036,
            start_time: 0.0,
            payment_times: vec![1.0, 2.0, 3.0, 4.0, 5.0],
            accruals: vec![1.0; 5],
            is_payer: true,
        };
        let fx_fwd = CamFxForward::from_strike(1, 80.0, 1.14, 4.0, true);
        let xccy = CamConstNotionalXccyFixedFloat {
            foreign_ccy_idx: 1,
            domestic_notional: 110.0,
            foreign_notional: 100.0,
            start_time: 0.0,
            payment_times: vec![1.0, 2.0, 3.0, 4.0, 5.0],
            accruals: vec![1.0; 5],
            domestic_leg: CamXccyLegKind::Floating { spread: 0.0015 },
            foreign_leg: CamXccyLegKind::Fixed { rate: 0.0265 },
            receive_foreign_leg: true,
            exchange_initial_notional: true,
            exchange_final_notional: true,
        };
        let berm = CamAmcBermudanSwaption {
            ccy_idx: 0,
            notional: 100.0,
            fixed_rate: 0.038,
            exercise_times: vec![1.0, 2.0, 3.0],
            swap_start_times: None,
            payment_times: vec![2.0, 3.0, 4.0],
            accruals: vec![1.0; 3],
            is_payer: true,
            settlement: BermudanSettlement::Physical,
            exercise_half_width: 0.0,
        };
        let trades = vec![
            CamNettingTrade::VanillaSwap(swap.clone()),
            CamNettingTrade::FxForward(fx_fwd.clone()),
            CamNettingTrade::ConstNotionalXccy(xccy.clone()),
            CamNettingTrade::AmcBermudanSwaption(berm.clone()),
        ];

        let grid = vec![0.0, 0.5, 1.0, 2.0, 3.0, 4.0, 5.0];
        let ois_dfs: Vec<f64> = grid.iter().map(|&t| dom_curve.discount_factor(t)).collect();
        let cpty_surv: Vec<f64> = grid.iter().map(|&t| (-0.022 * t).exp()).collect();
        let own_surv: Vec<f64> = grid.iter().map(|&t| (-0.012 * t).exp()).collect();
        let csa = CsaTerms {
            collateral: 0.0,
            threshold: 2.0,
        };
        let funding_spec = BilateralFundingSpec {
            lgd_counterparty: 0.60,
            lgd_own: 0.60,
            funding_borrow_spread: 0.010,
            funding_lend_spread: 0.004,
            collateral_pay_spread: 0.001,
            collateral_rec_spread: 0.001,
            close_out: XvaCloseOutConvention::RiskFree,
        };

        let (n_paths, n_train) = if wide { (2_048, 2_048) } else { (512, 512) };

        Self {
            dom_curve,
            for_curve,
            cam,
            swap,
            fx_fwd,
            xccy,
            berm,
            trades,
            grid,
            ois_dfs,
            cpty_surv,
            own_surv,
            csa,
            funding_spec,
            n_paths,
            n_train,
            val_seed: 20261,
            train_seed: 20262,
        }
    }

    fn eval_swap_uncached(
        &self,
        swap: &CamVanillaSwap<f64>,
        t_m: f64,
        z0: f64,
        z_reset: Option<f64>,
    ) -> f64 {
        const TOL: f64 = 1e-12;
        let t_last = *swap.payment_times.last().unwrap();
        if t_m >= t_last - TOL {
            return 0.0;
        }
        let first_idx = swap
            .payment_times
            .iter()
            .position(|&tp| tp > t_m + TOL)
            .unwrap();
        let s_first = if first_idx == 0 {
            swap.start_time
        } else {
            swap.payment_times[first_idx - 1]
        };
        let t_first = swap.payment_times[first_idx];
        let ir = &self.cam.ir[swap.ccy_idx];
        let curve: &dyn YieldTermStructure<f64> = if swap.ccy_idx == 0 {
            &self.dom_curve
        } else {
            &self.for_curve
        };

        let p_last = ir.discount_bond(&curve, t_m, t_last, z0);
        let head = if s_first >= t_m - TOL {
            ir.discount_bond(&curve, t_m, s_first.max(t_m), z0)
        } else {
            let zr = z_reset.unwrap_or(z0);
            let p_reset = ir.discount_bond(&curve, s_first, t_first, zr);
            ir.discount_bond(&curve, t_m, t_first, z0) / p_reset
        };
        let float_pv = head - p_last;
        let mut fixed_pv = 0.0;
        for (&tp, &tau) in swap.payment_times.iter().zip(&swap.accruals) {
            if tp > t_m + TOL {
                fixed_pv += tau * ir.discount_bond(&curve, t_m, tp, z0);
            }
        }
        fixed_pv *= swap.fixed_rate;
        swap.notional
            * if swap.is_payer {
                float_pv - fixed_pv
            } else {
                fixed_pv - float_pv
            }
    }

    fn eval_xccy_uncached(
        &self,
        t_m: f64,
        z0: f64,
        zf: f64,
        s_fx: f64,
        z0_reset: Option<f64>,
    ) -> f64 {
        const TOL: f64 = 1e-12;
        let t_last = *self.xccy.payment_times.last().unwrap();
        if t_m >= t_last - TOL {
            return 0.0;
        }
        let first_idx = self
            .xccy
            .payment_times
            .iter()
            .position(|&tp| tp > t_m + TOL)
            .unwrap();
        let s_first = if first_idx == 0 {
            self.xccy.start_time
        } else {
            self.xccy.payment_times[first_idx - 1]
        };
        let t_first = self.xccy.payment_times[first_idx];

        let ir0 = &self.cam.ir[0];
        let ir1 = &self.cam.ir[1];
        let p0_last = ir0.discount_bond(&self.dom_curve, t_m, t_last, z0);
        let head0 = if s_first >= t_m - TOL {
            ir0.discount_bond(&self.dom_curve, t_m, s_first.max(t_m), z0)
        } else {
            let zr = z0_reset.unwrap_or(z0);
            let p_reset = ir0.discount_bond(&self.dom_curve, s_first, t_first, zr);
            ir0.discount_bond(&self.dom_curve, t_m, t_first, z0) / p_reset
        };
        let mut dom_unit = head0 - p0_last;
        if let CamXccyLegKind::Floating { spread } = self.xccy.domestic_leg {
            let mut sp = 0.0;
            for j in first_idx..self.xccy.payment_times.len() {
                sp += self.xccy.accruals[j]
                    * ir0.discount_bond(&self.dom_curve, t_m, self.xccy.payment_times[j], z0);
            }
            dom_unit += spread * sp;
        }
        if self.xccy.exchange_final_notional {
            dom_unit += p0_last;
        }
        let dom_pv = self.xccy.domestic_notional * dom_unit;

        let mut for_unit = 0.0;
        if let CamXccyLegKind::Fixed { rate } = self.xccy.foreign_leg {
            for (&tp, &tau) in self.xccy.payment_times.iter().zip(&self.xccy.accruals) {
                if tp > t_m + TOL {
                    for_unit += tau * ir1.discount_bond(&self.for_curve, t_m, tp, zf);
                }
            }
            for_unit *= rate;
        }
        if self.xccy.exchange_final_notional {
            for_unit += ir1.discount_bond(&self.for_curve, t_m, t_last, zf);
        }
        let for_pv = self.xccy.foreign_notional * for_unit;
        let diff = s_fx * for_pv - dom_pv;
        if self.xccy.receive_foreign_leg {
            diff
        } else {
            -diff
        }
    }

    fn bermudan_deflated_intrinsic(&self, t_ex: f64, z: f64) -> f64 {
        let ir0 = &self.cam.ir[0];
        let mut fixed = 0.0;
        let mut last_t = None;
        for (&tp, &tau) in self.berm.payment_times.iter().zip(&self.berm.accruals) {
            if tp > t_ex + 1e-12 {
                fixed +=
                    self.berm.fixed_rate * tau * ir0.discount_bond(&self.dom_curve, t_ex, tp, z);
                last_t = Some(tp);
            }
        }
        let Some(t_last) = last_t else {
            return 0.0;
        };
        let floating = 1.0 - ir0.discount_bond(&self.dom_curve, t_ex, t_last, z);
        let raw = self.berm.notional
            * if self.berm.is_payer {
                floating - fixed
            } else {
                fixed - floating
            };
        raw / ir0.numeraire(&self.dom_curve, t_ex, z)
    }

    /// Naive nested local LGM1F Gauss-Hermite grid valuation rooted at `(t_m, z_now)`
    /// over strictly future exercise dates `t_ex > t_m`.
    fn nested_grid_bermudan_continuation_deflated(
        &self,
        t_m: f64,
        z_now: f64,
        gh_nodes: &[f64],
        gh_weights: &[f64],
        n_local_grid: usize,
    ) -> f64 {
        let rem_ex: Vec<f64> = self
            .berm
            .exercise_times
            .iter()
            .copied()
            .filter(|&te| te > t_m + 1e-12)
            .collect();
        if rem_ex.is_empty() {
            return 0.0;
        }
        let ir0 = &self.cam.ir[0];
        let z_m_zeta = ir0.zeta(t_m);
        if rem_ex.len() == 1 {
            let t_next = rem_ex[0];
            let step_sd = (ir0.zeta(t_next) - z_m_zeta).max(0.0).sqrt();
            return gh_nodes
                .iter()
                .zip(gh_weights)
                .map(|(&xi, &w)| {
                    w * self
                        .bermudan_deflated_intrinsic(t_next, z_now + step_sd * xi)
                        .max(0.0)
                })
                .sum();
        }

        let z_span_sigma = 5.5_f64;
        let grids: Vec<Vec<f64>> = rem_ex
            .iter()
            .map(|&te| {
                let sd = (ir0.zeta(te) - z_m_zeta).max(1e-12).sqrt();
                (0..n_local_grid)
                    .map(|i| {
                        let frac = -1.0 + 2.0 * (i as f64) / ((n_local_grid - 1) as f64);
                        z_now + frac * z_span_sigma * sd
                    })
                    .collect()
            })
            .collect();

        let interp = |xs: &[f64], ys: &[f64], x: f64| -> f64 {
            if x <= xs[0] {
                return ys[0];
            }
            let last = xs.len() - 1;
            if x >= xs[last] {
                return ys[last];
            }
            let pos = xs.partition_point(|&g| g < x).clamp(1, last);
            let w = (x - xs[pos - 1]) / (xs[pos] - xs[pos - 1]);
            ys[pos - 1] * (1.0 - w) + ys[pos] * w
        };

        let last_idx = rem_ex.len() - 1;
        let t_last = rem_ex[last_idx];
        let mut vals: Vec<f64> = grids[last_idx]
            .iter()
            .map(|&z| self.bermudan_deflated_intrinsic(t_last, z).max(0.0))
            .collect();

        for j in (0..last_idx).rev() {
            let t_curr = rem_ex[j];
            let t_next = rem_ex[j + 1];
            let step_sd = (ir0.zeta(t_next) - ir0.zeta(t_curr)).max(0.0).sqrt();
            let mut next_vals = Vec::with_capacity(n_local_grid);
            for &z in &grids[j] {
                let cont: f64 = gh_nodes
                    .iter()
                    .zip(gh_weights)
                    .map(|(&xi, &w)| w * interp(&grids[j + 1], &vals, z + step_sd * xi))
                    .sum();
                let intr = self.bermudan_deflated_intrinsic(t_curr, z);
                next_vals.push(cont.max(intr));
            }
            vals = next_vals;
        }

        let step_sd0 = (ir0.zeta(rem_ex[0]) - z_m_zeta).max(0.0).sqrt();
        gh_nodes
            .iter()
            .zip(gh_weights)
            .map(|(&xi, &w)| w * interp(&grids[0], &vals, z_now + step_sd0 * xi))
            .sum()
    }
}

#[derive(Default, Clone)]
struct CamCubeBenchOutput {
    berm_t0: f64,
    berm_t0_exact: f64,
    berm_t0_se: f64,
    cva: f64,
    dva: f64,
    fca: f64,
    fba: f64,
    colva: f64,
    total_xva: f64,
    linear_cube_slice_sum: f64,
}

impl CamCubeBenchOutput {
    fn summary(&self) -> f64 {
        self.berm_t0 + self.cva + self.dva + self.fca + self.fba + self.colva + self.total_xva
    }
}

pub fn benchmark_cross_asset_cam_amc_exposure_cube_ordered(
    scale: usize,
    reversed: bool,
) -> ComparisonRow {
    let id = "r8r10_03_cross_asset_cam_amc_exposure_cube";
    let desc = "CrossAssetAmcCubeEngine (CrossAssetStepPropagator + 2-pass Chebyshev AMC + bilateral XVA): naive path-by-path + nested GH grid vs AMC NpvCube";
    // Tolerance covers stochastic Chebyshev regression residual vs nested exact GH grid (~0.02 on notional 100)
    let tol = 0.08;
    let cfg = BenchConfig::one_per_sample(1, 5);
    if cfg.samples == 0 {
        return zero_sample_row(id, desc, tol);
    }

    let fx = CamAmcCubeFixture::new(scale >= 5);
    let gh = probabilist_gauss_hermite(15).expect("valid Gauss-Hermite rule");
    let gh_nodes = gh.nodes().to_vec();
    let gh_weights = gh.weights().to_vec();

    let mut base = CamCubeBenchOutput::default();
    let mut sota = CamCubeBenchOutput::default();

    let mut row = run_comparison_ordered(
        id,
        desc,
        cfg,
        tol,
        reversed,
        || {
            let market = CamMarketData::from_ir_curves(vec![&fx.dom_curve, &fx.for_curve]);
            let prop =
                CrossAssetStepPropagator::new(&fx.cam, &market, &fx.grid).expect("step propagator");
            let d = fx.cam.state_dim();
            let nt = fx.grid.len();
            let np = fx.n_paths;
            let n_steps = prop.num_steps();
            let max_rank = prop
                .steps()
                .iter()
                .map(|s| s.active_rank)
                .max()
                .unwrap_or(0);
            let blocks_per_step = max_rank.div_ceil(4).max(1);
            let rng = PhiloxRng::new(black_box(fx.val_seed));
            let x0 = fx.cam.initial_state();

            let mut states = vec![0.0_f64; nt * np * d];
            for p in 0..np {
                states[p * d..(p + 1) * d].copy_from_slice(&x0);
            }

            let mut z_plus = vec![0.0_f64; max_rank];
            let mut z_minus = vec![0.0_f64; max_rank];
            let mut curr_p = vec![0.0_f64; d];
            let mut curr_m = vec![0.0_f64; d];
            let mut next_p = vec![0.0_f64; d];
            let mut next_m = vec![0.0_f64; d];

            for pair in 0..np.div_ceil(2) {
                let p_plus = 2 * pair;
                let p_minus = p_plus + 1;
                let has_minus = p_minus < np;
                curr_p.copy_from_slice(&x0);
                if has_minus {
                    curr_m.copy_from_slice(&x0);
                }
                for k in 0..n_steps {
                    let step = prop.step(k);
                    let rank = step.active_rank;
                    for block in 0..rank.div_ceil(4) {
                        let key = (k * blocks_per_step + block) as u32;
                        let draw = rng.normal4(pair as u64, key);
                        for (lane, &g) in draw.iter().enumerate() {
                            let r = block * 4 + lane;
                            if r < rank {
                                z_plus[r] = g;
                                z_minus[r] = -g;
                            }
                        }
                    }
                    step.advance(&curr_p, &z_plus[..rank], &mut next_p);
                    let off_p = ((k + 1) * np + p_plus) * d;
                    states[off_p..off_p + d].copy_from_slice(&next_p);
                    std::mem::swap(&mut curr_p, &mut next_p);
                    if has_minus {
                        step.advance(&curr_m, &z_minus[..rank], &mut next_m);
                        let off_m = ((k + 1) * np + p_minus) * d;
                        states[off_m..off_m + d].copy_from_slice(&next_m);
                        std::mem::swap(&mut curr_m, &mut next_m);
                    }
                }
            }

            let z0_idx = fx.cam.ir_state_idx(0);
            let z1_idx = fx.cam.ir_state_idx(1);
            let fx_idx = fx.cam.fx_state_idx(0);
            let berm_t0 =
                fx.nested_grid_bermudan_continuation_deflated(0.0, 0.0, &gh_nodes, &gh_weights, 41);

            let berm_swaps: Vec<CamVanillaSwap<f64>> = fx
                .berm
                .exercise_times
                .iter()
                .map(|&t_ex| {
                    let rem_pay: Vec<f64> = fx
                        .berm
                        .payment_times
                        .iter()
                        .copied()
                        .filter(|&tp| tp > t_ex + 1e-12)
                        .collect();
                    CamVanillaSwap {
                        ccy_idx: 0,
                        notional: fx.berm.notional,
                        fixed_rate: fx.berm.fixed_rate,
                        start_time: t_ex,
                        payment_times: rem_pay.clone(),
                        accruals: vec![1.0; rem_pay.len()],
                        is_payer: fx.berm.is_payer,
                    }
                })
                .collect();

            let mut cube = NpvCube::<f64>::try_new(1, fx.grid.clone(), np).unwrap();
            let mut linear_sum = 0.0_f64;
            let mut berm_stopped_sum = 0.0_f64;

            // Naive path-by-path uncached valuation + nested GH grid Bermudan continuation
            for p in 0..np {
                let mut exercised_at: Option<usize> = None;
                for (m, &t_m) in fx.grid.iter().enumerate() {
                    let st = &states[(m * np + p) * d..(m * np + p + 1) * d];
                    let z0 = st[z0_idx];
                    let z1 = st[z1_idx];
                    let s_fx = st[fx_idx].exp();
                    let z0_reset = if (t_m - 0.5).abs() < 1e-12 {
                        Some(states[(p) * d + z0_idx])
                    } else {
                        None
                    };

                    // Linear trades evaluated path-by-path uncached
                    let swap_v = fx.eval_swap_uncached(&fx.swap, t_m, z0, z0_reset);
                    let fx_v = if t_m >= fx.fx_fwd.maturity - 1e-12 {
                        0.0
                    } else {
                        let p0 =
                            fx.cam.ir[0].discount_bond(&fx.dom_curve, t_m, fx.fx_fwd.maturity, z0);
                        let pf =
                            fx.cam.ir[1].discount_bond(&fx.for_curve, t_m, fx.fx_fwd.maturity, z1);
                        fx.fx_fwd.foreign_notional * s_fx * pf - fx.fx_fwd.domestic_notional * p0
                    };
                    let xccy_v = fx.eval_xccy_uncached(t_m, z0, z1, s_fx, z0_reset);
                    let lin = swap_v + fx_v + xccy_v;
                    linear_sum += lin;

                    // Bermudan trade via nested local LGM1F Gauss-Hermite grid valuation
                    let berm_v = if t_m <= 1e-12 {
                        berm_t0
                    } else {
                        if let Some(ex_j) = fx
                            .berm
                            .exercise_times
                            .iter()
                            .position(|&te| (te - t_m).abs() < 1e-12)
                            && exercised_at.is_none()
                        {
                            let intr = fx.bermudan_deflated_intrinsic(t_m, z0);
                            let cont = fx.nested_grid_bermudan_continuation_deflated(
                                t_m,
                                z0,
                                &gh_nodes,
                                &gh_weights,
                                21,
                            );
                            if intr > 0.0 && intr >= cont {
                                exercised_at = Some(ex_j);
                                berm_stopped_sum += intr;
                            }
                        }

                        if let Some(ex_j) = exercised_at {
                            fx.eval_swap_uncached(&berm_swaps[ex_j], t_m, z0, None)
                        } else if t_m < *fx.berm.exercise_times.last().unwrap() - 1e-12 {
                            let cont = fx.nested_grid_bermudan_continuation_deflated(
                                t_m,
                                z0,
                                &gh_nodes,
                                &gh_weights,
                                21,
                            );
                            let n0 = fx.cam.ir[0].numeraire(&fx.dom_curve, t_m, z0);
                            n0 * cont.max(0.0)
                        } else {
                            0.0
                        }
                    };

                    cube.time_slice_mut(0, m)[p] = lin + berm_v;
                }
            }
            let berm_t0_paths = berm_stopped_sum / (np as f64);

            let xva = compute_bilateral_xva(
                &cube,
                Some(&fx.csa),
                &fx.ois_dfs,
                &fx.cpty_surv,
                &fx.own_surv,
                &fx.funding_spec,
            );
            let out = CamCubeBenchOutput {
                berm_t0: berm_t0_paths,
                berm_t0_exact: berm_t0,
                berm_t0_se: 0.0,
                cva: xva.cva,
                dva: xva.dva,
                fca: xva.fca,
                fba: xva.fba,
                colva: xva.colva,
                total_xva: xva.total_xva,
                linear_cube_slice_sum: linear_sum / (np as f64),
            };
            let summary = out.summary();
            base = out;
            summary
        },
        || {
            let market = CamMarketData::from_ir_curves(vec![&fx.dom_curve, &fx.for_curve]);
            let cfg = CamAmcCubeConfig::default()
                .with_paths(fx.n_paths, fx.n_train)
                .with_seeds(black_box(fx.val_seed), fx.train_seed)
                .with_path_generator(CamPathGenerator::PhiloxAntithetic)
                .with_regression(CamAmcBasisKind::Chebyshev, 3, 1e-8);
            let engine = CrossAssetAmcCubeEngine::new(cfg);
            let cube_out = engine
                .simulate_single_netting_set(&fx.cam, &market, &fx.trades, &fx.grid)
                .expect("CAM AMC cube simulation succeeds");
            let xva = compute_bilateral_xva(
                &cube_out.cube,
                Some(&fx.csa),
                &fx.ois_dfs,
                &fx.cpty_surv,
                &fx.own_surv,
                &fx.funding_spec,
            );
            let out = CamCubeBenchOutput {
                berm_t0: cube_out.t0_trade_values[0][3],
                berm_t0_exact: 0.0,
                berm_t0_se: cube_out.t0_trade_mc_std_errors[0][3],
                cva: xva.cva,
                dva: xva.dva,
                fca: xva.fca,
                fba: xva.fba,
                colva: xva.colva,
                total_xva: xva.total_xva,
                linear_cube_slice_sum: 0.0,
            };
            let summary = out.summary();
            sota = out;
            summary
        },
    );

    // Hard verification of exact linear multi-currency sub-cube parity (< 1e-10)
    let market = CamMarketData::from_ir_curves(vec![&fx.dom_curve, &fx.for_curve]);
    let lin_out = CrossAssetAmcCubeEngine::new(
        CamAmcCubeConfig::default()
            .with_paths(fx.n_paths, fx.n_train)
            .with_seeds(fx.val_seed, fx.train_seed)
            .with_path_generator(CamPathGenerator::PhiloxAntithetic),
    )
    .simulate_single_netting_set(&fx.cam, &market, &fx.trades[..3], &fx.grid)
    .expect("linear multi-currency cube");
    let lin_sota_sum: f64 = lin_out.cube.data.iter().sum::<f64>() / (fx.n_paths as f64);

    let lin_diff = (base.linear_cube_slice_sum - lin_sota_sum).abs();
    assert!(
        lin_diff < 1e-10,
        "Suite 3 linear multi-currency cube parity failed: base={:.12e}, sota={:.12e}, diff={lin_diff:.3e}",
        base.linear_cube_slice_sum,
        lin_sota_sum
    );
    assert!(
        sota.berm_t0_se.is_finite() && sota.berm_t0_se >= 0.0,
        "Suite 3 AMC invalid Bermudan standard error: {}",
        sota.berm_t0_se
    );
    assert!(
        (sota.berm_t0 - base.berm_t0_exact).abs()
            <= (3.0 * sota.berm_t0_se).max(0.02 * base.berm_t0_exact.abs().max(1.0)),
        "Suite 3 AMC Bermudan t0 ({:.4}) deviates from exact LGM1F reference ({:.4}), se={:.4}",
        sota.berm_t0,
        base.berm_t0_exact,
        sota.berm_t0_se
    );

    let berm_rel = (base.berm_t0 - sota.berm_t0).abs() / base.berm_t0.abs().max(1.0);
    let cva_rel = (base.cva - sota.cva).abs() / base.cva.abs().max(1.0);
    let dva_rel = (base.dva - sota.dva).abs() / base.dva.abs().max(1.0);
    let fca_rel = (base.fca - sota.fca).abs() / base.fca.abs().max(1.0);
    let fba_rel = (base.fba - sota.fba).abs() / base.fba.abs().max(1.0);
    let colva_rel = (base.colva - sota.colva).abs() / base.colva.abs().max(1.0);
    let xva_rel = (base.total_xva - sota.total_xva).abs() / base.total_xva.abs().max(1.0);
    let max_rel = berm_rel
        .max(cva_rel)
        .max(dva_rel)
        .max(fca_rel)
        .max(fba_rel)
        .max(colva_rel)
        .max(xva_rel);
    assert!(
        max_rel <= tol,
        "Suite 3 AMC vs nested-grid XVA parity failed: max_rel={max_rel:.4e} (berm={berm_rel:.4e}, cva={cva_rel:.4e}, dva={dva_rel:.4e}, fca={fca_rel:.4e}, fba={fba_rel:.4e}, colva={colva_rel:.4e}, total={xva_rel:.4e})"
    );

    patch_row_parity(&mut row, max_rel);
    row
}

// ============================================================================
// Suite 4: Savine DSL Fuzzy Domain Folding + SSA F64x8 SIMD + Reverse AAD
// ============================================================================

const PHOENIX_DSL_SRC: &str = r#"
    var mem = 0.0;
    var bonus = 0.0;

    event 0.25 {
        if (spot(0) >= 35.0 and spot(1) >= 35.0) {
            bonus = bonus + 0.002 * (spot(0) + spot(1) - 180.0);
        } else {
            bonus = bonus + 999.0;
        }
        if (min(spot(0), spot(1)) <= 25.0) {
            pay(500.0, 0.25);
        } else {
            if (min(spot(0), spot(1)) >= 88.0) {
                pay(2.5 + mem, 0.25);
                mem = 0.0;
            } else {
                mem = mem + 2.5;
            }
        }
        autocall(min(spot(0), spot(1)), 108.0, 6.0, 100.0, 0.25);
    }

    event 0.50 {
        if (spot(0) >= 35.0 and spot(1) >= 35.0) {
            bonus = bonus + 0.0015 * (spot(0) - spot(1));
        } else {
            bonus = bonus - 777.0;
        }
        if (min(spot(0), spot(1)) >= 88.0) {
            pay(2.5 + mem, 0.50);
            mem = 0.0;
        } else {
            mem = mem + 2.5;
        }
        autocall(min(spot(0), spot(1)), 106.0, 6.0, 100.0, 0.50);
    }

    event 0.75 {
        if (min(spot(0), spot(1)) <= 20.0) {
            pay(400.0, 0.75);
        } else {
            if (min(spot(0), spot(1)) >= 88.0) {
                pay(2.5 + mem, 0.75);
                mem = 0.0;
            } else {
                mem = mem + 2.5;
            }
        }
        autocall(min(spot(0), spot(1)), 104.0, 6.0, 100.0, 0.75);
    }

    event 1.00 {
        if (min(spot(0), spot(1)) >= 88.0) {
            pay(102.5 + mem + bonus, 1.00);
        } else {
            if (min(spot(0), spot(1)) >= 78.0) {
                pay(100.0 + 0.5 * bonus, 1.00);
            } else {
                pay(min(spot(0), spot(1)) + 0.25 * bonus, 1.00);
            }
        }
    }
"#;

#[derive(Default, Clone)]
struct DslPathRiskOutput {
    pvs: Vec<f64>,
    grads: Vec<Vec<f64>>, // [slot][path]
}

impl DslPathRiskOutput {
    fn summary(&self) -> f64 {
        let n = self.pvs.len().max(1) as f64;
        let mean_pv = self.pvs.iter().sum::<f64>() / n;
        let mut acc = mean_pv;
        for (s, slot_g) in self.grads.iter().enumerate() {
            let mean_g = slot_g.iter().sum::<f64>() / n;
            acc += (1.0 + 0.1 * s as f64) * mean_g;
        }
        acc
    }
}

pub fn benchmark_savine_dsl_fuzzy_domain_ssa_lowering_ordered(
    scale: usize,
    reversed: bool,
) -> ComparisonRow {
    let id = "r8r10_04_savine_dsl_fuzzy_domain_ssa_lowering";
    let desc = "Savine DSL multi-event Phoenix note: dynamic AST Dual<8> evaluation vs domain-folded SSA F64x8 SIMD + SoA reverse AAD";
    let tol = 1e-10;
    let cfg = BenchConfig::one_per_sample(2, 7);
    if cfg.samples == 0 {
        return zero_sample_row(id, desc, tol);
    }

    let prog = parse_script_dsl(PHOENIX_DSL_SRC).expect("Phoenix DSL parses");
    let half_width = 6.0;
    let rate = 0.035;
    let env = ScriptDomainEnv::new(vec![
        AssetDomainSpec::from_range(70.0, 135.0).unwrap(),
        AssetDomainSpec::from_range(70.0, 135.0).unwrap(),
    ])
    .with_half_width(half_width);
    let lowering_cfg = ScriptLoweringConfig::new(half_width, rate);

    let n_paths = if scale >= 5 { 2_048 } else { 128 };
    const SLOTS: usize = 8; // 4 events x 2 assets

    // Generate deterministic correlated GBM-like paths strictly inside [72, 132]
    let rng = PhiloxRng::new(0x5A71_CE04);
    let mut soa_data = vec![vec![0.0_f64; n_paths]; SLOTS];
    let mut aos_paths = vec![[0.0_f64; SLOTS]; n_paths];
    let dt = 0.25_f64;
    let sqrt_dt = dt.sqrt();
    let rho = 0.55_f64;
    let rho_perp = (1.0 - rho * rho).sqrt();
    for p in 0..n_paths {
        let mut s0 = 100.0_f64;
        let mut s1 = 100.0_f64;
        for ev in 0..4 {
            let g = rng.normal4(p as u64, ev as u32);
            let z0 = g[0];
            let z1 = rho * g[0] + rho_perp * g[1];
            s0 = (s0 * ((0.035 - 0.5 * 0.20 * 0.20) * dt + 0.20 * sqrt_dt * z0).exp())
                .clamp(72.0, 132.0);
            s1 = (s1 * ((0.035 - 0.5 * 0.22 * 0.22) * dt + 0.22 * sqrt_dt * z1).exp())
                .clamp(72.0, 132.0);
            let slot0 = ev * 2;
            let slot1 = ev * 2 + 1;
            soa_data[slot0][p] = s0;
            soa_data[slot1][p] = s1;
            aos_paths[p][slot0] = s0;
            aos_paths[p][slot1] = s1;
        }
    }
    let soa_refs: Vec<&[f64]> = soa_data.iter().map(Vec::as_slice).collect();

    // Verify domain folding actually prunes branches and reduces SSA instruction count
    let unpruned_ssa = lower_to_compiled_multi_asset(&prog, &lowering_cfg).unwrap();
    let folded_check = fold_constant_conditions(&prog, &env).unwrap();
    let pruned_ssa_check =
        lower_to_compiled_multi_asset(&folded_check.program, &lowering_cfg).unwrap();
    assert!(
        folded_check.eliminated_branches >= 4,
        "expected >= 4 folded dead branches, got {}",
        folded_check.eliminated_branches
    );
    assert!(
        pruned_ssa_check.instruction_count() < unpruned_ssa.instruction_count(),
        "expected pruned SSA instructions ({}) < unpruned ({})",
        pruned_ssa_check.instruction_count(),
        unpruned_ssa.instruction_count()
    );

    let mut base = DslPathRiskOutput::default();
    let mut sota = DslPathRiskOutput::default();
    let mut simd = Vec::<f64>::new();

    let mut row = run_comparison_ordered(
        id,
        desc,
        cfg,
        tol,
        reversed,
        || {
            let paths = black_box(aos_paths.as_slice());
            let mut pvs = Vec::with_capacity(n_paths);
            let mut grads = vec![vec![0.0_f64; n_paths]; SLOTS];
            let rate_dual = [Dual::<SLOTS>::from_value(rate)];
            for (p, path) in paths.iter().enumerate() {
                let d_spots: [Dual<SLOTS>; SLOTS] =
                    std::array::from_fn(|s| Dual::variable(path[s], s));
                let res = evaluate_dsl_generic(&prog, half_width, None, &d_spots, &rate_dual, &[])
                    .expect("dynamic AST evaluation succeeds")
                    .domestic_total;
                pvs.push(res.val);
                for s in 0..SLOTS {
                    grads[s][p] = res.d[s];
                }
            }
            let out = DslPathRiskOutput { pvs, grads };
            let summary = out.summary();
            base = out;
            summary
        },
        || {
            let slices = black_box(soa_refs.as_slice());
            let folded = fold_constant_conditions(&prog, &env).expect("domain folding succeeds");
            let compiled = lower_to_compiled_multi_asset(&folded.program, &lowering_cfg)
                .expect("SSA lowering succeeds");
            let simd_pvs = compiled
                .eval_f64x8(slices)
                .expect("F64x8 SIMD eval succeeds");
            let (aad_pvs, aad_grads) = compiled
                .eval_soa_aad(slices)
                .expect("SoA AAD eval succeeds");
            let out = DslPathRiskOutput {
                pvs: aad_pvs,
                grads: aad_grads,
            };
            let summary = out.summary();
            simd = simd_pvs;
            sota = out;
            summary
        },
    );

    let mut max_diff = 0.0_f64;
    for p in 0..n_paths {
        let pv_err = (base.pvs[p] - sota.pvs[p]).abs();
        let simd_err = (base.pvs[p] - simd[p]).abs();
        max_diff = max_diff.max(pv_err).max(simd_err);
        assert!(
            pv_err < tol && simd_err < tol,
            "Suite 4 path {p} PV mismatch: ast={:.15e}, aad={:.15e}, simd={:.15e}",
            base.pvs[p],
            sota.pvs[p],
            simd[p]
        );
        for s in 0..SLOTS {
            let g_err = (base.grads[s][p] - sota.grads[s][p]).abs();
            max_diff = max_diff.max(g_err);
            assert!(
                g_err < tol,
                "Suite 4 path {p} slot {s} Greek mismatch: ast={:.15e}, aad={:.15e}, diff={g_err:.3e}",
                base.grads[s][p],
                sota.grads[s][p]
            );
        }
    }

    patch_row_parity(&mut row, max_diff);
    row
}

// ============================================================================
// Suite 5: MultiCurvePortfolioDag Bit-Canonical Incremental Dirty-Group Risk
// ============================================================================

fn build_six_ccy_snapshot() -> MultiCurveMarketSnapshot {
    let as_of = ymd(2026, 2, 2);
    let dc = DayCounter::Act365Fixed;
    let sofr = Arc::new(RateIndex::sofr());
    let fixings = Arc::new(IndexFixings::empty(&sofr));
    let policy = FixingPolicy::default();
    let hw_conv = OvernightFutureConvexity::HullWhite {
        mean_reversion: 0.05,
        sigma: 0.009,
    };

    let h_fut_1m = DatedOvernightFutureRateHelper::try_with_policy(
        DatedOvernightFuture::sofr(2026, 3, SofrFutureTenor::Monthly).unwrap(),
        as_of,
        Arc::clone(&fixings),
        policy,
        dc.clone(),
        95.65,
        hw_conv,
    )
    .unwrap();
    let h_fut_3m = DatedOvernightFutureRateHelper::try_with_policy(
        DatedOvernightFuture::sofr(2026, 6, SofrFutureTenor::Quarterly).unwrap(),
        as_of,
        fixings,
        policy,
        dc.clone(),
        95.45,
        hw_conv,
    )
    .unwrap();

    let tight_opts = GlobalBootstrapOptions {
        accuracy: 1e-14,
        ..GlobalBootstrapOptions::default()
    };

    let usd_group = MultiCurveGroupSpec::new("USD_SOFR_3M", 2)
        .with_options(tight_opts.clone())
        .with_instrument(
            MultiCurveInstrument::OvernightFuture {
                curve_idx: 0,
                helper: h_fut_1m,
            },
            95.65,
        )
        .with_instrument(
            MultiCurveInstrument::OvernightFuture {
                curve_idx: 0,
                helper: h_fut_3m,
            },
            95.45,
        )
        .with_instrument(
            MultiCurveInstrument::OisSwap {
                curve_idx: 0,
                start: as_of,
                end: as_of.add_period(Period::Years(1), false),
                frequency: Frequency::Annual,
                day_counter: dc.clone(),
            },
            0.0445,
        )
        .with_instrument(
            MultiCurveInstrument::OisSwap {
                curve_idx: 0,
                start: as_of,
                end: as_of.add_period(Period::Years(2), false),
                frequency: Frequency::Annual,
                day_counter: dc.clone(),
            },
            0.0430,
        )
        .with_instrument(
            MultiCurveInstrument::DiscountedIrs {
                proj_idx: 1,
                disc_idx: 0,
                pillar_curve_idx: 1,
                start: as_of,
                end: as_of.add_period(Period::Years(1), false),
                fixed_frequency: Frequency::Annual,
                fixed_day_counter: dc.clone(),
                float_frequency: Some(Frequency::Quarterly),
                float_day_counter: Some(dc.clone()),
                curve_day_counter: Some(dc.clone()),
            },
            0.0470,
        )
        .with_instrument(
            MultiCurveInstrument::DiscountedIrs {
                proj_idx: 1,
                disc_idx: 0,
                pillar_curve_idx: 1,
                start: as_of,
                end: as_of.add_period(Period::Years(2), false),
                fixed_frequency: Frequency::Annual,
                fixed_day_counter: dc.clone(),
                float_frequency: Some(Frequency::Quarterly),
                float_day_counter: Some(dc.clone()),
                curve_day_counter: Some(dc.clone()),
            },
            0.0455,
        );

    let make_foreign_group = |name: &str,
                              depo: f64,
                              ois1: f64,
                              ois2: f64,
                              irs1: f64,
                              irs2: f64,
                              bas1: f64,
                              bas2: f64| {
        MultiCurveGroupSpec::new(name, 3)
            .with_options(tight_opts.clone())
            .with_instrument(
                MultiCurveInstrument::Deposit {
                    curve_idx: 0,
                    start: as_of,
                    end: as_of.add_period(Period::Months(6), false),
                    day_counter: dc.clone(),
                },
                depo,
            )
            .with_instrument(
                MultiCurveInstrument::OisSwap {
                    curve_idx: 0,
                    start: as_of,
                    end: as_of.add_period(Period::Years(1), false),
                    frequency: Frequency::Annual,
                    day_counter: dc.clone(),
                },
                ois1,
            )
            .with_instrument(
                MultiCurveInstrument::OisSwap {
                    curve_idx: 0,
                    start: as_of,
                    end: as_of.add_period(Period::Years(2), false),
                    frequency: Frequency::Annual,
                    day_counter: dc.clone(),
                },
                ois2,
            )
            .with_instrument(
                MultiCurveInstrument::DiscountedIrs {
                    proj_idx: 1,
                    disc_idx: 0,
                    pillar_curve_idx: 1,
                    start: as_of,
                    end: as_of.add_period(Period::Years(1), false),
                    fixed_frequency: Frequency::Annual,
                    fixed_day_counter: dc.clone(),
                    float_frequency: Some(Frequency::Semiannual),
                    float_day_counter: Some(dc.clone()),
                    curve_day_counter: Some(dc.clone()),
                },
                irs1,
            )
            .with_instrument(
                MultiCurveInstrument::DiscountedIrs {
                    proj_idx: 1,
                    disc_idx: 0,
                    pillar_curve_idx: 1,
                    start: as_of,
                    end: as_of.add_period(Period::Years(2), false),
                    fixed_frequency: Frequency::Annual,
                    fixed_day_counter: dc.clone(),
                    float_frequency: Some(Frequency::Semiannual),
                    float_day_counter: Some(dc.clone()),
                    curve_day_counter: Some(dc.clone()),
                },
                irs2,
            )
            .with_instrument(
                MultiCurveInstrument::XccyBasisFloat {
                    pillar_curve_idx: 2,
                    proj_curve_idx: 1,
                    start: as_of,
                    end: as_of.add_period(Period::Years(1), false),
                    frequency: Frequency::Semiannual,
                    accrual_dc: dc.clone(),
                    curve_dc: dc.clone(),
                },
                bas1,
            )
            .with_instrument(
                MultiCurveInstrument::XccyBasisFloat {
                    pillar_curve_idx: 2,
                    proj_curve_idx: 1,
                    start: as_of,
                    end: as_of.add_period(Period::Years(2), false),
                    frequency: Frequency::Semiannual,
                    accrual_dc: dc.clone(),
                    curve_dc: dc.clone(),
                },
                bas2,
            )
    };

    let eur_group = make_foreign_group(
        "EUR_ESTR_6M_XCCY",
        0.0290,
        0.0285,
        0.0275,
        0.0315,
        0.0305,
        -0.0022,
        -0.0028,
    );
    let gbp_group = make_foreign_group(
        "GBP_SONIA_6M_XCCY",
        0.0410,
        0.0405,
        0.0395,
        0.0435,
        0.0422,
        -0.0014,
        -0.0019,
    );
    let jpy_group = make_foreign_group(
        "JPY_TONA_6M_XCCY",
        0.0065,
        0.0075,
        0.0085,
        0.0095,
        0.0108,
        -0.0038,
        -0.0044,
    );
    let chf_group = make_foreign_group(
        "CHF_SARON_6M_XCCY",
        0.0135,
        0.0130,
        0.0125,
        0.0155,
        0.0150,
        -0.0031,
        -0.0036,
    );
    let aud_group = make_foreign_group(
        "AUD_AONIA_6M_XCCY",
        0.0425,
        0.0420,
        0.0415,
        0.0450,
        0.0442,
        -0.0009,
        -0.0012,
    );

    MultiCurveMarketSnapshot {
        ref_date: as_of,
        curve_groups: vec![
            usd_group, eur_group, gbp_group, jpy_group, chf_group, aud_group,
        ],
        fx_spots: vec![1.085, 1.265, 0.0067, 1.135, 0.655],
        ir_lgm_alphas: vec![0.0085, 0.0075, 0.0090, 0.0055, 0.0065, 0.0088],
        ir_lgm_reversions: vec![0.03, 0.025, 0.032, 0.020, 0.024, 0.028],
        fx_vols: vec![0.105, 0.098, 0.115, 0.092, 0.120],
        correlations: vec![
            0.35, -0.18, 0.22, // EUR
            0.30, -0.15, 0.18, // GBP
            0.25, -0.20, 0.12, // JPY
            0.28, -0.14, 0.16, // CHF
            0.32, -0.12, 0.20, // AUD
        ],
        eq_spots: vec![100.0, 120.0],
        eq_vols: vec![0.20, 0.22],
    }
}

fn build_six_ccy_portfolio(as_of: Date, wide: bool) -> Vec<MultiCurveTrade> {
    let dc = DayCounter::Act365Fixed;
    let dsl_paths = if wide { 64 } else { 16 };
    let dom_dsl_src = r#"
        var coupon = 0.0;
        event 0.5 {
            if (spot(0) >= 102.0) {
                coupon = 0.04;
            } else {
                coupon = 0.01;
            }
            pay(coupon, 0.5);
        }
        event 1.5 {
            pay(1.0 + 0.008 * (spot(0) - 95.0) * smooth_step(spot(0), 96.0, 12.0), 1.5);
        }
    "#;
    let dom_dsl = compile_dsl_fuzzy(
        &parse_script_dsl(dom_dsl_src).unwrap(),
        8.0,
        HistoricalFixings::default(),
    )
    .unwrap();

    let xccy_dsl_src = r#"
        event 0.5 {
            if (spot(1) >= 118.0) {
                pay_ccy(0.30 + 0.004 * (spot(1) - 110.0), 1, 0.5);
            } else {
                pay_ccy(0.15, 1, 0.5);
            }
        }
        event 1.5 {
            pay_ccy(0.60 + 0.005 * (spot(1) - 112.0), 1, 1.5);
            pay_ccy(0.40 + 0.004 * (spot(0) - 95.0), 0, 1.5);
        }
    "#;
    let xccy_dsl = compile_dsl_fuzzy(
        &parse_script_dsl(xccy_dsl_src).unwrap(),
        10.0,
        HistoricalFixings::default(),
    )
    .unwrap();

    let mut trades = Vec::new();
    let mut id = 1usize;
    let copies = if wide { 3 } else { 1 };

    for copy in 0..copies {
        let rate_bump = 0.0004 * (copy as f64);

        // USD-only trades (Group 0)
        trades.push(MultiCurveTrade::domestic_ois_swap(
            id,
            2.0,
            0.0410 + rate_bump,
            as_of,
            as_of.add_period(Period::Months(18), false),
            Frequency::Semiannual,
            dc.clone(),
            SwapType::Payer,
        ));
        id += 1;

        trades.push(MultiCurveTrade::MultiCurveIrsSwap {
            id,
            curve_group: 0,
            disc_curve_idx: 0,
            proj_curve_idx: 1,
            fx_index: None,
            notional: 1.5,
            fixed_rate: 0.0440 + rate_bump,
            start: as_of,
            end: as_of.add_period(Period::Months(18), false),
            fixed_frequency: Frequency::Annual,
            float_frequency: Frequency::Quarterly,
            fixed_dc: dc.clone(),
            float_dc: dc.clone(),
            curve_dc: dc.clone(),
            swap_type: SwapType::Receiver,
        });
        id += 1;

        trades.push(MultiCurveTrade::SavineDslNote {
            id,
            compiled: dom_dsl.clone(),
            currency_curves: vec![(0, 0)],
            currency_fx_indices: vec![None],
            horizon_override: None,
            notional: 1.0,
            scenario: DslScenarioSpec::GbmMonteCarlo {
                n_paths: dsl_paths,
                seed: 20260202 + copy as u64,
                eq_indices: vec![0],
                asset_currencies: vec![0],
                dividend_yields: vec![0.015],
            },
        });
        id += 1;

        // Per foreign currency (EUR=1, GBP=2, JPY=3, CHF=4, AUD=5):
        // local swaps + XCCY swap + FX fwd + LGM FX opt + dual-currency Savine DSL note
        let f_specs = [
            (1usize, 0usize, 0.0285, 1.10, 0usize),
            (2usize, 1usize, 0.0410, 1.28, 3usize),
            (3usize, 2usize, 0.0090, 0.0069, 6usize),
            (4usize, 3usize, 0.0140, 1.15, 9usize),
            (5usize, 4usize, 0.0430, 0.665, 12usize),
        ];
        for &(grp, fx_idx, base_k, strike_fx, corr_off) in &f_specs {
            trades.push(MultiCurveTrade::MultiCurveIrsSwap {
                id,
                curve_group: grp,
                disc_curve_idx: 2,
                proj_curve_idx: 1,
                fx_index: Some(fx_idx),
                notional: 2.0,
                fixed_rate: base_k + rate_bump,
                start: as_of,
                end: as_of.add_period(Period::Years(2), false),
                fixed_frequency: Frequency::Annual,
                float_frequency: Frequency::Semiannual,
                fixed_dc: dc.clone(),
                float_dc: dc.clone(),
                curve_dc: dc.clone(),
                swap_type: SwapType::Payer,
            });
            id += 1;

            trades.push(MultiCurveTrade::MultiCurveIrsSwap {
                id,
                curve_group: grp,
                disc_curve_idx: 0,
                proj_curve_idx: 1,
                fx_index: Some(fx_idx),
                notional: 1.4,
                fixed_rate: base_k + 0.001 + rate_bump,
                start: as_of,
                end: as_of.add_period(Period::Months(18), false),
                fixed_frequency: Frequency::Annual,
                float_frequency: Frequency::Semiannual,
                fixed_dc: dc.clone(),
                float_dc: dc.clone(),
                curve_dc: dc.clone(),
                swap_type: SwapType::Receiver,
            });
            id += 1;

            trades.push(MultiCurveTrade::ConstNotionalXccyFixedFloat {
                id,
                domestic_leg: XccyLegSpec {
                    curve_group: 0,
                    disc_curve_idx: 0,
                    notional: 1.6,
                    kind: DagXccyLegKind::Floating {
                        proj_curve_idx: 1,
                        spread: 0.0010,
                    },
                    frequency: Frequency::Quarterly,
                    accrual_dc: dc.clone(),
                    curve_dc: dc.clone(),
                    exchange_notionals: true,
                },
                foreign_leg: XccyLegSpec {
                    curve_group: grp,
                    disc_curve_idx: 2,
                    notional: 1.4,
                    kind: DagXccyLegKind::Fixed {
                        fixed_rate: base_k + 0.002 + rate_bump,
                    },
                    frequency: Frequency::Annual,
                    accrual_dc: dc.clone(),
                    curve_dc: dc.clone(),
                    exchange_notionals: true,
                },
                fx_index: fx_idx,
                start: as_of,
                end: as_of.add_period(Period::Years(2), false),
                receive_foreign: true,
            });
            id += 1;

            trades.push(MultiCurveTrade::FxForward {
                id,
                dom_curve_group: 0,
                dom_disc_curve_idx: 0,
                for_curve_group: grp,
                for_disc_curve_idx: 2,
                fx_index: fx_idx,
                foreign_notional: 1.25,
                strike_rate: strike_fx * (1.0 + 0.005 * copy as f64),
                maturity_date: as_of.add_period(Period::Months(18), false),
                curve_dc: dc.clone(),
                long_foreign: true,
            });
            id += 1;

            trades.push(MultiCurveTrade::CcLgmFxOption {
                id,
                dom_curve_group: 0,
                dom_disc_curve_idx: 0,
                for_curve_group: grp,
                for_disc_curve_idx: 2,
                fx_index: fx_idx,
                dom_lgm_idx: 0,
                for_lgm_idx: grp,
                fx_vol_idx: fx_idx,
                corr_dom_for_idx: corr_off,
                corr_dom_fx_idx: corr_off + 1,
                corr_for_fx_idx: corr_off + 2,
                notional: 2.0,
                strike: strike_fx * (1.01 + 0.003 * copy as f64),
                expiry: 1.5,
                is_call: copy % 2 == 0,
            });
            id += 1;

            trades.push(MultiCurveTrade::SavineDslNote {
                id,
                compiled: xccy_dsl.clone(),
                currency_curves: vec![(0, 0), (grp, 2)],
                currency_fx_indices: vec![None, Some(fx_idx)],
                horizon_override: Some(1.5),
                notional: 1.0,
                scenario: DslScenarioSpec::GbmMonteCarlo {
                    n_paths: dsl_paths,
                    seed: 9901 + (grp * 100 + copy) as u64,
                    eq_indices: vec![0, 1],
                    asset_currencies: vec![0, 1],
                    dividend_yields: vec![0.01, 0.02],
                },
            });
            id += 1;
        }
    }

    trades
}

#[derive(Default, Clone)]
struct DagTickTrace {
    npvs: Vec<f64>,
    deltas: Vec<Vec<f64>>,
    rebuilt_groups: Vec<usize>,
    recomputed_trades: Vec<usize>,
}

impl DagTickTrace {
    fn summary(&self) -> f64 {
        let mut acc = 0.0_f64;
        for (t, &npv) in self.npvs.iter().enumerate() {
            let wt = 1.0 + 0.07 * (t as f64);
            acc += wt * npv;
            for (i, &d) in self.deltas[t].iter().enumerate() {
                acc += wt * (0.01 + 0.001 * (i as f64)) * d;
            }
        }
        acc
    }
}

pub fn benchmark_multicurve_portfolio_dag_incremental_risk_ordered(
    scale: usize,
    reversed: bool,
) -> ComparisonRow {
    let id = "r8r10_05_multicurve_portfolio_dag_incremental_risk";
    let desc = "MultiCurvePortfolioDag localized single-currency quote ticks: full scratch re-bootstrap + re-valuation vs bit-canonical incremental dirty-group + Rayon dirty-trade DAG";
    let tol = 0.0;
    let cfg = BenchConfig::one_per_sample(1, 5);
    if cfg.samples == 0 {
        return zero_sample_row(id, desc, tol);
    }

    let wide = scale >= 5;
    let base_snap = build_six_ccy_snapshot();
    let trades = build_six_ccy_portfolio(base_snap.ref_date, wide);

    // Reversible localized single-currency tick stream: each tick alters ONLY ONE curve group,
    // returning cleanly to `base_snap` at the end of every cycle so warmup & every measured
    // sample perform strictly 1 dirty-group rebuild per tick.
    let mut ticks = Vec::new();
    let mut gbp_tick = base_snap.clone();
    gbp_tick.curve_groups[2].quotes[2] += 0.0002; // GBP 2Y SONIA +2bp
    ticks.push(gbp_tick);
    ticks.push(base_snap.clone()); // GBP revert

    let mut jpy_tick = base_snap.clone();
    jpy_tick.curve_groups[3].quotes[5] -= 0.00015; // JPY 1Y XCCY basis -1.5bp
    ticks.push(jpy_tick);
    ticks.push(base_snap.clone()); // JPY revert

    if wide {
        let mut chf_tick = base_snap.clone();
        chf_tick.curve_groups[4].quotes[4] += 0.00018; // CHF 2Y IRS +1.8bp
        ticks.push(chf_tick);
        ticks.push(base_snap.clone()); // CHF revert

        let mut aud_tick = base_snap.clone();
        aud_tick.curve_groups[5].quotes[1] -= 0.00022; // AUD 1Y AONIA -2.2bp
        ticks.push(aud_tick);
        ticks.push(base_snap.clone()); // AUD revert

        let mut eur_tick = base_snap.clone();
        eur_tick.curve_groups[1].quotes[6] += 0.00012; // EUR 2Y XCCY basis +1.2bp
        ticks.push(eur_tick);
        ticks.push(base_snap.clone()); // EUR revert
    }

    // Prime persistent DAG once on `base_snap` before timed tick stream.
    let mut warm_dag = MultiCurvePortfolioDag::new();
    let _ = warm_dag
        .evaluate_portfolio(&trades, &base_snap)
        .expect("initial warm DAG prime succeeds");

    let mut base = DagTickTrace::default();
    let mut sota = DagTickTrace::default();

    let mut row = run_comparison_ordered(
        id,
        desc,
        cfg,
        tol,
        reversed,
        || {
            let tick_slice = black_box(ticks.as_slice());
            let mut trace = DagTickTrace {
                npvs: Vec::with_capacity(tick_slice.len()),
                deltas: Vec::with_capacity(tick_slice.len()),
                rebuilt_groups: Vec::with_capacity(tick_slice.len()),
                recomputed_trades: Vec::with_capacity(tick_slice.len()),
            };
            for snap in tick_slice {
                let mut scratch = MultiCurvePortfolioDag::new();
                let res = scratch
                    .evaluate_portfolio(&trades, snap)
                    .expect("scratch DAG evaluation succeeds");
                trace.npvs.push(res.total_npv);
                trace.deltas.push(res.quote_deltas);
                trace.rebuilt_groups.push(res.last_curve_groups_rebuilt);
                trace.recomputed_trades.push(res.last_trades_recomputed);
            }
            let summary = trace.summary();
            base = trace;
            summary
        },
        || {
            let tick_slice = black_box(ticks.as_slice());
            let mut trace = DagTickTrace {
                npvs: Vec::with_capacity(tick_slice.len()),
                deltas: Vec::with_capacity(tick_slice.len()),
                rebuilt_groups: Vec::with_capacity(tick_slice.len()),
                recomputed_trades: Vec::with_capacity(tick_slice.len()),
            };
            for snap in tick_slice {
                let res = warm_dag
                    .evaluate_portfolio(&trades, snap)
                    .expect("incremental DAG evaluation succeeds");
                trace.npvs.push(res.total_npv);
                trace.deltas.push(res.quote_deltas);
                trace.rebuilt_groups.push(res.last_curve_groups_rebuilt);
                trace.recomputed_trades.push(res.last_trades_recomputed);
            }
            let summary = trace.summary();
            sota = trace;
            summary
        },
    );

    assert_eq!(base.npvs.len(), ticks.len());
    assert_eq!(sota.npvs.len(), ticks.len());

    let mut max_diff = 0.0_f64;
    for t in 0..ticks.len() {
        assert_eq!(
            base.rebuilt_groups[t], 6,
            "scratch baseline must rebuild all 6 curve groups on tick {t}"
        );
        assert_eq!(
            sota.rebuilt_groups[t], 1,
            "incremental DAG must rebuild exactly 1 dirty curve group on tick {t}"
        );
        assert!(
            sota.recomputed_trades[t] < base.recomputed_trades[t],
            "incremental DAG must recompute strictly fewer trades ({}) than scratch ({}) on tick {t}",
            sota.recomputed_trades[t],
            base.recomputed_trades[t]
        );
        assert_eq!(
            sota.npvs[t].to_bits(),
            base.npvs[t].to_bits(),
            "Suite 5 tick {t} NPV bit mismatch: sota={:.17e}, base={:.17e}",
            sota.npvs[t],
            base.npvs[t]
        );
        assert_eq!(sota.deltas[t].len(), base.deltas[t].len());
        for i in 0..sota.deltas[t].len() {
            assert_eq!(
                sota.deltas[t][i].to_bits(),
                base.deltas[t][i].to_bits(),
                "Suite 5 tick {t} delta[{i}] bit mismatch: sota={:.17e}, base={:.17e}",
                sota.deltas[t][i],
                base.deltas[t][i]
            );
            max_diff = max_diff.max((sota.deltas[t][i] - base.deltas[t][i]).abs());
        }
        max_diff = max_diff.max((sota.npvs[t] - base.npvs[t]).abs());
    }

    patch_row_parity(&mut row, max_diff);
    row
}

def_ordered_forwarders! {
    benchmark_multicurve_sofr_future_quote_hessian_ift => benchmark_multicurve_sofr_future_quote_hessian_ift_ordered,
    benchmark_markov_functional_andreasen_huge_dk_inflation => benchmark_markov_functional_andreasen_huge_dk_inflation_ordered,
    benchmark_cross_asset_cam_amc_exposure_cube => benchmark_cross_asset_cam_amc_exposure_cube_ordered,
    benchmark_savine_dsl_fuzzy_domain_ssa_lowering => benchmark_savine_dsl_fuzzy_domain_ssa_lowering_ordered,
    benchmark_multicurve_portfolio_dag_incremental_risk => benchmark_multicurve_portfolio_dag_incremental_risk_ordered,
}

use super::cam_implied_simm_mtm_parity::{
    benchmark_cam_implied_ts_lgm_eq_and_dejd_parity,
    benchmark_lgm_callable_ko_swap_digital_and_worstof_fva_parity,
    benchmark_mtm_reset_xccy_kiko_and_vol_weight_parity,
    benchmark_option_stripper_apo_surface_and_basis_curve_parity,
    benchmark_pathwise_dynamic_simm_smrc_and_multistate_parity,
};
use super::jy_cirpp_dim_and_tarf_parity::{
    benchmark_cirpp_jamshidian_cds_option_vs_pathwise_mc,
    benchmark_commodity_apo_and_jamshidian_swaption_parity,
    benchmark_kls_sabr_pde_density_vs_fine_fd, benchmark_regression_dim_and_mva_vs_nested_var,
    benchmark_tarf_2d_markov_grid_aad_vs_fd_mc,
};
use super::sprint3_sprint4_parity::{
    benchmark_cam_heston_sv_cos_and_ift_calib_parity,
    benchmark_cg_xva_csa_wwr_predeal_and_kkt_parity,
    benchmark_sprint3_fx_slv_fmm_rfr_sv_and_jy3f_parity,
    benchmark_ssrd_callable_bond_and_storage_swing_2f_parity,
    benchmark_svj_pide_lcp_and_xccy_prdc_3f_adi_parity,
};
use super::sprint5_parity::{
    benchmark_dual_simd_and_qrh_turbo_parity,
    benchmark_dynamic_capital_kva_and_mlqmc_simd_aad_parity,
    benchmark_lsc_dispersion_and_fx_triangle_local_corr_parity,
    benchmark_markov_loss_smile_and_systemic_firesale_parity,
    benchmark_qg2f_sv_cms_and_sv_jy_inflation_parity,
    benchmark_tclp_sato_and_nonlinear_fbsde_simd_aad_parity,
};
use super::wave_r11_orea_and_structured_parity::{
    benchmark_cg_xva_reverse_aad_netting_set_greeks, benchmark_crif_simm_v28_portfolio_aggregation,
    benchmark_dag_dual2_pnl_explain_and_par_conversion,
    benchmark_multileg_bermudan_lgm_convolution_vs_fd,
    benchmark_rpa_analytic_jamshidian_vs_hybrid_mc,
};
use super::wave_r14_simd_sota_parity::{
    benchmark_cg_xva_simd_checkpoint_ift_parity,
    benchmark_fhs_ccp_margin_and_absde_simm_mva_parity,
    benchmark_hawkes_sv_cheyette_spike_hike_and_factor_levy_parity,
    benchmark_rbergomi_sigvol_bass_and_spx_vix_mot_parity,
    benchmark_simd_lsmc_mlmc_sig_hedging_and_queue_lob_parity,
};

static EXTENDED_PARITY_SUITES: [fn(usize) -> ComparisonRow; 36] = [
    benchmark_multicurve_sofr_future_quote_hessian_ift,
    benchmark_markov_functional_andreasen_huge_dk_inflation,
    benchmark_cross_asset_cam_amc_exposure_cube,
    benchmark_savine_dsl_fuzzy_domain_ssa_lowering,
    benchmark_multicurve_portfolio_dag_incremental_risk,
    benchmark_crif_simm_v28_portfolio_aggregation,
    benchmark_cg_xva_reverse_aad_netting_set_greeks,
    benchmark_dag_dual2_pnl_explain_and_par_conversion,
    benchmark_multileg_bermudan_lgm_convolution_vs_fd,
    benchmark_rpa_analytic_jamshidian_vs_hybrid_mc,
    benchmark_kls_sabr_pde_density_vs_fine_fd,
    benchmark_cirpp_jamshidian_cds_option_vs_pathwise_mc,
    benchmark_regression_dim_and_mva_vs_nested_var,
    benchmark_commodity_apo_and_jamshidian_swaption_parity,
    benchmark_tarf_2d_markov_grid_aad_vs_fd_mc,
    benchmark_cam_implied_ts_lgm_eq_and_dejd_parity,
    benchmark_pathwise_dynamic_simm_smrc_and_multistate_parity,
    benchmark_option_stripper_apo_surface_and_basis_curve_parity,
    benchmark_mtm_reset_xccy_kiko_and_vol_weight_parity,
    benchmark_lgm_callable_ko_swap_digital_and_worstof_fva_parity,
    benchmark_cg_xva_simd_checkpoint_ift_parity,
    benchmark_fhs_ccp_margin_and_absde_simm_mva_parity,
    benchmark_rbergomi_sigvol_bass_and_spx_vix_mot_parity,
    benchmark_hawkes_sv_cheyette_spike_hike_and_factor_levy_parity,
    benchmark_simd_lsmc_mlmc_sig_hedging_and_queue_lob_parity,
    benchmark_sprint3_fx_slv_fmm_rfr_sv_and_jy3f_parity,
    benchmark_cam_heston_sv_cos_and_ift_calib_parity,
    benchmark_svj_pide_lcp_and_xccy_prdc_3f_adi_parity,
    benchmark_ssrd_callable_bond_and_storage_swing_2f_parity,
    benchmark_cg_xva_csa_wwr_predeal_and_kkt_parity,
    benchmark_qg2f_sv_cms_and_sv_jy_inflation_parity,
    benchmark_lsc_dispersion_and_fx_triangle_local_corr_parity,
    benchmark_markov_loss_smile_and_systemic_firesale_parity,
    benchmark_dynamic_capital_kva_and_mlqmc_simd_aad_parity,
    benchmark_tclp_sato_and_nonlinear_fbsde_simd_aad_parity,
    benchmark_dual_simd_and_qrh_turbo_parity,
];

/// Extended statistical timing and hard numerical-parity benchmark registry.
/// Intentionally separate from the frozen 210-suite [`crate::benchmark_suite_registry`].
pub fn extended_parity_suite_registry() -> &'static [fn(usize) -> ComparisonRow] {
    &EXTENDED_PARITY_SUITES
}

/// Run all 36 extended timing and hard numerical-parity suites at `scale`.
pub fn run_extended_parity_suites(scale: usize) -> Vec<ComparisonRow> {
    EXTENDED_PARITY_SUITES.iter().map(|f| f(scale)).collect()
}
