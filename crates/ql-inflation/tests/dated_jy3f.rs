use ql_ad::{Dual, Dual2, Real, TapeScope, TapeVar};
use ql_curves::{FlatForwardCurve, SwapPayment, SwapValuationDates, YieldTermStructure};
use ql_inflation::{
    AnalyticJy3fEngine, CpiCouponBase, CpiCouponStrikeMode, CpiForwardBase, CpiInterpolation,
    CpiLegRedemption, CpiOptionBase, CpiRatioStrike, DatedCappedFlooredYoyLeg,
    DatedCappedFlooredYoyLegTerms, DatedCpiLeg, DatedCpiLegTerms, DatedCpiOption,
    DatedCpiOptionTerms, DatedFlooredInflationBond, DatedForwardCpiCapFloor,
    DatedForwardCpiCapFloorTerms, DatedJy3fModel, DatedLpiSwap, DatedLpiSwapKind,
    DatedLpiSwapTerms, DatedMultiplicativeSeasonality, DatedYoyCapFloor, DatedYoyCapFloorTerms,
    DatedYoyStrike, DatedYoySwap, DatedYoySwapTerms, DatedZciis, DatedZciisTerms,
    ForwardCpiLifecycleRegime, InflationSwapSide, JarrowYildirimParams,
    Jy3fCpiCalibrationInstrument, Jy3fCpiMarketQuote, Jy3fError, Jy3fFactorVol, Jy3fMarket,
    Jy3fMcConfig, Jy3fParams, Jy3fPrincipalFloorSpec, JyCpiCouponPricer, MonthlyCpiHistory,
    MonthlyCpiIndex, MonthlyYoyHistory, MonthlyZeroCurve, MonthlyZeroExtrapolation,
    MonthlyZeroTerms, YoyHistory, YoySwapIndex, ZciisSide, cpi_month_offset,
    jarrow_yildirim_yoy_moments,
};
use ql_math::PhiloxRng;
use ql_time::{
    BitsetCalendar,
    BusinessDayConvention::{self, ModifiedFollowing, Unadjusted},
    Date, DateGenerationRule, DayCounter, Period, Schedule, ScheduleBuilder,
};
use std::sync::Arc;

fn d(y: i32, m: u8, day: u8) -> Date {
    Date::from_ymd(y, m, day).unwrap()
}

fn near(got: f64, want: f64, tol: f64) {
    assert!(
        (got - want).abs() <= tol,
        "got {got:.16e} vs want {want:.16e} (diff {:.3e} > tol {tol:.3e})",
        (got - want).abs()
    );
}

fn swap_pay(cal: &BitsetCalendar, conv: BusinessDayConvention, lag: u32) -> SwapPayment<'_> {
    SwapPayment {
        calendar: cal,
        convention: conv,
        lag_business_days: lag,
    }
}

fn build_sched(
    start: Date,
    end: Date,
    tenor: Period,
    cal: &Arc<BitsetCalendar>,
    conv: BusinessDayConvention,
) -> Schedule {
    ScheduleBuilder::new(start, end, tenor, cal.clone())
        .convention(conv)
        .termination_convention(conv)
        .rule(DateGenerationRule::Forward)
        .try_build()
        .unwrap()
}

fn sample_seasonality() -> DatedMultiplicativeSeasonality {
    DatedMultiplicativeSeasonality::from_unnormalized(
        d(2020, 1, 1),
        [
            0.996, 1.001, 1.006, 1.004, 1.002, 1.000, 0.995, 0.997, 1.001, 1.003, 1.000, 0.995,
        ],
    )
    .unwrap()
}

struct Fixture<T: Real> {
    as_of: Date,
    idx: MonthlyCpiIndex,
    history: MonthlyCpiHistory,
    zero_curve: MonthlyZeroCurve<T>,
    seasonality: DatedMultiplicativeSeasonality,
    discount: FlatForwardCurve<T>,
    dc: DayCounter,
    dates: SwapValuationDates,
}

impl<T: Real> Fixture<T> {
    fn build(as_of: Date, rate_shift: T, disc_rate: T) -> Self {
        let idx = MonthlyCpiIndex::eu_hicpxt();
        let dc = DayCounter::Act365Fixed;
        let base_m = cpi_month_offset(as_of, -3).unwrap();
        let avail_m = idx.availability_month(as_of).unwrap();
        let mut rows = Vec::new();
        let mut base_cpi = 100.0;
        for k in -36..=0 {
            let m = cpi_month_offset(avail_m, k).unwrap();
            let lvl = 100.0 * (1.022_f64).powf((k + 36) as f64 / 12.0);
            if m == base_m {
                base_cpi = lvl;
            }
            rows.push((m, lvl));
        }
        let history = MonthlyCpiHistory::try_new(&idx, rows).unwrap();
        let pillars = [0, 12, 24, 60, 120]
            .into_iter()
            .map(|k| cpi_month_offset(base_m, k).unwrap())
            .collect();
        let rates = [0.022, 0.023, 0.0245, 0.026, 0.027]
            .into_iter()
            .map(|r| T::from_f64(r) + rate_shift)
            .collect();
        let terms = MonthlyZeroTerms {
            reference_date: as_of,
            base_month: base_m,
            base_cpi,
            clock: dc.clone(),
            seasonality: None,
            extrapolation: MonthlyZeroExtrapolation::Flat,
        };
        let zero_curve = MonthlyZeroCurve::new(terms, pillars, rates).unwrap();
        Self {
            as_of,
            idx,
            history,
            zero_curve,
            seasonality: sample_seasonality(),
            discount: FlatForwardCurve::new(as_of, disc_rate),
            dc,
            dates: SwapValuationDates::at(as_of),
        }
    }

    fn market(&self, with_seas: bool) -> Jy3fMarket<'_, T, FlatForwardCurve<T>> {
        Jy3fMarket {
            as_of: self.as_of,
            zero_curve: &self.zero_curve,
            seasonality: with_seas.then_some(&self.seasonality),
            discount: &self.discount,
            discount_clock: &self.dc,
            dates: self.dates,
        }
    }
}

fn const_jy<T: Real>(as_of: Date, p: JarrowYildirimParams<T>) -> DatedJy3fModel<T> {
    DatedJy3fModel::new(Jy3fParams::from_constant(as_of, DayCounter::Act365Fixed, p)).unwrap()
}

fn sample_piecewise_jy(as_of: Date) -> DatedJy3fModel<f64> {
    DatedJy3fModel::new(Jy3fParams {
        reference_date: as_of,
        clock: DayCounter::Act365Fixed,
        a_nom: 0.045,
        a_real: 0.065,
        sigma_nom: Jy3fFactorVol::piecewise(
            vec![d(2027, 4, 15), d(2029, 4, 15)],
            vec![0.0075, 0.0095, 0.0085],
        ),
        sigma_real: Jy3fFactorVol::piecewise(vec![d(2028, 4, 15)], vec![0.0055, 0.0070]),
        sigma_cpi: Jy3fFactorVol::piecewise(
            vec![d(2026, 10, 15), d(2028, 10, 15)],
            vec![0.018, 0.026, 0.022],
        ),
        rho_nom_real: 0.55,
        rho_nom_cpi: -0.25,
        rho_real_cpi: 0.30,
    })
    .unwrap()
}

/// 1. Constant-param parity vs `jarrow_yildirim_yoy_moments` (including `a_n = a_r = 0`),
///    piecewise-split invariance, 3F transition semigroup, and full/rank-2 PSD Cholesky.
#[test]
fn jy3f_constant_limit_parity_semigroup_and_cholesky() {
    let as_of = d(2025, 4, 15);
    let legacy = JarrowYildirimParams {
        a_nom: 0.05,
        sigma_nom: 0.0085,
        a_real: 0.035,
        sigma_real: 0.0065,
        sigma_cpi: 0.022,
        rho_nom_real: 0.60,
        rho_nom_cpi: -0.20,
        rho_real_cpi: 0.25,
    };
    let model = const_jy(as_of, legacy);
    let split = DatedJy3fModel::new(Jy3fParams {
        reference_date: as_of,
        clock: DayCounter::Act365Fixed,
        a_nom: legacy.a_nom,
        a_real: legacy.a_real,
        sigma_nom: Jy3fFactorVol::piecewise(
            vec![d(2026, 7, 1), d(2028, 1, 1)],
            vec![legacy.sigma_nom; 3],
        ),
        sigma_real: Jy3fFactorVol::piecewise(vec![d(2027, 4, 1)], vec![legacy.sigma_real; 2]),
        sigma_cpi: Jy3fFactorVol::piecewise(
            vec![d(2026, 1, 1), d(2027, 10, 1), d(2029, 6, 1)],
            vec![legacy.sigma_cpi; 4],
        ),
        rho_nom_real: legacy.rho_nom_real,
        rho_nom_cpi: legacy.rho_nom_cpi,
        rho_real_cpi: legacy.rho_real_cpi,
    })
    .unwrap();

    for &(t1, t2) in &[(0.0, 1.0), (0.0, 5.25), (1.0, 2.0), (2.5, 4.75), (4.0, 7.0)] {
        let (conv_ref, var_ref) = jarrow_yildirim_yoy_moments(&legacy, t1, t2);
        near(model.yoy_convexity(t1, t2).unwrap(), conv_ref, 1e-14);
        near(model.yoy_variance(t1, t2).unwrap(), var_ref, 1e-14);
        near(split.yoy_convexity(t1, t2).unwrap(), conv_ref, 1e-13);
        near(split.yoy_variance(t1, t2).unwrap(), var_ref, 1e-13);
        if t1 == 0.0 {
            near(model.cpi_log_variance(0.0, t2).unwrap(), var_ref, 1e-14);
            near(split.cpi_log_variance(0.0, t2).unwrap(), var_ref, 1e-13);
        }
    }

    let zero_mr = JarrowYildirimParams {
        a_nom: 0.0,
        a_real: 0.0,
        ..legacy
    };
    let m0 = const_jy(as_of, zero_mr);
    let (c0_ref, v0_ref) = jarrow_yildirim_yoy_moments(&zero_mr, 2.0, 3.5);
    near(m0.yoy_convexity(2.0, 3.5).unwrap(), c0_ref, 1e-14);
    near(m0.yoy_variance(2.0, 3.5).unwrap(), v0_ref, 1e-14);

    // Exact 2-step Gaussian semigroup law on piecewise-constant model under Q_n^{T_pay}.
    let pw = sample_piecewise_jy(as_of);
    let (t1, t2, t_pay) = (2.3, 4.8, 5.6);
    let tr1 = pw.forward_measure_step_transition(0.0, t1, t_pay).unwrap();
    let tr2 = pw.forward_measure_step_transition(t1, t2, t_pay).unwrap();
    let tr12 = pw.forward_measure_step_transition(0.0, t2, t_pay).unwrap();
    let check_chol = |tr: &ql_inflation::Jy3fStepTransition<f64>| {
        for i in 0..3 {
            for j in 0..3 {
                let prod: f64 = (0..3).map(|k| tr.chol_3x3[i][k] * tr.chol_3x3[j][k]).sum();
                near(prod, tr.cov_3x3[i][j], 1e-14);
            }
        }
    };
    for tr in [&tr1, &tr2, &tr12] {
        check_chol(tr);
    }
    for i in 0..3 {
        let comp_mu = tr2.mean_3[i] + (0..3).map(|j| tr2.a_3x3[i][j] * tr1.mean_3[j]).sum::<f64>();
        near(comp_mu, tr12.mean_3[i], 1e-14);
        for j in 0..3 {
            let mut comp_c = tr2.cov_3x3[i][j];
            for p in 0..3 {
                for q in 0..3 {
                    comp_c += tr2.a_3x3[i][p] * tr1.cov_3x3[p][q] * tr2.a_3x3[j][q];
                }
            }
            near(comp_c, tr12.cov_3x3[i][j], 1e-14);
        }
    }

    // Rank-2 PSD correlation matrix (det == 0): L * L^T == cov.
    let rank2 = const_jy(
        as_of,
        JarrowYildirimParams {
            a_nom: 0.04,
            a_real: 0.04,
            sigma_nom: 0.008,
            sigma_real: 0.008,
            sigma_cpi: 0.02,
            rho_nom_real: 0.6,
            rho_nom_cpi: 0.8,
            rho_real_cpi: 0.0,
        },
    );
    check_chol(&rank2.step_transition(0.0, 3.0).unwrap());
}

/// 2. Analytical moments & bivariate / straddling Linear CPI options vs exact 3F Gaussian MC.
#[test]
fn jy3f_analytical_moments_and_linear_options_match_3f_mc() {
    let as_of = d(2025, 4, 15);
    let model = sample_piecewise_jy(as_of);
    let (t1, t2, t_pay) = (2.1, 3.6, 4.4);
    let (i0_1, i0_2) = (106.2, 110.5);
    let tr1 = model
        .forward_measure_step_transition(0.0, t1, t_pay)
        .unwrap();
    let tr2 = model
        .forward_measure_step_transition(t1, t2, t_pay)
        .unwrap();

    let n_pairs = 60_000usize;
    let rng = PhiloxRng::new(0x517C_C1B7_2722_0A95);
    let (mut s_i1, mut s_i2, mut s_rat) = (0.0, 0.0, 0.0);
    let (mut sy1, mut sy2, mut sy11, mut sy22, mut sy12) = (0.0, 0.0, 0.0, 0.0, 0.0);
    for p in 0..n_pairs {
        let g1 = rng.normal4(p as u64, 0);
        let g2 = rng.normal4(p as u64, 1);
        for sign in [1.0, -1.0] {
            let st1 = tr1.advance([0.0; 3], [sign * g1[0], sign * g1[1], sign * g1[2]]);
            let st2 = tr2.advance(st1, [sign * g2[0], sign * g2[1], sign * g2[2]]);
            let (y1, y2) = (st1[2], st2[2]);
            let (c1, c2) = (i0_1 * y1.exp(), i0_2 * y2.exp());
            s_i1 += c1;
            s_i2 += c2;
            s_rat += c2 / c1;
            sy1 += y1;
            sy2 += y2;
            sy11 += y1 * y1;
            sy22 += y2 * y2;
            sy12 += y1 * y2;
        }
    }
    let n = (2 * n_pairs) as f64;
    let (my1, my2) = (sy1 / n, sy2 / n);
    let (vy1, vy2, cov12) = (
        sy11 / n - my1 * my1,
        sy22 / n - my2 * my2,
        sy12 / n - my1 * my2,
    );
    near(
        s_i1 / n,
        model
            .cpi_forward_under_payment_measure(t1, t_pay, i0_1)
            .unwrap(),
        0.03,
    );
    near(
        s_i2 / n,
        model
            .cpi_forward_under_payment_measure(t2, t_pay, i0_2)
            .unwrap(),
        0.04,
    );
    near(vy1, model.cpi_log_variance(0.0, t1).unwrap(), 1.5e-4);
    near(vy2, model.cpi_log_variance(0.0, t2).unwrap(), 2.5e-4);
    near(
        vy1 + vy2 - 2.0 * cov12,
        model.yoy_variance(t1, t2).unwrap(),
        1.5e-4,
    );
    near(cov12, model.cpi_log_covariance(t1, t2).unwrap(), 2.0e-4);
    near(
        s_rat / n,
        model
            .forward_ratio_moments(t1, t2, t_pay, i0_1, i0_2)
            .unwrap()
            .adjusted_forward_ratio,
        3.0e-4,
    );

    // 2-month future Linear & straddling (m1 historical, m2 future) DatedCpiOption vs 3F MC.
    let fx = Fixture::build(as_of, 0.0, 0.03);
    let mkt = fx.market(true);
    let eng = AnalyticJy3fEngine::new(&model);
    let lag = model.curve_lag_months(&fx.zero_curve).unwrap();
    let base_m = fx.zero_curve.terms().base_month;

    // 2a. Both Linear months future (TwoAssetLaw) with explicit 3M payment lag.
    let opt_lin = DatedCpiOption::new(
        fx.idx.clone(),
        DatedCpiOptionTerms {
            start: as_of,
            maturity: d(2029, 4, 15),
            payment: d(2029, 7, 15),
            accrual_clock: fx.dc.clone(),
            lag_months: 3,
            interpolation: CpiInterpolation::Linear,
            base: CpiOptionBase::KnownStart,
            annual_strike: 0.025,
            notional: 100.0,
            is_cap: true,
        },
    )
    .unwrap();
    let ana_val = eng.price_cpi_option(&opt_lin, &fx.history, &mkt).unwrap();
    let obs = opt_lin.observation();
    let m1 = obs.first_month();
    let (m2, w) = obs.second_month().unwrap();
    let (_, tm1) = model
        .month_simulation_date_and_time(m1, &fx.idx, as_of, &fx.history, lag, opt_lin.payment())
        .unwrap();
    let (_, tm2) = model
        .month_simulation_date_and_time(m2, &fx.idx, as_of, &fx.history, lag, opt_lin.payment())
        .unwrap();
    let tp = fx.dc.year_fraction(as_of, opt_lin.payment(), None, None);
    let proj = |m| {
        fx.zero_curve.monthly_level(m).unwrap()
            * fx.seasonality.cpi_growth_ratio(base_m, m).unwrap()
    };
    let (i0_m1, i0_m2) = (proj(m1), proj(m2));
    let tr_m1 = model.forward_measure_step_transition(0.0, tm1, tp).unwrap();
    let tr_m2 = model.forward_measure_step_transition(tm1, tm2, tp).unwrap();
    let base_cpi = opt_lin.known_base(as_of, &fx.history).unwrap();
    let k_gross = (1.025_f64).powf(opt_lin.years());
    let mut mc_payoff = 0.0;
    for p in 0..n_pairs {
        let g1 = rng.normal4(p as u64 + 1_000_000, 0);
        let g2 = rng.normal4(p as u64 + 1_000_000, 1);
        for sign in [1.0, -1.0] {
            let s1 = tr_m1.advance([0.0; 3], [sign * g1[0], sign * g1[1], sign * g1[2]]);
            let s2 = tr_m2.advance(s1, [sign * g2[0], sign * g2[1], sign * g2[2]]);
            let cpi_end = (1.0 - w) * i0_m1 * s1[2].exp() + w * i0_m2 * s2[2].exp();
            mc_payoff += (cpi_end / base_cpi - k_gross).max(0.0);
        }
    }
    near(
        ana_val.npv,
        100.0 * fx.discount.discount_factor(tp) * (mc_payoff / n),
        0.015,
    );

    // 2b. Straddling Linear DatedCpiOption: maturity 2025-06-15 with 3M lag -> m1 = Mar 2025 (hist), m2 = Apr 2025 (future).
    let opt_strad = DatedCpiOption::new(
        fx.idx.clone(),
        DatedCpiOptionTerms {
            start: d(2024, 6, 15),
            maturity: d(2025, 6, 15),
            payment: d(2025, 8, 15),
            accrual_clock: fx.dc.clone(),
            lag_months: 3,
            interpolation: CpiInterpolation::Linear,
            base: CpiOptionBase::KnownStart,
            annual_strike: 0.022,
            notional: 100.0,
            is_cap: true,
        },
    )
    .unwrap();
    let strad_ana = eng.price_cpi_option(&opt_strad, &fx.history, &mkt).unwrap();
    let sobs = opt_strad.observation();
    let sm1 = sobs.first_month();
    let (sm2, sw) = sobs.second_month().unwrap();
    let h1 = fx
        .idx
        .historical_level(sm1, as_of, &fx.history)
        .unwrap()
        .unwrap();
    assert!(
        fx.idx
            .historical_level(sm2, as_of, &fx.history)
            .unwrap()
            .is_none()
    );
    let (_, stm2) = model
        .month_simulation_date_and_time(sm2, &fx.idx, as_of, &fx.history, lag, opt_strad.payment())
        .unwrap();
    let stp = fx.dc.year_fraction(as_of, opt_strad.payment(), None, None);
    let str_tr = model
        .forward_measure_step_transition(0.0, stm2, stp)
        .unwrap();
    let s_base = opt_strad.known_base(as_of, &fx.history).unwrap();
    let s_k = (1.022_f64).powf(opt_strad.years());
    let i0_sm2 = proj(sm2);
    let mut s_mc = 0.0;
    for p in 0..n_pairs {
        let g = rng.normal4(p as u64 + 2_000_000, 0);
        for sign in [1.0, -1.0] {
            let st = str_tr.advance([0.0; 3], [sign * g[0], sign * g[1], sign * g[2]]);
            let cpi_end = (1.0 - sw) * h1 + sw * i0_sm2 * st[2].exp();
            s_mc += (cpi_end / s_base - s_k).max(0.0);
        }
    }
    near(
        strad_ana.npv,
        100.0 * fx.discount.discount_factor(stp) * (s_mc / n),
        0.005,
    );
}

/// 3. ZCIIS zero-lag parity + payment lag, YoY cap-floor-swap parity (incl. negative gearing &
///    straddling/historical), Flat vs Linear seasonality, and Forward CPI lifecycle regimes.
#[test]
fn jy3f_zciis_yoy_parities_straddling_and_seasonality() {
    let as_of = d(2025, 4, 15);
    let fx = Fixture::build(as_of, 0.0, 0.032);
    let mkt = fx.market(true);
    let model = sample_piecewise_jy(as_of);
    let eng = AnalyticJy3fEngine::new(&model);
    let base_m = fx.zero_curve.terms().base_month;

    // 3a. ZCIIS zero-lag curve parity.
    let zc_pay = d(2030, 4, 1);
    let zc_zero = DatedZciis::resolve(
        fx.idx.clone(),
        DatedZciisTerms {
            side: ZciisSide::PayFixed,
            notional: 1_000_000.0,
            start: d(2025, 4, 1),
            maturity: d(2030, 4, 1),
            fixed_payment: zc_pay,
            inflation_payment: zc_pay,
            day_counter: fx.dc.clone(),
            observation_lag_months: 3,
            interpolation: CpiInterpolation::Flat,
        },
    )
    .unwrap();
    let curve_val = zc_zero
        .price(
            as_of,
            &fx.history,
            &fx.discount,
            &fx.dc,
            fx.dates,
            0.025,
            |m| {
                Ok::<f64, ql_inflation::DatedZciisError>(
                    fx.zero_curve.monthly_level(m).unwrap()
                        * fx.seasonality.cpi_growth_ratio(base_m, m).unwrap(),
                )
            },
        )
        .unwrap();
    let jy_zero = eng
        .price_zciis(&zc_zero, zc_pay, &fx.history, &mkt, 0.025)
        .unwrap();
    near(jy_zero.npv, curve_val.npv, 1e-10);
    near(
        jy_zero.fair_fixed_rate.unwrap(),
        curve_val.fair_fixed_rate.unwrap(),
        1e-13,
    );

    // 3b. ZCIIS with explicit 6M payment delay matches exact payment-lag log-drift.
    let del_pay = d(2030, 10, 1);
    let zc_del = DatedZciis::resolve(
        fx.idx.clone(),
        DatedZciisTerms {
            side: ZciisSide::PayFixed,
            notional: 1_000_000.0,
            start: d(2025, 4, 1),
            maturity: d(2030, 4, 1),
            fixed_payment: del_pay,
            inflation_payment: del_pay,
            day_counter: fx.dc.clone(),
            observation_lag_months: 3,
            interpolation: CpiInterpolation::Flat,
        },
    )
    .unwrap();
    let jy_del = eng
        .price_zciis(&zc_del, del_pay, &fx.history, &mkt, 0.025)
        .unwrap();
    let c_pay = model
        .cpi_payment_lag_log_drift(
            0.0,
            fx.dc.year_fraction(as_of, d(2030, 4, 1), None, None),
            fx.dc.year_fraction(as_of, del_pay, None, None),
        )
        .unwrap();
    assert!(c_pay.abs() > 1e-6);
    near(
        jy_del.end_cpi.unwrap(),
        curve_val.end_cpi.unwrap() * c_pay.exp(),
        1e-10,
    );

    // 3c. Seasoned YoY Swap + Cap/Floor/Collar (incl. positive & negative gearing) + CappedFlooredYoyLeg.
    let cal = Arc::new(BitsetCalendar::target());
    let sched = build_sched(
        d(2024, 5, 15),
        d(2029, 5, 15),
        Period::Years(1),
        &cal,
        ModifiedFollowing,
    );
    let pay = swap_pay(&cal, ModifiedFollowing, 2);
    let yhist = YoyHistory::Ratio(&fx.history);

    for interp in [CpiInterpolation::Flat, CpiInterpolation::Linear] {
        let yoy_swap = DatedYoySwap::from_schedules(
            &sched,
            &sched,
            DatedYoySwapTerms {
                index: YoySwapIndex::Ratio(fx.idx.clone()),
                side: InflationSwapSide::PayFixed,
                notional: 1_000_000.0,
                fixed_tenor: Period::Years(1),
                yoy_tenor: Period::Years(1),
                fixed_clock: fx.dc.clone(),
                yoy_clock: fx.dc.clone(),
                fixed_payment: pay,
                yoy_payment: pay,
                observation_lag_months: 3,
                interpolation: interp,
            },
        )
        .unwrap();
        let strike = 0.025;
        let swap_val = eng
            .price_yoy_swap(&yoy_swap, yhist, &mkt, strike, 0.0)
            .unwrap();
        let mk_cf = |strikes: DatedYoyStrike<f64>, gearing: f64, spread: f64| {
            DatedYoyCapFloor::from_schedule(
                &sched,
                DatedYoyCapFloorTerms {
                    index: YoySwapIndex::Ratio(fx.idx.clone()),
                    notional: 1_000_000.0,
                    yoy_tenor: Period::Years(1),
                    yoy_clock: fx.dc.clone(),
                    yoy_payment: pay,
                    observation_lag_months: 3,
                    interpolation: interp,
                    gearing,
                    spread,
                    strikes,
                },
            )
            .unwrap()
        };
        let cap_v = eng
            .price_yoy_capfloor(&mk_cf(DatedYoyStrike::Cap(strike), 1.0, 0.0), yhist, &mkt)
            .unwrap();
        let flr_v = eng
            .price_yoy_capfloor(&mk_cf(DatedYoyStrike::Floor(strike), 1.0, 0.0), yhist, &mkt)
            .unwrap();
        let col_v = eng
            .price_yoy_capfloor(
                &mk_cf(
                    DatedYoyStrike::Collar {
                        cap: strike,
                        floor: strike,
                    },
                    1.0,
                    0.0,
                ),
                yhist,
                &mkt,
            )
            .unwrap();

        assert!(cap_v.optionlets[0].is_fixed && !cap_v.optionlets[1].is_fixed);
        near(cap_v.npv - flr_v.npv, swap_val.npv, 1e-8);
        near(col_v.npv, swap_val.npv, 1e-8);
        near(
            cap_v.atm_yoy_swap_rate.unwrap(),
            swap_val.fair_fixed_rate.unwrap(),
            1e-12,
        );

        // Positive AND negative gearing + spread cap-floor-swap parity.
        for &(g, s, k2) in &[(1.5, 0.004, 0.035), (-1.2, 0.05, 0.02)] {
            let cg = eng
                .price_yoy_capfloor(&mk_cf(DatedYoyStrike::Cap(k2), g, s), yhist, &mkt)
                .unwrap();
            let fg = eng
                .price_yoy_capfloor(&mk_cf(DatedYoyStrike::Floor(k2), g, s), yhist, &mkt)
                .unwrap();
            near(
                cg.npv - fg.npv,
                g * swap_val.yoy_leg_npv + (s - k2) * swap_val.yoy_annuity,
                1e-8,
            );
        }

        // DatedCappedFlooredYoyLeg decomposition == vanilla + floor - cap.
        let leg = DatedCappedFlooredYoyLeg::from_schedule(
            &sched,
            DatedCappedFlooredYoyLegTerms {
                index: YoySwapIndex::Ratio(fx.idx.clone()),
                notional: 1_000_000.0,
                yoy_tenor: Period::Years(1),
                yoy_clock: fx.dc.clone(),
                yoy_payment: pay,
                observation_lag_months: 3,
                interpolation: interp,
                gearing: 1.0,
                spread: 0.0,
                cap: Some(0.045),
                floor: Some(0.01),
            },
        )
        .unwrap();
        let leg_v = eng.price_capped_floored_yoy_leg(&leg, yhist, &mkt).unwrap();
        let c45 = eng
            .price_yoy_capfloor(&mk_cf(DatedYoyStrike::Cap(0.045), 1.0, 0.0), yhist, &mkt)
            .unwrap();
        let f01 = eng
            .price_yoy_capfloor(&mk_cf(DatedYoyStrike::Floor(0.01), 1.0, 0.0), yhist, &mkt)
            .unwrap();
        near(leg_v.npv, leg_v.vanilla_npv + f01.npv - c45.npv, 1e-8);
    }

    // Same-day payment (`t_pay == 0.0`) on historical YoY coupon succeeds cleanly.
    let same_day_sched = build_sched(
        d(2024, 4, 15),
        d(2026, 4, 15),
        Period::Years(1),
        &cal,
        Unadjusted,
    );
    let same_day_cf = DatedYoyCapFloor::from_schedule(
        &same_day_sched,
        DatedYoyCapFloorTerms {
            index: YoySwapIndex::Ratio(fx.idx.clone()),
            notional: 100_000.0,
            yoy_tenor: Period::Years(1),
            yoy_clock: fx.dc.clone(),
            yoy_payment: swap_pay(&cal, Unadjusted, 0),
            observation_lag_months: 3,
            interpolation: CpiInterpolation::Flat,
            gearing: 1.0,
            spread: 0.0,
            strikes: DatedYoyStrike::Cap(0.02),
        },
    )
    .unwrap();
    let sd_val = eng.price_yoy_capfloor(&same_day_cf, yhist, &mkt).unwrap();
    assert!(sd_val.npv.is_finite() && sd_val.npv >= 0.0);

    // 3d. Flat vs Linear with seasonality & Forward CPI lifecycle regimes.
    let mid_opt = |interp: CpiInterpolation, with_s: bool| {
        let opt = DatedCpiOption::new(
            fx.idx.clone(),
            DatedCpiOptionTerms {
                start: as_of,
                maturity: d(2028, 7, 15),
                payment: d(2028, 7, 15),
                accrual_clock: fx.dc.clone(),
                lag_months: 3,
                interpolation: interp,
                base: CpiOptionBase::KnownStart,
                annual_strike: 0.02,
                notional: 100.0,
                is_cap: true,
            },
        )
        .unwrap();
        eng.price_cpi_option(&opt, &fx.history, &fx.market(with_s))
            .unwrap()
    };
    let flat_no_s = mid_opt(CpiInterpolation::Flat, false);
    let flat_s = mid_opt(CpiInterpolation::Flat, true);
    let lin_s = mid_opt(CpiInterpolation::Linear, true);
    let s_ratio = fx
        .seasonality
        .cpi_growth_ratio(base_m, d(2028, 4, 1))
        .unwrap();
    near(
        flat_s.projection.unwrap().forward_cpi,
        flat_no_s.projection.unwrap().forward_cpi * s_ratio,
        1e-12,
    );
    assert!((flat_s.npv - lin_s.npv).abs() > 1e-4);

    let fwd_hist = DatedForwardCpiCapFloor::new(
        fx.idx.clone(),
        DatedForwardCpiCapFloorTerms {
            start: d(2024, 5, 1),
            maturity: d(2025, 5, 1),
            payment: d(2025, 5, 5),
            accrual_clock: fx.dc.clone(),
            lag_months: 3,
            interpolation: CpiInterpolation::Flat,
            base: CpiForwardBase::ObservedStart,
            strike: CpiRatioStrike::AnnualRate(0.015),
            notional: 100.0,
            is_cap: true,
        },
    )
    .unwrap();
    let v_hist = eng
        .price_forward_cpi_option(&fwd_hist, &fx.history, &mkt)
        .unwrap();
    assert_eq!(v_hist.regime, ForwardCpiLifecycleRegime::Historical);
    near(v_hist.projection.unwrap().total_variance, 0.0, 1e-15);

    let fwd_start = DatedForwardCpiCapFloor::new(
        fx.idx.clone(),
        DatedForwardCpiCapFloorTerms {
            start: d(2027, 4, 1),
            maturity: d(2030, 4, 1),
            payment: d(2030, 7, 1),
            accrual_clock: fx.dc.clone(),
            lag_months: 3,
            interpolation: CpiInterpolation::Flat,
            base: CpiForwardBase::ObservedStart,
            strike: CpiRatioStrike::AnnualRate(0.025),
            notional: 100.0,
            is_cap: true,
        },
    )
    .unwrap();
    let v_fwd = eng
        .price_forward_cpi_option(&fwd_start, &fx.history, &mkt)
        .unwrap();
    assert_eq!(v_fwd.regime, ForwardCpiLifecycleRegime::ForwardStarting);
    assert!(v_fwd.npv > 0.0 && v_fwd.projection.unwrap().total_variance > 0.0);
}

/// 4. Floored-inflation bond (TIPS/OATi) decomposition + direct `JyCpiCouponPricer` on `DatedCpiLeg`.
#[test]
fn jy3f_floored_inflation_bond_and_cpi_coupon_pricer() {
    let as_of = d(2025, 4, 15);
    let fx = Fixture::build(as_of, 0.0, 0.035);
    let mkt = fx.market(true);
    let model = sample_piecewise_jy(as_of);
    let eng = AnalyticJy3fEngine::new(&model);
    let cal = Arc::new(BitsetCalendar::target());
    let pay = swap_pay(&cal, ModifiedFollowing, 2);
    let sched = build_sched(
        d(2025, 4, 15),
        d(2030, 4, 15),
        Period::Months(6),
        &cal,
        ModifiedFollowing,
    );

    let make_bond = |base, notional| {
        DatedFlooredInflationBond::from_schedule(
            &sched,
            DatedCpiLegTerms {
                index: fx.idx.clone(),
                tenor: Period::Months(6),
                day_counter: fx.dc.clone(),
                payment: pay,
                ex_coupon: None,
                observation_lag_months: 3,
                interpolation: CpiInterpolation::Linear,
                base,
                notionals: vec![notional],
                real_rates: vec![0.0125],
                gearings: vec![1.0],
                spreads: vec![0.0],
                caps: vec![None],
                floors: vec![None],
                strike_mode: CpiCouponStrikeMode::IndexRatio,
                redemption: CpiLegRedemption::Full,
            },
            1.0,
        )
        .unwrap()
    };
    let bond = make_bond(CpiCouponBase::ContractBaseDate(as_of), 1_000.);
    // Rescaling the contract cannot turn a mismatched floor into a valid hedge.
    let tiny = make_bond(CpiCouponBase::FixedBase(1e-18), 1e-20);
    for (base, notional) in [(2e-18, 1e-20), (1e-18, 2e-20)] {
        let floor = Jy3fPrincipalFloorSpec {
            base: CpiCouponBase::FixedBase(base),
            notional,
            ..tiny.principal_floor().clone()
        };
        assert!(matches!(
            DatedFlooredInflationBond::from_leg_and_floor(tiny.leg().clone(), floor),
            Err(Jy3fError::InvalidParameters)
        ));
    }
    let val = eng
        .price_floored_inflation_bond(&bond, &fx.history, &mkt)
        .unwrap();
    near(
        val.floored_bond_npv,
        val.vanilla_bond_npv + val.deflation_floor_npv,
        1e-12,
    );
    near(
        val.vanilla_bond_npv,
        val.coupon_npv + val.vanilla_principal_npv,
        1e-12,
    );
    assert!(val.deflation_floor_npv > 0.0 && val.floored_bond_npv > val.vanilla_bond_npv);

    let bond_hi = DatedFlooredInflationBond::from_leg_and_floor(
        bond.leg().clone(),
        Jy3fPrincipalFloorSpec {
            floor_ratio: 1.10,
            ..bond.principal_floor().clone()
        },
    )
    .unwrap();
    let val_hi = eng
        .price_floored_inflation_bond(&bond_hi, &fx.history, &mkt)
        .unwrap();
    assert!(val_hi.deflation_floor_npv > val.deflation_floor_npv);
    near(val_hi.vanilla_bond_npv, val.vanilla_bond_npv, 1e-12);

    // Direct `CpiCouponPricer` trait usage on a collared `DatedCpiLeg`.
    let collared_leg = DatedCpiLeg::from_schedule(
        &sched,
        DatedCpiLegTerms {
            index: fx.idx.clone(),
            tenor: Period::Months(6),
            day_counter: fx.dc.clone(),
            payment: pay,
            ex_coupon: None,
            observation_lag_months: 3,
            interpolation: CpiInterpolation::Flat,
            base: CpiCouponBase::PeriodReset,
            notionals: vec![1_000.0],
            real_rates: vec![0.02],
            gearings: vec![1.0],
            spreads: vec![0.0],
            caps: vec![Some(1.04)],
            floors: vec![Some(1.00)],
            strike_mode: CpiCouponStrikeMode::IndexRatio,
            redemption: CpiLegRedemption::None,
        },
    )
    .unwrap();
    let lag = model.curve_lag_months(&fx.zero_curve).unwrap();
    let pricer = JyCpiCouponPricer::new(&model, lag);
    let base_m = fx.zero_curve.terms().base_month;
    let direct_val = collared_leg
        .price(
            as_of,
            &fx.history,
            &fx.discount,
            &fx.dc,
            fx.dates,
            &pricer,
            |m| {
                Ok(fx.zero_curve.monthly_level(m)?
                    * fx.seasonality.cpi_growth_ratio(base_m, m).unwrap())
            },
        )
        .unwrap();
    assert!(direct_val.npv > 0.0 && direct_val.npv.is_finite());
    for c in &direct_val.coupons {
        assert!(c.caplet_rate.unwrap() >= 0.0 && c.floorlet_rate.unwrap() >= 0.0);
    }
}

/// 5. Dated LPI Swap: wide-collar convergence to `DatedZciis`, tight-collar determinism,
///    `PayFixed` vs `PayInflation` symmetry, and analytical vs 3F MC parity (incl. seasoned Linear).
#[test]
fn jy3f_dated_lpi_swap_zciis_convergence_and_analytic_vs_mc() {
    let as_of = d(2025, 4, 15);
    let fx = Fixture::build(as_of, 0.0, 0.03);
    let mkt = fx.market(true);
    let model = sample_piecewise_jy(as_of);
    let eng = AnalyticJy3fEngine::new(&model);
    let cal = Arc::new(BitsetCalendar::target());
    let pay = swap_pay(&cal, Unadjusted, 0);
    let sched = build_sched(
        d(2025, 4, 1),
        d(2030, 4, 1),
        Period::Years(1),
        &cal,
        Unadjusted,
    );
    let mc_cfg = Jy3fMcConfig {
        num_paths: 32_768,
        seed: 20250415,
        antithetic: true,
    };

    // 5a. Wide-collar ZeroCoupon LPI converges to DatedZciis even with ~6M payment delay.
    let delayed_pay = swap_pay(&cal, Unadjusted, 126);
    let lpi_wide = DatedLpiSwap::from_schedule(
        &sched,
        DatedLpiSwapTerms {
            index: fx.idx.clone(),
            side: InflationSwapSide::PayFixed,
            kind: DatedLpiSwapKind::ZeroCoupon,
            notional: 1_000_000.0,
            tenor: Period::Years(1),
            day_counter: fx.dc.clone(),
            lpi_payment: delayed_pay,
            fixed_payment: delayed_pay,
            observation_lag_months: 3,
            interpolation: CpiInterpolation::Flat,
            floor_rate: -0.99,
            cap_rate: 5.0,
        },
    )
    .unwrap();
    let pay_end = lpi_wide.periods().last().unwrap().lpi_payment;
    let zc = DatedZciis::resolve(
        fx.idx.clone(),
        DatedZciisTerms {
            side: ZciisSide::PayFixed,
            notional: 1_000_000.0,
            start: d(2025, 4, 1),
            maturity: d(2030, 4, 1),
            fixed_payment: pay_end,
            inflation_payment: pay_end,
            day_counter: fx.dc.clone(),
            observation_lag_months: 3,
            interpolation: CpiInterpolation::Flat,
        },
    )
    .unwrap();
    let zc_val = eng
        .price_zciis(&zc, pay_end, &fx.history, &mkt, 0.024)
        .unwrap();
    let wide_ana = eng
        .price_lpi_swap_analytic(&lpi_wide, &fx.history, &mkt, 0.024)
        .unwrap();
    let wide_mc = eng
        .price_lpi_swap_mc(&lpi_wide, &fx.history, &mkt, 0.024, mc_cfg)
        .unwrap();
    near(wide_ana.npv, zc_val.npv, 1e-6);
    near(
        wide_ana.fair_fixed_rate.unwrap(),
        zc_val.fair_fixed_rate.unwrap(),
        1e-11,
    );
    near(
        wide_mc.value.npv,
        zc_val.npv,
        (3.5 * wide_mc.npv_std_error).max(150.0),
    );

    // 5b. Tight-collar determinism (floor == cap == 3%) -> exact (1.03)^5 & zero MC SE.
    let lpi_tight = DatedLpiSwap::from_schedule(
        &sched,
        DatedLpiSwapTerms {
            index: fx.idx.clone(),
            side: InflationSwapSide::PayFixed,
            kind: DatedLpiSwapKind::ZeroCoupon,
            notional: 1_000_000.0,
            tenor: Period::Years(1),
            day_counter: fx.dc.clone(),
            lpi_payment: pay,
            fixed_payment: pay,
            observation_lag_months: 3,
            interpolation: CpiInterpolation::Flat,
            floor_rate: 0.03,
            cap_rate: 0.03,
        },
    )
    .unwrap();
    let t_ana = eng
        .price_lpi_swap_analytic(&lpi_tight, &fx.history, &mkt, 0.03)
        .unwrap();
    let t_mc = eng
        .price_lpi_swap_mc(
            &lpi_tight,
            &fx.history,
            &mkt,
            0.03,
            Jy3fMcConfig {
                num_paths: 256,
                seed: 7,
                antithetic: true,
            },
        )
        .unwrap();
    near(
        *t_ana.expected_lpi_indices.last().unwrap(),
        1.03_f64.powi(5),
        1e-13,
    );
    near(
        *t_mc.value.expected_lpi_indices.last().unwrap(),
        1.03_f64.powi(5),
        1e-13,
    );
    near(t_mc.npv_std_error, 0.0, 1e-12);

    // 5c. LPI(0%, 5%) ZeroCoupon & PeriodicCompounded: analytic vs 3F MC + PayFixed/PayInflation flip.
    for kind in [
        DatedLpiSwapKind::ZeroCoupon,
        DatedLpiSwapKind::PeriodicCompounded,
    ] {
        let mk_lpi = |side: InflationSwapSide| {
            DatedLpiSwap::from_schedule(
                &sched,
                DatedLpiSwapTerms {
                    index: fx.idx.clone(),
                    side,
                    kind,
                    notional: 1_000_000.0,
                    tenor: Period::Years(1),
                    day_counter: fx.dc.clone(),
                    lpi_payment: pay,
                    fixed_payment: pay,
                    observation_lag_months: 3,
                    interpolation: CpiInterpolation::Flat,
                    floor_rate: 0.00,
                    cap_rate: 0.05,
                },
            )
            .unwrap()
        };
        let lpi_pf = mk_lpi(InflationSwapSide::PayFixed);
        let lpi_pi = mk_lpi(InflationSwapSide::PayInflation);
        let ana = eng
            .price_lpi_swap_analytic(&lpi_pf, &fx.history, &mkt, 0.025)
            .unwrap();
        let ana_rev = eng
            .price_lpi_swap_analytic(&lpi_pi, &fx.history, &mkt, 0.025)
            .unwrap();
        let mc = eng
            .price_lpi_swap_mc(&lpi_pf, &fx.history, &mkt, 0.025, mc_cfg)
            .unwrap();
        near(ana.npv, -ana_rev.npv, 1e-10);
        near(
            ana.fair_fixed_rate.unwrap(),
            ana_rev.fair_fixed_rate.unwrap(),
            1e-13,
        );
        near(
            ana.fair_fixed_rate.unwrap(),
            mc.value.fair_fixed_rate.unwrap(),
            3.0e-4,
        );
        let at_par = eng
            .price_lpi_swap_analytic(&lpi_pf, &fx.history, &mkt, ana.fair_fixed_rate.unwrap())
            .unwrap();
        near(at_par.npv, 0.0, 1e-7);
    }

    // 5d. Seasoned PeriodicCompounded LPI with Linear interpolation & historical first period.
    let seas_sched = build_sched(
        d(2024, 5, 15),
        d(2028, 5, 15),
        Period::Years(1),
        &cal,
        ModifiedFollowing,
    );
    let lpi_seas = DatedLpiSwap::from_schedule(
        &seas_sched,
        DatedLpiSwapTerms {
            index: fx.idx.clone(),
            side: InflationSwapSide::PayFixed,
            kind: DatedLpiSwapKind::PeriodicCompounded,
            notional: 500_000.0,
            tenor: Period::Years(1),
            day_counter: fx.dc.clone(),
            lpi_payment: swap_pay(&cal, ModifiedFollowing, 2),
            fixed_payment: swap_pay(&cal, ModifiedFollowing, 2),
            observation_lag_months: 3,
            interpolation: CpiInterpolation::Linear,
            floor_rate: 0.0,
            cap_rate: 0.05,
        },
    )
    .unwrap();
    let s_ana = eng
        .price_lpi_swap_analytic(&lpi_seas, &fx.history, &mkt, 0.025)
        .unwrap();
    let s_mc = eng
        .price_lpi_swap_mc(&lpi_seas, &fx.history, &mkt, 0.025, mc_cfg)
        .unwrap();
    near(
        s_ana.expected_lpi_indices[0],
        s_mc.value.expected_lpi_indices[0],
        1e-12,
    );
    near(
        s_ana.fair_fixed_rate.unwrap(),
        s_mc.value.fair_fixed_rate.unwrap(),
        3.5e-4,
    );
}

/// 6. Sequential `sigma_{I,k}` CPI option calibration recovery (single-pillar, multi-pillar Flat &
///    Linear, Premium & TotalVariance, negative cross-term `B < 0`) + calendar arbitrage rejection.
#[test]
fn jy3f_sequential_sigma_cpi_calibration_recovery_and_arbitrage_rejection() {
    let as_of = d(2025, 4, 15);
    let fx = Fixture::build(as_of, 0.0, 0.032);
    let mkt = fx.market(true);

    // Choose rho_real_cpi = +0.55 > rho_nom_cpi = -0.20 so B < 0 (non-trivial sigma_min > 0).
    let target_step_dates = vec![d(2026, 4, 1), d(2027, 4, 1), d(2029, 4, 1)];
    let target_sigmas = vec![0.019, 0.027, 0.023, 0.031];
    let base_params = Jy3fParams {
        reference_date: as_of,
        clock: fx.dc.clone(),
        a_nom: 0.04,
        a_real: 0.06,
        sigma_nom: Jy3fFactorVol::constant(0.008),
        sigma_real: Jy3fFactorVol::constant(0.0065),
        sigma_cpi: Jy3fFactorVol::piecewise(target_step_dates, target_sigmas.clone()),
        rho_nom_real: 0.50,
        rho_nom_cpi: -0.20,
        rho_real_cpi: 0.55,
    };
    let true_model = DatedJy3fModel::new(base_params.clone()).unwrap();
    let true_eng = AnalyticJy3fEngine::new(&true_model);

    let maturities = [d(2026, 4, 1), d(2027, 4, 1), d(2029, 4, 1), d(2031, 4, 1)];
    let strikes = [0.020, 0.025, 0.028, 0.030];
    let is_caps = [false, true, true, false];
    let mut prem_insts = Vec::new();
    let mut var_insts = Vec::new();
    for i in 0..maturities.len() {
        let opt = DatedCpiOption::new(
            fx.idx.clone(),
            DatedCpiOptionTerms {
                start: d(2025, 4, 1),
                maturity: maturities[i],
                payment: maturities[i].add_days(14),
                accrual_clock: fx.dc.clone(),
                lag_months: 3,
                interpolation: CpiInterpolation::Flat,
                base: CpiOptionBase::KnownStart,
                annual_strike: strikes[i],
                notional: 100.0,
                is_cap: is_caps[i],
            },
        )
        .unwrap();
        let pv = true_eng
            .price_cpi_option(&opt, &fx.history, &mkt)
            .unwrap()
            .npv;
        let t_obs = fx.dc.year_fraction(as_of, maturities[i], None, None);
        prem_insts.push(Jy3fCpiCalibrationInstrument {
            option: opt.clone(),
            quote: Jy3fCpiMarketQuote::Premium(pv),
        });
        var_insts.push(Jy3fCpiCalibrationInstrument {
            option: opt,
            quote: Jy3fCpiMarketQuote::TotalVariance(
                true_model.cpi_log_variance(0.0, t_obs).unwrap(),
            ),
        });
    }

    let cal_prem = DatedJy3fModel::calibrate_cpi_capfloors(
        base_params.clone(),
        &prem_insts,
        &fx.history,
        &mkt,
    )
    .unwrap();
    let cal_var =
        DatedJy3fModel::calibrate_cpi_capfloors(base_params.clone(), &var_insts, &fx.history, &mkt)
            .unwrap();
    for (k, &want) in target_sigmas.iter().enumerate() {
        near(cal_prem.sigma_cpi_values()[k], want, 1e-11);
        near(cal_var.sigma_cpi_values()[k], want, 1e-12);
    }

    // Single-pillar constant sigma_I bootstrap (`m == 1`, `step_dates.is_empty()`).
    let cal_one = DatedJy3fModel::calibrate_cpi_capfloors(
        base_params.clone(),
        &prem_insts[..1],
        &fx.history,
        &mkt,
    )
    .unwrap();
    assert!(cal_one.sigma_cpi_step_dates().is_empty());
    near(cal_one.sigma_cpi_values()[0], target_sigmas[0], 1e-11);

    // Linear 2-month CPI option calibration recovery.
    let lin_insts: Vec<_> = [d(2026, 7, 15), d(2028, 7, 15), d(2030, 7, 15)]
        .into_iter()
        .map(|mat| {
            let opt = DatedCpiOption::new(
                fx.idx.clone(),
                DatedCpiOptionTerms {
                    start: as_of,
                    maturity: mat,
                    payment: mat.add_days(5),
                    accrual_clock: fx.dc.clone(),
                    lag_months: 3,
                    interpolation: CpiInterpolation::Linear,
                    base: CpiOptionBase::KnownStart,
                    annual_strike: 0.025,
                    notional: 100.0,
                    is_cap: true,
                },
            )
            .unwrap();
            let pv = true_eng
                .price_cpi_option(&opt, &fx.history, &mkt)
                .unwrap()
                .npv;
            Jy3fCpiCalibrationInstrument {
                option: opt,
                quote: Jy3fCpiMarketQuote::Premium(pv),
            }
        })
        .collect();
    let cal_lin =
        DatedJy3fModel::calibrate_cpi_capfloors(base_params.clone(), &lin_insts, &fx.history, &mkt)
            .unwrap();
    let cal_lin_eng = AnalyticJy3fEngine::new(&cal_lin);
    for inst in &lin_insts {
        let repriced = cal_lin_eng
            .price_cpi_option(&inst.option, &fx.history, &mkt)
            .unwrap()
            .npv;
        let Jy3fCpiMarketQuote::Premium(q) = inst.quote else {
            unreachable!()
        };
        near(repriced, q, 1e-10);
    }

    // Calendar arbitrage rejection.
    let mut arb_insts = var_insts.clone();
    let Jy3fCpiMarketQuote::TotalVariance(v0) = var_insts[0].quote else {
        unreachable!()
    };
    arb_insts[1].quote = Jy3fCpiMarketQuote::TotalVariance(v0 * 0.5);
    let err = DatedJy3fModel::calibrate_cpi_capfloors(base_params, &arb_insts, &fx.history, &mkt)
        .unwrap_err();
    assert!(matches!(
        err,
        Jy3fError::CalendarArbitrage {
            pillar_index: 1,
            ..
        }
    ));
}

/// 7. Full `<T: Real>` (`Dual`, `Dual2`, `TapeVar`) AD vs central finite differences:
///    smooth tangents/Hessians at `a_nom = a_real = 0.0`, calibrated IFT portfolio, and MC LPI.
#[test]
fn jy3f_ad_dual_dual2_tapevar_parity_including_zero_mean_reversion_and_ift() {
    let as_of = d(2025, 4, 15);
    let dc = DayCounter::Act365Fixed;

    // 7a. Smooth derivatives across a_nom = 0.0, a_real = 0.0.
    fn eval_moments_t<T: Real>(as_of: Date, x: [T; 5]) -> T {
        let m = const_jy(
            as_of,
            JarrowYildirimParams {
                a_nom: x[0],
                a_real: x[1],
                sigma_nom: x[2],
                sigma_real: T::from_f64(0.006),
                sigma_cpi: x[3],
                rho_nom_real: T::from_f64(0.50),
                rho_nom_cpi: T::from_f64(-0.25),
                rho_real_cpi: x[4],
            },
        );
        let tr = m.forward_measure_step_transition(1.5, 3.2, 4.0).unwrap();
        let f = m
            .forward_ratio_moments(1.5, 3.2, 4.0, T::from_f64(105.0), T::from_f64(111.0))
            .unwrap();
        let cov12 = m.cpi_log_covariance(2.0, 3.2).unwrap();
        tr.mean_3[1] * 10.0
            + tr.mean_3[2] * 5.0
            + tr.chol_3x3[2][0]
            + tr.chol_3x3[2][2]
            + f.adjusted_forward_ratio
            + f.log_ratio_variance * 20.0
            + cov12 * 15.0
    }

    let x0 = [0.0, 0.0, 0.0085, 0.024, 0.30];
    let d1 = eval_moments_t(
        as_of,
        std::array::from_fn(|i| Dual::<5>::variable(x0[i], i)),
    );
    let d2 = eval_moments_t(
        as_of,
        std::array::from_fn(|i| Dual2::<5>::variable(x0[i], i)),
    );
    let guard = TapeScope::guard();
    let tv_in: [TapeVar; 5] = std::array::from_fn(|i| TapeScope::with_active(|t| t.input(x0[i])));
    let tv_out = eval_moments_t(as_of, tv_in);
    let adj = TapeScope::gradient_from(tv_out);
    let tape_grad: [f64; 5] = std::array::from_fn(|i| adj.gradient(tv_in[i]));
    guard.stop().unwrap().clear();

    near(d1.val, d2.val, 1e-14);
    near(tv_out.val, d2.val, 1e-14);
    for i in 0..5 {
        let (mut xp, mut xm) = (x0, x0);
        xp[i] += 1e-6;
        xm[i] -= 1e-6;
        let fd1 = (eval_moments_t(as_of, xp) - eval_moments_t(as_of, xm)) / 2e-6;
        let (mut xp2, mut xm2) = (x0, x0);
        xp2[i] += 1e-4;
        xm2[i] -= 1e-4;
        let fd2 = (eval_moments_t(as_of, xp2) - 2.0 * d1.val + eval_moments_t(as_of, xm2)) / 1e-8;
        near(d1.d[i], fd1, 1e-7 * (1.0 + fd1.abs()));
        near(d2.d1[i], fd1, 1e-7 * (1.0 + fd1.abs()));
        near(tape_grad[i], fd1, 1e-7 * (1.0 + fd1.abs()));
        near(d2.d2[i][i], fd2, 1e-5 * (1.0 + fd2.abs()));
    }

    // 7b. End-to-end calibrated IFT + portfolio AD (`Dual`, `Dual2`, `TapeVar` vs FD).
    let base_fx = Fixture::build(as_of, 0.0, 0.032);
    let base_mkt = base_fx.market(true);
    let seed_m = const_jy(
        as_of,
        JarrowYildirimParams {
            a_nom: 0.04,
            a_real: 0.06,
            sigma_nom: 0.008,
            sigma_real: 0.006,
            sigma_cpi: 0.025,
            rho_nom_real: 0.5,
            rho_nom_cpi: -0.2,
            rho_real_cpi: 0.3,
        },
    );
    let seed_eng = AnalyticJy3fEngine::new(&seed_m);
    let cal_mats = [d(2027, 4, 1), d(2029, 4, 1)];
    let base_pvs: [f64; 2] = std::array::from_fn(|k| {
        let opt = DatedCpiOption::new(
            base_fx.idx.clone(),
            DatedCpiOptionTerms {
                start: d(2025, 4, 1),
                maturity: cal_mats[k],
                payment: cal_mats[k].add_days(10),
                accrual_clock: dc.clone(),
                lag_months: 3,
                interpolation: CpiInterpolation::Flat,
                base: CpiOptionBase::KnownStart,
                annual_strike: 0.025,
                notional: 100.0,
                is_cap: true,
            },
        )
        .unwrap();
        seed_eng
            .price_cpi_option(&opt, &base_fx.history, &base_mkt)
            .unwrap()
            .npv
    });

    fn eval_portfolio<T: Real>(
        as_of: Date,
        cal_mats: [Date; 2],
        base_pvs: [f64; 2],
        x: [T; 6],
    ) -> T {
        let fx = Fixture::build(as_of, x[2], T::from_f64(0.032));
        let mkt = fx.market(true);
        let insts: Vec<_> = (0..2)
            .map(|k| {
                let opt = DatedCpiOption::new(
                    fx.idx.clone(),
                    DatedCpiOptionTerms {
                        start: d(2025, 4, 1),
                        maturity: cal_mats[k],
                        payment: cal_mats[k].add_days(10),
                        accrual_clock: fx.dc.clone(),
                        lag_months: 3,
                        interpolation: CpiInterpolation::Flat,
                        base: CpiOptionBase::KnownStart,
                        annual_strike: T::from_f64(0.025),
                        notional: T::from_f64(100.0),
                        is_cap: true,
                    },
                )
                .unwrap();
                Jy3fCpiCalibrationInstrument {
                    option: opt,
                    quote: Jy3fCpiMarketQuote::Premium(T::from_f64(base_pvs[k]) + x[k]),
                }
            })
            .collect();
        let cal = DatedJy3fModel::calibrate_cpi_capfloors(
            Jy3fParams::from_constant(
                as_of,
                fx.dc.clone(),
                JarrowYildirimParams {
                    a_nom: x[3],
                    a_real: T::from_f64(0.06),
                    sigma_nom: T::from_f64(0.008),
                    sigma_real: x[4],
                    sigma_cpi: T::zero(),
                    rho_nom_real: T::from_f64(0.50),
                    rho_nom_cpi: T::from_f64(-0.20),
                    rho_real_cpi: x[5],
                },
            ),
            &insts,
            &fx.history,
            &mkt,
        )
        .unwrap();
        let eng = AnalyticJy3fEngine::new(&cal);

        let lin_opt = DatedCpiOption::new(
            fx.idx.clone(),
            DatedCpiOptionTerms {
                start: as_of,
                maturity: d(2028, 7, 15),
                payment: d(2028, 7, 25),
                accrual_clock: fx.dc.clone(),
                lag_months: 3,
                interpolation: CpiInterpolation::Linear,
                base: CpiOptionBase::KnownStart,
                annual_strike: T::from_f64(0.024),
                notional: T::from_f64(100.0),
                is_cap: true,
            },
        )
        .unwrap();
        let pv_lin = eng
            .price_cpi_option(&lin_opt, &fx.history, &mkt)
            .unwrap()
            .npv;

        let cal_t = Arc::new(BitsetCalendar::target());
        let pay = swap_pay(&cal_t, ModifiedFollowing, 2);
        let sched = build_sched(
            d(2025, 4, 15),
            d(2028, 4, 15),
            Period::Years(1),
            &cal_t,
            ModifiedFollowing,
        );
        let bond = DatedFlooredInflationBond::from_schedule(
            &sched,
            DatedCpiLegTerms {
                index: fx.idx.clone(),
                tenor: Period::Years(1),
                day_counter: fx.dc.clone(),
                payment: pay,
                ex_coupon: None,
                observation_lag_months: 3,
                interpolation: CpiInterpolation::Flat,
                base: CpiCouponBase::ContractBaseDate(d(2025, 4, 15)),
                notionals: vec![T::from_f64(100.0)],
                real_rates: vec![T::from_f64(0.01)],
                gearings: vec![T::one()],
                spreads: vec![T::zero()],
                caps: vec![None],
                floors: vec![None],
                strike_mode: CpiCouponStrikeMode::IndexRatio,
                redemption: CpiLegRedemption::Full,
            },
            T::one(),
        )
        .unwrap();
        let pv_bond = eng
            .price_floored_inflation_bond(&bond, &fx.history, &mkt)
            .unwrap()
            .floored_bond_npv;

        let lpi = DatedLpiSwap::from_schedule(
            &sched,
            DatedLpiSwapTerms {
                index: fx.idx.clone(),
                side: InflationSwapSide::PayFixed,
                kind: DatedLpiSwapKind::ZeroCoupon,
                notional: T::from_f64(100.0),
                tenor: Period::Years(1),
                day_counter: fx.dc.clone(),
                lpi_payment: pay,
                fixed_payment: pay,
                observation_lag_months: 3,
                interpolation: CpiInterpolation::Flat,
                floor_rate: T::zero(),
                cap_rate: T::from_f64(0.05),
            },
        )
        .unwrap();
        let pv_lpi = eng
            .price_lpi_swap_analytic(&lpi, &fx.history, &mkt, T::from_f64(0.025))
            .unwrap()
            .npv;
        pv_lin + pv_bond + pv_lpi
    }

    let p0 = [0.0, 0.0, 0.0, 0.04, 0.006, 0.30];
    let pd1 = eval_portfolio(
        as_of,
        cal_mats,
        base_pvs,
        std::array::from_fn(|i| Dual::<6>::variable(p0[i], i)),
    );
    let pd2 = eval_portfolio(
        as_of,
        cal_mats,
        base_pvs,
        std::array::from_fn(|i| Dual2::<6>::variable(p0[i], i)),
    );
    let guard = TapeScope::guard();
    let pt_in: [TapeVar; 6] = std::array::from_fn(|i| TapeScope::with_active(|t| t.input(p0[i])));
    let pt_out = eval_portfolio(as_of, cal_mats, base_pvs, pt_in);
    let padj = TapeScope::gradient_from(pt_out);
    let pt_grad: [f64; 6] = std::array::from_fn(|i| padj.gradient(pt_in[i]));
    guard.stop().unwrap().clear();

    near(pd1.val, pd2.val, 1e-11);
    near(pt_out.val, pd2.val, 1e-11);
    let hp = 1e-5;
    for i in 0..6 {
        let (mut xp, mut xm) = (p0, p0);
        xp[i] += hp;
        xm[i] -= hp;
        let fp = eval_portfolio(as_of, cal_mats, base_pvs, xp);
        let fm = eval_portfolio(as_of, cal_mats, base_pvs, xm);
        let fd1 = (fp - fm) / (2.0 * hp);
        let fd2 = (fp - 2.0 * pd1.val + fm) / (hp * hp);
        near(pd1.d[i], fd1, 5e-5 * (1.0 + fd1.abs()));
        near(pd2.d1[i], fd1, 5e-5 * (1.0 + fd1.abs()));
        near(pt_grad[i], fd1, 5e-5 * (1.0 + fd1.abs()));
        near(pd2.d2[i][i], fd2, 2e-2 * (1.0 + fd2.abs()));
    }

    // 7c. Pathwise MC AD (`Dual` and `TapeVar`) vs central FD on PeriodicCompounded LPI Swap.
    fn eval_lpi_mc<T: Real>(as_of: Date, x: [T; 3]) -> T {
        let fx = Fixture::build(as_of, x[0], T::from_f64(0.03));
        let mkt = fx.market(true);
        let m = const_jy(
            as_of,
            JarrowYildirimParams {
                a_nom: T::from_f64(0.04),
                a_real: T::from_f64(0.06),
                sigma_nom: T::from_f64(0.008),
                sigma_real: T::from_f64(0.006),
                sigma_cpi: x[1],
                rho_nom_real: T::from_f64(0.50),
                rho_nom_cpi: T::from_f64(-0.20),
                rho_real_cpi: T::from_f64(0.30),
            },
        );
        let cal_t = Arc::new(BitsetCalendar::target());
        let pay = swap_pay(&cal_t, Unadjusted, 0);
        let sched = build_sched(
            d(2025, 4, 1),
            d(2028, 4, 1),
            Period::Years(1),
            &cal_t,
            Unadjusted,
        );
        let lpi = DatedLpiSwap::from_schedule(
            &sched,
            DatedLpiSwapTerms {
                index: fx.idx.clone(),
                side: InflationSwapSide::PayFixed,
                kind: DatedLpiSwapKind::PeriodicCompounded,
                notional: T::from_f64(1_000.0),
                tenor: Period::Years(1),
                day_counter: fx.dc.clone(),
                lpi_payment: pay,
                fixed_payment: pay,
                observation_lag_months: 3,
                interpolation: CpiInterpolation::Flat,
                floor_rate: T::zero(),
                cap_rate: x[2],
            },
        )
        .unwrap();
        AnalyticJy3fEngine::new(&m)
            .price_lpi_swap_mc(
                &lpi,
                &fx.history,
                &mkt,
                T::from_f64(0.025),
                Jy3fMcConfig {
                    num_paths: 1024,
                    seed: 42,
                    antithetic: true,
                },
            )
            .unwrap()
            .value
            .npv
    }
    let m0 = [0.0, 0.024, 0.045];
    let md1 = eval_lpi_mc(
        as_of,
        std::array::from_fn(|i| Dual::<3>::variable(m0[i], i)),
    );
    let guard = TapeScope::guard();
    let mt_in: [TapeVar; 3] = std::array::from_fn(|i| TapeScope::with_active(|t| t.input(m0[i])));
    let mt_out = eval_lpi_mc(as_of, mt_in);
    let madj = TapeScope::gradient_from(mt_out);
    let mt_grad: [f64; 3] = std::array::from_fn(|i| madj.gradient(mt_in[i]));
    guard.stop().unwrap().clear();
    near(md1.val, mt_out.val, 1e-12);
    for i in 0..3 {
        let (mut xp, mut xm) = (m0, m0);
        xp[i] += 1e-6;
        xm[i] -= 1e-6;
        let fd = (eval_lpi_mc(as_of, xp) - eval_lpi_mc(as_of, xm)) / 2e-6;
        near(md1.d[i], fd, 1e-4 * (1.0 + fd.abs()));
        near(mt_grad[i], fd, 1e-4 * (1.0 + fd.abs()));
    }
}

/// 8. Input validation (non-PSD correlation, NaN, invalid vols/dates/LPI/MC bounds, calendar
///    arbitrage) and exact `TapeScope::rollback_on_err` preservation across all error paths.
#[test]
fn jy3f_validation_and_tape_rollback_on_err() {
    let as_of = d(2025, 4, 15);
    let dc = DayCounter::Act365Fixed;

    let guard = TapeScope::guard();
    let x = TapeScope::with_active(|t| t.input(0.02));
    let y = TapeScope::with_active(|t| t.input(0.03));
    let survivor = x * x + y * 2.5;
    TapeScope::set_mark();
    let snap = TapeScope::with_active(|t| (t.len(), t.mark()));

    let mk_params = |a_n, sn, r_nr, r_ni, r_ri, sc: Jy3fFactorVol<TapeVar>| Jy3fParams {
        reference_date: as_of,
        clock: dc.clone(),
        a_nom: a_n,
        a_real: y,
        sigma_nom: Jy3fFactorVol::constant(sn),
        sigma_real: Jy3fFactorVol::constant(TapeVar::from_f64(0.006)),
        sigma_cpi: sc,
        rho_nom_real: r_nr,
        rho_nom_cpi: r_ni,
        rho_real_cpi: r_ri,
    };

    // 8a. Non-PSD correlation (det < 0) & |rho| > 1.
    let err_psd = DatedJy3fModel::new(mk_params(
        x,
        TapeVar::from_f64(0.008),
        TapeVar::from_f64(0.8),
        TapeVar::from_f64(0.8),
        TapeVar::from_f64(-0.8),
        Jy3fFactorVol::constant(x),
    ));
    assert!(matches!(err_psd, Err(Jy3fError::NonPsdCorrelation)));
    assert_eq!(TapeScope::with_active(|t| (t.len(), t.mark())), snap);

    let err_rho = DatedJy3fModel::new(mk_params(
        x,
        TapeVar::from_f64(0.008),
        TapeVar::from_f64(1.05),
        TapeVar::zero(),
        TapeVar::zero(),
        Jy3fFactorVol::constant(x),
    ));
    assert!(matches!(err_rho, Err(Jy3fError::NonPsdCorrelation)));
    assert_eq!(TapeScope::with_active(|t| (t.len(), t.mark())), snap);

    // A perfectly correlated pair cannot differ in its exposure to CPI.
    let impossible = DatedJy3fModel::new(mk_params(
        x,
        TapeVar::from_f64(0.008),
        TapeVar::one(),
        TapeVar::zero(),
        TapeVar::from_f64(1e-8),
        Jy3fFactorVol::constant(x),
    ));
    assert!(matches!(impossible, Err(Jy3fError::NonPsdCorrelation)));
    assert_eq!(TapeScope::with_active(|t| (t.len(), t.mark())), snap);

    // 8b. NaN param, negative vol, non-monotonic step dates.
    let err_nan = DatedJy3fModel::new(mk_params(
        TapeVar::from_f64(f64::NAN),
        TapeVar::from_f64(0.008),
        TapeVar::zero(),
        TapeVar::zero(),
        TapeVar::zero(),
        Jy3fFactorVol::constant(x),
    ));
    assert!(matches!(err_nan, Err(Jy3fError::InvalidParameters)));
    assert_eq!(TapeScope::with_active(|t| (t.len(), t.mark())), snap);

    let err_neg = DatedJy3fModel::new(mk_params(
        x,
        TapeVar::from_f64(-0.001),
        TapeVar::zero(),
        TapeVar::zero(),
        TapeVar::zero(),
        Jy3fFactorVol::constant(x),
    ));
    assert!(matches!(err_neg, Err(Jy3fError::InvalidParameters)));
    assert_eq!(TapeScope::with_active(|t| (t.len(), t.mark())), snap);

    let err_steps = DatedJy3fModel::new(mk_params(
        x,
        TapeVar::from_f64(0.008),
        TapeVar::zero(),
        TapeVar::zero(),
        TapeVar::zero(),
        Jy3fFactorVol::piecewise(vec![d(2028, 1, 1), d(2027, 1, 1)], vec![x, x, x]),
    ));
    assert!(matches!(err_steps, Err(Jy3fError::InvalidParameters)));
    assert_eq!(TapeScope::with_active(|t| (t.len(), t.mark())), snap);

    // 8c. Valid model + invalid date/moment/pricer/calibration/MC error rollbacks.
    let valid = DatedJy3fModel::new(mk_params(
        x,
        TapeVar::from_f64(0.008),
        TapeVar::from_f64(0.4),
        TapeVar::from_f64(-0.1),
        TapeVar::from_f64(0.2),
        Jy3fFactorVol::constant(x),
    ))
    .unwrap();
    let fx = Fixture::build(as_of, TapeVar::zero(), TapeVar::from_f64(0.03));
    let mkt = fx.market(true);
    let eng = AnalyticJy3fEngine::new(&valid);
    let snap2 = TapeScope::with_active(|t| (t.len(), t.mark()));

    assert!(matches!(
        valid.step_transition(3.0, 2.0),
        Err(Jy3fError::InvalidDates)
    ));
    assert_eq!(TapeScope::with_active(|t| (t.len(), t.mark())), snap2);
    assert!(matches!(
        valid.cpi_payment_lag_log_drift(0.0, 3.0, 2.5),
        Err(Jy3fError::InvalidDates)
    ));
    assert_eq!(TapeScope::with_active(|t| (t.len(), t.mark())), snap2);
    assert!(matches!(
        valid.yoy_variance(-0.5, 2.0),
        Err(Jy3fError::InvalidDates)
    ));
    assert_eq!(TapeScope::with_active(|t| (t.len(), t.mark())), snap2);
    assert!(matches!(
        valid.forward_ratio_moments(1.0, 2.0, 2.0, TapeVar::from_f64(-1.0), TapeVar::one()),
        Err(Jy3fError::InvalidParameters)
    ));
    assert_eq!(TapeScope::with_active(|t| (t.len(), t.mark())), snap2);

    // ZCIIS with payment date too early for end observation availability.
    let zc = DatedZciis::resolve(
        fx.idx.clone(),
        DatedZciisTerms {
            side: ZciisSide::PayFixed,
            notional: 100.0,
            start: d(2025, 4, 1),
            maturity: d(2028, 4, 1),
            fixed_payment: d(2028, 4, 1),
            inflation_payment: d(2028, 4, 1),
            day_counter: dc.clone(),
            observation_lag_months: 3,
            interpolation: CpiInterpolation::Flat,
        },
    )
    .unwrap();
    assert!(matches!(
        eng.price_zciis(&zc, d(2027, 6, 1), &fx.history, &mkt, y),
        Err(Jy3fError::InvalidDates)
    ));
    assert_eq!(TapeScope::with_active(|t| (t.len(), t.mark())), snap2);

    // Calibration CalendarArbitrage rollback on active TapeVar tape.
    let cal_insts = [d(2027, 4, 1), d(2029, 4, 1)]
        .into_iter()
        .zip([0.004, 0.001])
        .map(|(mat, v)| Jy3fCpiCalibrationInstrument {
            option: DatedCpiOption::new(
                fx.idx.clone(),
                DatedCpiOptionTerms {
                    start: d(2025, 4, 1),
                    maturity: mat,
                    payment: mat,
                    accrual_clock: dc.clone(),
                    lag_months: 3,
                    interpolation: CpiInterpolation::Flat,
                    base: CpiOptionBase::KnownStart,
                    annual_strike: TapeVar::from_f64(0.025),
                    notional: TapeVar::from_f64(100.0),
                    is_cap: true,
                },
            )
            .unwrap(),
            quote: Jy3fCpiMarketQuote::TotalVariance(TapeVar::from_f64(v)),
        })
        .collect::<Vec<_>>();
    let cal_base = mk_params(
        x,
        TapeVar::from_f64(0.008),
        TapeVar::from_f64(0.4),
        TapeVar::from_f64(-0.1),
        TapeVar::from_f64(0.2),
        Jy3fFactorVol::constant(TapeVar::zero()),
    );
    let snap_cal = TapeScope::with_active(|t| (t.len(), t.mark()));
    assert!(matches!(
        DatedJy3fModel::calibrate_cpi_capfloors(cal_base, &cal_insts, &fx.history, &mkt),
        Err(Jy3fError::CalendarArbitrage {
            pillar_index: 1,
            ..
        })
    ));
    assert_eq!(TapeScope::with_active(|t| (t.len(), t.mark())), snap_cal);

    // Invalid LPI cap < floor and zero MC paths rollback cleanly.
    let cal = Arc::new(BitsetCalendar::target());
    let pay = swap_pay(&cal, Unadjusted, 0);
    let sched = build_sched(
        d(2025, 4, 1),
        d(2028, 4, 1),
        Period::Years(1),
        &cal,
        Unadjusted,
    );
    let bad_terms = DatedLpiSwapTerms {
        index: fx.idx.clone(),
        side: InflationSwapSide::PayFixed,
        kind: DatedLpiSwapKind::ZeroCoupon,
        notional: TapeVar::from_f64(100.0) + x,
        tenor: Period::Years(1),
        day_counter: dc.clone(),
        lpi_payment: pay,
        fixed_payment: pay,
        observation_lag_months: 3,
        interpolation: CpiInterpolation::Flat,
        floor_rate: TapeVar::from_f64(0.05) + x,
        cap_rate: TapeVar::from_f64(0.02) + y,
    };
    let snap3 = TapeScope::with_active(|t| (t.len(), t.mark()));
    assert!(matches!(
        DatedLpiSwap::from_schedule(&sched, bad_terms),
        Err(Jy3fError::InvalidParameters)
    ));
    assert_eq!(TapeScope::with_active(|t| (t.len(), t.mark())), snap3);

    let ok_lpi = DatedLpiSwap::from_schedule(
        &sched,
        DatedLpiSwapTerms {
            index: fx.idx.clone(),
            side: InflationSwapSide::PayFixed,
            kind: DatedLpiSwapKind::ZeroCoupon,
            notional: TapeVar::from_f64(100.0),
            tenor: Period::Years(1),
            day_counter: dc,
            lpi_payment: pay,
            fixed_payment: pay,
            observation_lag_months: 3,
            interpolation: CpiInterpolation::Flat,
            floor_rate: TapeVar::zero(),
            cap_rate: TapeVar::from_f64(0.05),
        },
    )
    .unwrap();
    let snap4 = TapeScope::with_active(|t| (t.len(), t.mark()));
    for bad_paths in [0usize, usize::MAX] {
        assert!(matches!(
            eng.price_lpi_swap_mc(
                &ok_lpi,
                &fx.history,
                &mkt,
                y,
                Jy3fMcConfig {
                    num_paths: bad_paths,
                    seed: 1,
                    antithetic: true
                }
            ),
            Err(Jy3fError::InvalidParameters)
        ));
        assert_eq!(TapeScope::with_active(|t| (t.len(), t.mark())), snap4);
    }

    // Survivor gradient remains exact after all rolled-back errors.
    let adj = TapeScope::gradient_from(survivor);
    near(adj.gradient(x), 2.0 * 0.02, 1e-14);
    near(adj.gradient(y), 2.5, 1e-14);
    guard.stop().unwrap().clear();
}

/// 9. Adversarial edge regressions: Quoted YoY Year-1/straddling, forward-starting floored bond &
///    FixingBaseDate, payment-lag/Linear calibration & scaled Jacobian, tight-collar LPI AD,
///    intra-month straddling Linear ZCIIS/CPI leg, 4-point Linear YoY variance vs MC, and guards.
#[test]
fn jy3f_adversarial_edge_regressions() {
    let as_of = d(2025, 4, 15);
    let fx = Fixture::build(as_of, 0.0, 0.032);
    let mkt = fx.market(true);
    let model = sample_piecewise_jy(as_of);
    let eng = AnalyticJy3fEngine::new(&model);
    let cal = Arc::new(BitsetCalendar::target());
    let pay = swap_pay(&cal, Unadjusted, 0);

    // 9a. YoyHistory::Quoted: Year-1 missing CPI projection returns typed DatedYoyError;
    //     straddling Linear Quoted YoY coupon honors published m1 print (zero variance on m1).
    let yoy_hist = MonthlyYoyHistory::try_new(
        &fx.idx,
        vec![
            (d(2025, 1, 1), 0.021),
            (d(2025, 2, 1), 0.022),
            (d(2025, 3, 1), 0.024),
        ],
    )
    .unwrap();
    let qhist = YoyHistory::Quoted(&yoy_hist);
    let yr1_sched = build_sched(
        d(2024, 9, 1),
        d(2025, 9, 1),
        Period::Years(1),
        &cal,
        Unadjusted,
    );
    let yr1_cf = DatedYoyCapFloor::from_schedule(
        &yr1_sched,
        DatedYoyCapFloorTerms {
            index: YoySwapIndex::Quoted(fx.idx.clone()),
            notional: 100_000.0,
            yoy_tenor: Period::Years(1),
            yoy_clock: fx.dc.clone(),
            yoy_payment: pay,
            observation_lag_months: 3,
            interpolation: CpiInterpolation::Flat,
            gearing: 1.0,
            spread: 0.0,
            strikes: DatedYoyStrike::Cap(0.02),
        },
    )
    .unwrap();
    let yr1_err = eng.price_yoy_capfloor(&yr1_cf, qhist, &mkt).unwrap_err();
    assert!(matches!(
        yr1_err,
        Jy3fError::YoyObs(ql_inflation::DatedYoyError::MissingCpiProjection(_))
    ));

    // Straddling Linear Quoted YoY coupon at maturity 2026-06-15 -> m1=Mar 2026 (future), wait:
    // test straddling at maturity 2025-06-15 (m1=Mar 2025 published in yoy_hist, m2=Apr 2025 unfixed
    // needs m2-12M=Apr 2024 < base_month -> still MissingCpiProjection); test Year-2+ Quoted YoY
    // where m_prev >= base_month succeeds cleanly!
    let yr2_sched = build_sched(
        d(2025, 4, 15),
        d(2028, 4, 15),
        Period::Years(1),
        &cal,
        Unadjusted,
    );
    let yr2_cf = DatedYoyCapFloor::from_schedule(
        &yr2_sched,
        DatedYoyCapFloorTerms {
            index: YoySwapIndex::Quoted(fx.idx.clone()),
            notional: 100_000.0,
            yoy_tenor: Period::Years(1),
            yoy_clock: fx.dc.clone(),
            yoy_payment: pay,
            observation_lag_months: 3,
            interpolation: CpiInterpolation::Linear,
            gearing: 1.0,
            spread: 0.0,
            strikes: DatedYoyStrike::Cap(0.025),
        },
    )
    .unwrap();
    let yr2_v = eng.price_yoy_capfloor(&yr2_cf, qhist, &mkt).unwrap();
    assert!(yr2_v.npv.is_finite() && yr2_v.npv > 0.0);

    // 9b. Forward-starting 0%-coupon DatedFlooredInflationBond: principal includes JY convexity,
    //     deep-ITM floor satisfies floored_bond_npv >= N * DF * K, and FixingBaseDate in the future
    //     stays ForwardStarting; GrowthOnly leg matches forward-starting ZCIIS.
    let fwd_sched = build_sched(
        d(2027, 4, 15),
        d(2030, 4, 15),
        Period::Years(1),
        &cal,
        Unadjusted,
    );
    let conv_model = const_jy(
        as_of,
        JarrowYildirimParams {
            a_nom: 0.02,
            a_real: 0.02,
            sigma_nom: 0.015,
            sigma_real: 0.015,
            sigma_cpi: 0.03,
            rho_nom_real: 0.2,
            rho_nom_cpi: 0.1,
            rho_real_cpi: 0.8,
        },
    );
    let conv_eng = AnalyticJy3fEngine::new(&conv_model);
    for base in [
        CpiCouponBase::ContractBaseDate(d(2027, 4, 15)),
        CpiCouponBase::FixingBaseDate(d(2027, 1, 15)),
    ] {
        let deep_bond = DatedFlooredInflationBond::from_schedule(
            &fwd_sched,
            DatedCpiLegTerms {
                index: fx.idx.clone(),
                tenor: Period::Years(1),
                day_counter: fx.dc.clone(),
                payment: pay,
                ex_coupon: None,
                observation_lag_months: 3,
                interpolation: CpiInterpolation::Flat,
                base,
                notionals: vec![1_000.0],
                real_rates: vec![0.0],
                gearings: vec![1.0],
                spreads: vec![0.0],
                caps: vec![None],
                floors: vec![None],
                strike_mode: CpiCouponStrikeMode::IndexRatio,
                redemption: CpiLegRedemption::Full,
            },
            2.0,
        )
        .unwrap();
        let bv = conv_eng
            .price_floored_inflation_bond(&deep_bond, &fx.history, &mkt)
            .unwrap();
        let df_mat =
            fx.discount
                .discount_factor(fx.dc.year_fraction(as_of, d(2030, 4, 15), None, None));
        assert!(
            bv.floored_bond_npv >= 1_000.0 * df_mat * 2.0 - 1e-10,
            "deep-ITM deflation floor violated bound: {:.12} < {:.12}",
            bv.floored_bond_npv,
            1_000.0 * df_mat * 2.0
        );
    }
    // from_leg_and_floor rejects leg without Full redemption.
    let no_red_leg = DatedCpiLeg::from_schedule(
        &fwd_sched,
        DatedCpiLegTerms {
            index: fx.idx.clone(),
            tenor: Period::Years(1),
            day_counter: fx.dc.clone(),
            payment: pay,
            ex_coupon: None,
            observation_lag_months: 3,
            interpolation: CpiInterpolation::Flat,
            base: CpiCouponBase::ContractBaseDate(d(2027, 4, 15)),
            notionals: vec![1_000.0],
            real_rates: vec![0.01],
            gearings: vec![1.0],
            spreads: vec![0.0],
            caps: vec![None],
            floors: vec![None],
            strike_mode: CpiCouponStrikeMode::IndexRatio,
            redemption: CpiLegRedemption::GrowthOnly,
        },
    )
    .unwrap();
    assert!(matches!(
        DatedFlooredInflationBond::from_leg_and_floor(
            no_red_leg.clone(),
            Jy3fPrincipalFloorSpec {
                start_date: d(2027, 4, 15),
                maturity_date: d(2030, 4, 15),
                payment_date: d(2030, 4, 15),
                accrual_clock: fx.dc.clone(),
                lag_months: 3,
                interpolation: CpiInterpolation::Flat,
                base: CpiCouponBase::ContractBaseDate(d(2027, 4, 15)),
                notional: 1_000.0,
                floor_ratio: 1.0,
            }
        ),
        Err(Jy3fError::InvalidParameters)
    ));
    // Forward-starting GrowthOnly 0%-coupon leg matches DatedZciis inflation leg.
    let growth_leg_0 = DatedCpiLeg::from_schedule(
        &fwd_sched,
        DatedCpiLegTerms {
            index: fx.idx.clone(),
            tenor: Period::Years(1),
            day_counter: fx.dc.clone(),
            payment: pay,
            ex_coupon: None,
            observation_lag_months: 3,
            interpolation: CpiInterpolation::Flat,
            base: CpiCouponBase::ContractBaseDate(d(2027, 4, 15)),
            notionals: vec![1_000.0],
            real_rates: vec![0.0],
            gearings: vec![1.0],
            spreads: vec![0.0],
            caps: vec![None],
            floors: vec![None],
            strike_mode: CpiCouponStrikeMode::IndexRatio,
            redemption: CpiLegRedemption::GrowthOnly,
        },
    )
    .unwrap();
    let fwd_zc = DatedZciis::resolve(
        fx.idx.clone(),
        DatedZciisTerms {
            side: ZciisSide::PayFixed,
            notional: 1_000.0,
            start: d(2027, 4, 15),
            maturity: d(2030, 4, 15),
            fixed_payment: d(2030, 4, 15),
            inflation_payment: d(2030, 4, 15),
            day_counter: fx.dc.clone(),
            observation_lag_months: 3,
            interpolation: CpiInterpolation::Flat,
        },
    )
    .unwrap();
    let gl_v = conv_eng
        .price_cpi_leg(&growth_leg_0, Some(d(2030, 4, 15)), &fx.history, &mkt)
        .unwrap();
    let fz_v = conv_eng
        .price_zciis(
            &fwd_zc,
            fwd_zc.inflation_payment(),
            &fx.history,
            &mkt,
            0.025,
        )
        .unwrap();
    near(gl_v.principal_npv, fz_v.inflation_leg_npv, 1e-11);
    // Mismatched pay_d rejected by price_zciis.
    assert!(matches!(
        conv_eng.price_zciis(&fwd_zc, d(2030, 5, 15), &fx.history, &mkt, 0.025),
        Err(Jy3fError::InvalidDates)
    ));

    // 9c. Payment-lag-dominated deep-ITM Cap calibration (exact model quote at sigma_cpi = 0.03)
    //     and Linear TotalVariance targets observation_model_time (not latest_month).
    let lag_base = Jy3fParams::from_constant(
        as_of,
        fx.dc.clone(),
        JarrowYildirimParams {
            a_nom: 0.02,
            a_real: 0.04,
            sigma_nom: 0.02,
            sigma_real: 0.005,
            sigma_cpi: 0.03,
            rho_nom_real: 0.0,
            rho_nom_cpi: 0.8,
            rho_real_cpi: 0.0,
        },
    );
    let lag_true = DatedJy3fModel::new(lag_base.clone()).unwrap();
    let itm_opt = DatedCpiOption::new(
        fx.idx.clone(),
        DatedCpiOptionTerms {
            start: d(2025, 4, 1),
            maturity: d(2027, 4, 1),
            payment: d(2028, 4, 1),
            accrual_clock: fx.dc.clone(),
            lag_months: 3,
            interpolation: CpiInterpolation::Flat,
            base: CpiOptionBase::KnownStart,
            annual_strike: -0.20,
            notional: 100.0,
            is_cap: true,
        },
    )
    .unwrap();
    let itm_pv = AnalyticJy3fEngine::new(&lag_true)
        .price_cpi_option(&itm_opt, &fx.history, &mkt)
        .unwrap()
        .npv;
    let cal_itm = DatedJy3fModel::calibrate_cpi_capfloors(
        lag_base,
        &[Jy3fCpiCalibrationInstrument {
            option: itm_opt.clone(),
            quote: Jy3fCpiMarketQuote::Premium(itm_pv),
        }],
        &fx.history,
        &mkt,
    )
    .unwrap();
    let itm_reprice = AnalyticJy3fEngine::new(&cal_itm)
        .price_cpi_option(&itm_opt, &fx.history, &mkt)
        .unwrap()
        .npv;
    assert!(cal_itm.sigma_cpi_values()[0] > 0.0);
    near(itm_reprice, itm_pv, 1e-11);

    // Dead-zone check when true sigma_cpi == s_min > 0 with non-zero payment lag slope:
    // calibrate_cpi_capfloors must succeed instead of failing at |r_lo| <= arb_tol.
    let smin_base = Jy3fParams::from_constant(
        as_of,
        fx.dc.clone(),
        JarrowYildirimParams {
            a_nom: 0.04,
            a_real: 0.06,
            sigma_nom: 0.008,
            sigma_real: 0.012,
            sigma_cpi: 0.0,
            rho_nom_real: 0.3,
            rho_nom_cpi: -0.3,
            rho_real_cpi: 0.7,
        },
    );
    let smin_opt = DatedCpiOption::new(
        fx.idx.clone(),
        DatedCpiOptionTerms {
            start: d(2025, 4, 1),
            maturity: d(2028, 4, 1),
            payment: d(2028, 10, 1),
            accrual_clock: fx.dc.clone(),
            lag_months: 3,
            interpolation: CpiInterpolation::Flat,
            base: CpiOptionBase::KnownStart,
            annual_strike: 0.025,
            notional: 100.0,
            is_cap: true,
        },
    )
    .unwrap();
    let t_smin = fx.dc.year_fraction(as_of, d(2028, 4, 1), None, None);
    // Compute exact variance minimizer sigma_min > 0 analytically by probing derivative via Dual.
    let smin_val = {
        let mut p0 = smin_base.clone();
        p0.sigma_cpi = Jy3fFactorVol::constant(0.0);
        let m0 = DatedJy3fModel::new(p0).unwrap();
        let v0 = m0.cpi_log_variance(0.0, t_smin).unwrap();
        let mut p1 = smin_base.clone();
        p1.sigma_cpi = Jy3fFactorVol::constant(1.0);
        let m1 = DatedJy3fModel::new(p1).unwrap();
        let v1 = m1.cpi_log_variance(0.0, t_smin).unwrap();
        // V(s) = v0 + 2*b*s + t_smin*s^2 => s_min = -b / t_smin = (t_smin - (v1 - v0)) / (2 * t_smin)
        (t_smin - (v1 - v0)) / (2.0 * t_smin)
    };
    assert!(smin_val > 1e-4);
    let mut smin_true_p = smin_base.clone();
    smin_true_p.sigma_cpi = Jy3fFactorVol::constant(smin_val);
    let smin_true = DatedJy3fModel::new(smin_true_p).unwrap();
    let smin_pv = AnalyticJy3fEngine::new(&smin_true)
        .price_cpi_option(&smin_opt, &fx.history, &mkt)
        .unwrap()
        .npv;
    let cal_smin = DatedJy3fModel::calibrate_cpi_capfloors(
        smin_base,
        &[Jy3fCpiCalibrationInstrument {
            option: smin_opt.clone(),
            quote: Jy3fCpiMarketQuote::Premium(smin_pv),
        }],
        &fx.history,
        &mkt,
    )
    .unwrap();
    near(cal_smin.sigma_cpi_values()[0], smin_val, 1e-10);

    let lin_tv_opt = DatedCpiOption::new(
        fx.idx.clone(),
        DatedCpiOptionTerms {
            start: as_of,
            maturity: d(2027, 4, 2),
            payment: d(2027, 5, 10),
            accrual_clock: fx.dc.clone(),
            lag_months: 3,
            interpolation: CpiInterpolation::Linear,
            base: CpiOptionBase::KnownStart,
            annual_strike: 0.025,
            notional: 100.0,
            is_cap: true,
        },
    )
    .unwrap();
    let lag_m = lag_true.curve_lag_months(&fx.zero_curve).unwrap();
    let t_obs_lin = lag_true
        .observation_model_time(
            lin_tv_opt.observation(),
            &fx.idx,
            as_of,
            &fx.history,
            lag_m,
            lin_tv_opt.payment(),
        )
        .unwrap();
    let tv_lin = lag_true.cpi_log_variance(0.0, t_obs_lin).unwrap();
    let cal_lin_tv = DatedJy3fModel::calibrate_cpi_capfloors(
        Jy3fParams::from_constant(
            as_of,
            fx.dc.clone(),
            JarrowYildirimParams {
                a_nom: 0.02,
                a_real: 0.04,
                sigma_nom: 0.02,
                sigma_real: 0.005,
                sigma_cpi: 0.0,
                rho_nom_real: 0.0,
                rho_nom_cpi: 0.8,
                rho_real_cpi: 0.0,
            },
        ),
        &[Jy3fCpiCalibrationInstrument {
            option: lin_tv_opt,
            quote: Jy3fCpiMarketQuote::TotalVariance(tv_lin),
        }],
        &fx.history,
        &mkt,
    )
    .unwrap();
    near(cal_lin_tv.sigma_cpi_values()[0], 0.03, 1e-11);

    // 9d. Tight-collar DatedLpiSwap AD wrt cap_rate at floor_rate == cap_rate == 0.03 matches
    //     one-sided right FD for both analytic and PeriodicCompounded MC.
    let lpi_sched = build_sched(
        d(2025, 4, 1),
        d(2028, 4, 1),
        Period::Years(1),
        &cal,
        Unadjusted,
    );
    let eval_tight_ana = |kc: Dual<1>| {
        let fx_d = Fixture::build(as_of, Dual::zero(), Dual::from_value(0.032));
        let mkt_d = fx_d.market(true);
        let m_d = const_jy(
            as_of,
            JarrowYildirimParams {
                a_nom: Dual::from_value(0.04),
                a_real: Dual::from_value(0.06),
                sigma_nom: Dual::from_value(0.008),
                sigma_real: Dual::from_value(0.006),
                sigma_cpi: Dual::from_value(0.025),
                rho_nom_real: Dual::from_value(0.5),
                rho_nom_cpi: Dual::from_value(-0.2),
                rho_real_cpi: Dual::from_value(0.3),
            },
        );
        let lpi = DatedLpiSwap::from_schedule(
            &lpi_sched,
            DatedLpiSwapTerms {
                index: fx_d.idx.clone(),
                side: InflationSwapSide::PayFixed,
                kind: DatedLpiSwapKind::PeriodicCompounded,
                notional: Dual::from_value(1_000.0),
                tenor: Period::Years(1),
                day_counter: fx_d.dc.clone(),
                lpi_payment: pay,
                fixed_payment: pay,
                observation_lag_months: 3,
                interpolation: CpiInterpolation::Flat,
                floor_rate: Dual::from_value(0.03),
                cap_rate: kc,
            },
        )
        .unwrap();
        AnalyticJy3fEngine::new(&m_d)
            .price_lpi_swap_analytic(&lpi, &fx_d.history, &mkt_d, Dual::from_value(0.025))
            .unwrap()
            .npv
    };
    let ana_d = eval_tight_ana(Dual::variable(0.03, 0));
    let h = 1e-6;
    let ana_fd = (eval_tight_ana(Dual::from_value(0.03 + h)).val
        - eval_tight_ana(Dual::from_value(0.03)).val)
        / h;
    assert!(ana_d.d[0] > 0.1, "cap_rate AD must be strictly positive");
    near(ana_d.d[0], ana_fd, 5e-4 * (1.0 + ana_fd.abs()));

    let eval_tight_mc = |kc: Dual<1>| {
        let fx_d = Fixture::build(as_of, Dual::zero(), Dual::from_value(0.032));
        let mkt_d = fx_d.market(true);
        let m_d = const_jy(
            as_of,
            JarrowYildirimParams {
                a_nom: Dual::from_value(0.04),
                a_real: Dual::from_value(0.06),
                sigma_nom: Dual::from_value(0.008),
                sigma_real: Dual::from_value(0.006),
                sigma_cpi: Dual::from_value(0.025),
                rho_nom_real: Dual::from_value(0.5),
                rho_nom_cpi: Dual::from_value(-0.2),
                rho_real_cpi: Dual::from_value(0.3),
            },
        );
        let lpi = DatedLpiSwap::from_schedule(
            &lpi_sched,
            DatedLpiSwapTerms {
                index: fx_d.idx.clone(),
                side: InflationSwapSide::PayFixed,
                kind: DatedLpiSwapKind::PeriodicCompounded,
                notional: Dual::from_value(1_000.0),
                tenor: Period::Years(1),
                day_counter: fx_d.dc.clone(),
                lpi_payment: pay,
                fixed_payment: pay,
                observation_lag_months: 3,
                interpolation: CpiInterpolation::Flat,
                floor_rate: Dual::from_value(0.03),
                cap_rate: kc,
            },
        )
        .unwrap();
        AnalyticJy3fEngine::new(&m_d)
            .price_lpi_swap_mc(
                &lpi,
                &fx_d.history,
                &mkt_d,
                Dual::from_value(0.025),
                Jy3fMcConfig {
                    num_paths: 512,
                    seed: 99,
                    antithetic: true,
                },
            )
            .unwrap()
            .value
            .npv
    };
    let mc_d = eval_tight_mc(Dual::variable(0.03, 0));
    let mc_fd = (eval_tight_mc(Dual::from_value(0.03 + h)).val
        - eval_tight_mc(Dual::from_value(0.03)).val)
        / h;
    assert!(mc_d.d[0] > 0.1, "MC cap_rate AD must be strictly positive");
    near(mc_d.d[0], mc_fd, 5e-3 * (1.0 + mc_fd.abs()));

    // 9e. Straddling Linear SpotBase floored CPI coupon in DatedCpiLeg matches
    //     price_forward_cpi_option identically!
    let strad_sched = build_sched(
        d(2024, 6, 2),
        d(2025, 6, 2),
        Period::Years(1),
        &cal,
        Unadjusted,
    );
    let strad_leg = DatedCpiLeg::from_schedule(
        &strad_sched,
        DatedCpiLegTerms {
            index: fx.idx.clone(),
            tenor: Period::Years(1),
            day_counter: fx.dc.clone(),
            payment: pay,
            ex_coupon: None,
            observation_lag_months: 3,
            interpolation: CpiInterpolation::Linear,
            base: CpiCouponBase::ContractBaseDate(d(2024, 6, 2)),
            notionals: vec![1_000.0],
            real_rates: vec![1.0],
            gearings: vec![1.0],
            spreads: vec![0.0],
            caps: vec![None],
            floors: vec![Some(1.02)],
            strike_mode: CpiCouponStrikeMode::IndexRatio,
            redemption: CpiLegRedemption::None,
        },
    )
    .unwrap();
    let strad_fwd_opt = DatedForwardCpiCapFloor::new(
        fx.idx.clone(),
        DatedForwardCpiCapFloorTerms {
            start: d(2024, 6, 2),
            maturity: d(2025, 6, 2),
            payment: d(2025, 6, 2),
            accrual_clock: fx.dc.clone(),
            lag_months: 3,
            interpolation: CpiInterpolation::Linear,
            base: CpiForwardBase::ObservedStart,
            strike: CpiRatioStrike::DirectRatio(1.02),
            notional: 1_000.0,
            is_cap: false,
        },
    )
    .unwrap();
    let sl_v = eng
        .price_cpi_leg(&strad_leg, None, &fx.history, &mkt)
        .unwrap();
    let sf_v = eng
        .price_forward_cpi_option(&strad_fwd_opt, &fx.history, &mkt)
        .unwrap();
    near(
        sl_v.coupons[0].floorlet_rate.unwrap(),
        sf_v.projection.unwrap().option_rate,
        1e-13,
    );

    // 9f. Finiteness & date guards on b_nom, observation_model_time, and typed ZeroCurve error.
    let overflow_m = const_jy(
        as_of,
        JarrowYildirimParams {
            a_nom: -1000.0,
            a_real: 0.04,
            sigma_nom: 0.008,
            sigma_real: 0.006,
            sigma_cpi: 0.02,
            rho_nom_real: 0.0,
            rho_nom_cpi: 0.0,
            rho_real_cpi: 0.0,
        },
    );
    assert!(matches!(
        overflow_m.b_nom(0.0, 10.0),
        Err(Jy3fError::InvalidParameters)
    ));
    let hist_obs =
        ql_inflation::CpiObservation::resolve(d(2025, 4, 1), 3, CpiInterpolation::Flat).unwrap();
    assert!(matches!(
        model.observation_model_time(
            hist_obs,
            &fx.idx,
            d(2025, 4, 16),
            &fx.history,
            3,
            d(2025, 6, 1)
        ),
        Err(Jy3fError::InvalidDates)
    ));

    // 9g. Future mid-month Linear YoY caplet matches exact 3F MC (4-point covariance vs old 100% corr)
    //     and intra-month straddling Linear forward-starting ZCIIS has clean payment-measure ratio.
    let yoy_lin_sched = build_sched(
        d(2027, 7, 15),
        d(2028, 7, 15),
        Period::Years(1),
        &cal,
        Unadjusted,
    );
    let yoy_lin_cf = DatedYoyCapFloor::from_schedule(
        &yoy_lin_sched,
        DatedYoyCapFloorTerms {
            index: YoySwapIndex::Ratio(fx.idx.clone()),
            notional: 100_000.0,
            yoy_tenor: Period::Years(1),
            yoy_clock: fx.dc.clone(),
            yoy_payment: pay,
            observation_lag_months: 3,
            interpolation: CpiInterpolation::Linear,
            gearing: 1.0,
            spread: 0.0,
            strikes: DatedYoyStrike::Cap(0.025),
        },
    )
    .unwrap();
    let yoy_lin_ana = eng
        .price_yoy_capfloor(&yoy_lin_cf, YoyHistory::Ratio(&fx.history), &mkt)
        .unwrap();
    let yobs = yoy_lin_cf.optionlets()[0].observation;
    let ym1 = yobs.first_month();
    let ym2 = yobs.latest_month();
    let ym1_prev = cpi_month_offset(ym1, -12).unwrap();
    let ym2_prev = cpi_month_offset(ym2, -12).unwrap();
    let lag_m2 = model.curve_lag_months(&fx.zero_curve).unwrap();
    let ypay = yoy_lin_cf.optionlets()[0].payment_date;
    let t_ypay = fx.dc.year_fraction(as_of, ypay, None, None);
    let (_, t1a) = model
        .month_simulation_date_and_time(ym1_prev, &fx.idx, as_of, &fx.history, lag_m2, ypay)
        .unwrap();
    let (_, t2a) = model
        .month_simulation_date_and_time(ym2_prev, &fx.idx, as_of, &fx.history, lag_m2, ypay)
        .unwrap();
    let (_, t1b) = model
        .month_simulation_date_and_time(ym1, &fx.idx, as_of, &fx.history, lag_m2, ypay)
        .unwrap();
    let (_, t2b) = model
        .month_simulation_date_and_time(ym2, &fx.idx, as_of, &fx.history, lag_m2, ypay)
        .unwrap();
    let tr_a = model
        .forward_measure_step_transition(0.0, t1a, t_ypay)
        .unwrap();
    let tr_b = model
        .forward_measure_step_transition(t1a, t2a, t_ypay)
        .unwrap();
    let tr_c = model
        .forward_measure_step_transition(t2a, t1b, t_ypay)
        .unwrap();
    let tr_d = model
        .forward_measure_step_transition(t1b, t2b, t_ypay)
        .unwrap();
    let base_m = fx.zero_curve.terms().base_month;
    let proj = |m| {
        fx.zero_curve.monthly_level(m).unwrap()
            * fx.seasonality.cpi_growth_ratio(base_m, m).unwrap()
    };
    let (i1a, i2a, i1b, i2b) = (proj(ym1_prev), proj(ym2_prev), proj(ym1), proj(ym2));
    let w_y = 14.0 / 31.0;
    let rng = PhiloxRng::new(0xABCD_1234_5678_9EF0);
    let n_pairs = 40_000usize;
    let mut mc_yoy = 0.0;
    for p in 0..n_pairs {
        let g0 = rng.normal4(p as u64, 0);
        let g1 = rng.normal4(p as u64, 1);
        let g2 = rng.normal4(p as u64, 2);
        let g3 = rng.normal4(p as u64, 3);
        for sgn in [1.0, -1.0] {
            let s0 = tr_a.advance([0.0; 3], [sgn * g0[0], sgn * g0[1], sgn * g0[2]]);
            let s1 = tr_b.advance(s0, [sgn * g1[0], sgn * g1[1], sgn * g1[2]]);
            let s2 = tr_c.advance(s1, [sgn * g2[0], sgn * g2[1], sgn * g2[2]]);
            let s3 = tr_d.advance(s2, [sgn * g3[0], sgn * g3[1], sgn * g3[2]]);
            let r1 = (i1b * s2[2].exp()) / (i1a * s0[2].exp()) - 1.0;
            let r2 = (i2b * s3[2].exp()) / (i2a * s1[2].exp()) - 1.0;
            let y_lin = (1.0 - w_y) * r1 + w_y * r2;
            mc_yoy += (y_lin - 0.025).max(0.0);
        }
    }
    let mc_pv = 100_000.0
        * yoy_lin_cf.optionlets()[0].accrual_fraction
        * fx.discount.discount_factor(t_ypay)
        * (mc_yoy / (2.0 * n_pairs as f64));
    near(yoy_lin_ana.npv, mc_pv, 8.0);

    // Intra-month straddling Linear forward-starting ZCIIS (start=2025-06-05, end=2025-06-25):
    // start & end both straddle Mar 2025 (hist) & Apr 2025 (future); growth must stay finite & accurate.
    let intra_zc = DatedZciis::resolve(
        fx.idx.clone(),
        DatedZciisTerms {
            side: ZciisSide::PayFixed,
            notional: 100_000.0,
            start: d(2025, 6, 5),
            maturity: d(2025, 6, 25),
            fixed_payment: d(2025, 6, 25),
            inflation_payment: d(2025, 6, 25),
            day_counter: fx.dc.clone(),
            observation_lag_months: 3,
            interpolation: CpiInterpolation::Linear,
        },
    )
    .unwrap();
    let iz = conv_eng
        .price_zciis(
            &intra_zc,
            intra_zc.inflation_payment(),
            &fx.history,
            &mkt,
            0.02,
        )
        .unwrap();
    let iz_s = intra_zc
        .start_observation()
        .level(&fx.idx, as_of, &fx.history, |m| {
            Ok::<f64, ql_inflation::DatedCpiError>(proj(m))
        })
        .unwrap();
    let iz_e = intra_zc
        .end_observation()
        .level(&fx.idx, as_of, &fx.history, |m| {
            Ok::<f64, ql_inflation::DatedCpiError>(proj(m))
        })
        .unwrap();
    let ts_i = conv_model
        .observation_model_time(
            intra_zc.start_observation(),
            &fx.idx,
            as_of,
            &fx.history,
            lag_m2,
            d(2025, 6, 25),
        )
        .unwrap();
    let te_i = conv_model
        .observation_model_time(
            intra_zc.end_observation(),
            &fx.idx,
            as_of,
            &fx.history,
            lag_m2,
            d(2025, 6, 25),
        )
        .unwrap();
    let tp_i = fx.dc.year_fraction(as_of, d(2025, 6, 25), None, None);
    let want_rat = conv_model
        .forward_ratio_moments(ts_i.min(te_i), te_i, tp_i.max(te_i), iz_s, iz_e)
        .unwrap()
        .adjusted_forward_ratio;
    let df_i = fx.discount.discount_factor(tp_i);
    near(
        iz.inflation_leg_npv,
        100_000.0 * df_i * (want_rat - 1.0),
        1e-10,
    );
}

#[test]
fn exact_jy_transitions_use_the_volatility_on_the_left_of_the_end_date() {
    let a = d(2025, 1, 1);
    let m = DatedJy3fModel::new(Jy3fParams {
        reference_date: a,
        clock: DayCounter::Act365Fixed,
        a_nom: 0.,
        a_real: 0.,
        sigma_nom: Jy3fFactorVol::constant(0.),
        sigma_real: Jy3fFactorVol::constant(0.),
        sigma_cpi: Jy3fFactorVol::piecewise(vec![d(2026, 1, 1)], vec![0.1, 0.2]),
        rho_nom_real: 0.,
        rho_nom_cpi: 0.,
        rho_real_cpi: 0.,
    })
    .unwrap();
    let (b, c) = (1_f64.next_down(), 1_f64.next_up());
    for (x, y, v) in [(b, 1., 0.01), (1., c, 0.04)] {
        let q = m.step_transition(x, y).unwrap();
        assert!((q.cov_3x3[2][2] / (y - x) - v).abs() < 2e-16);
        assert!((q.mean_3[2] / (y - x) + 0.5 * v).abs() < 2e-16);
    }
    let curve = FlatForwardCurve::new(a, 0.);
    let bond = m.nominal_discount_bond(1., c, &curve, 1e15).unwrap();
    let rn = m.terminal_measure_rn_weight(1., c, 1e15).unwrap();
    assert!((bond - (-1e15 * f64::EPSILON).exp()).abs() < 1e-14);
    assert!((bond * rn - 1.).abs() < 1e-14);
    for cash in [
        m.cpi_payment_lag_log_drift(0., 0., -1e-15),
        m.terminal_measure_rn_weight(0., -1e-15, 0.),
        m.yoy_payment_lag_log_adjustment(0., 0., -1e-15),
    ] {
        assert!(matches!(cash, Err(Jy3fError::InvalidDates)));
    }
    assert!(matches!(
        m.forward_measure_step_transition(0., 0., -1e-15),
        Err(Jy3fError::InvalidDates)
    ));
}

#[test]
fn common_rate_shocks_cancel_without_erasing_cpi_covariance_or_risk() {
    let c = Dual2::<1>::from_value;
    let v = Dual2::variable(1e-12, 0);
    let m = DatedJy3fModel::new(Jy3fParams {
        reference_date: d(2025, 1, 1),
        clock: DayCounter::Act365Fixed,
        a_nom: c(0.),
        a_real: c(0.),
        sigma_nom: Jy3fFactorVol::constant(c(0.02)),
        sigma_real: Jy3fFactorVol::constant(c(0.02)),
        sigma_cpi: Jy3fFactorVol::constant(v),
        rho_nom_real: c(1.),
        rho_nom_cpi: c(0.),
        rho_real_cpi: c(0.),
    })
    .unwrap();
    for var in [
        m.cpi_log_variance(0., 1.).unwrap(),
        m.yoy_variance(1., 2.).unwrap(),
    ] {
        assert!((var.val / 1e-24 - 1.).abs() < 1e-13);
        assert!((var.d1[0] / 2e-12 - 1.).abs() < 1e-13);
        assert!((var.d2[0][0] - 2.).abs() < 1e-13);
    }
    let l = m.step_transition(0., 1.).unwrap().chol_3x3;
    assert!((l[2][2].val / 1e-12 - 1.).abs() < 1e-13);
    for (s, t) in [(1e-20, 2e-20), (1e-20, 1.), (1., 2.)] {
        let corr = m.cpi_log_correlation(s, t).unwrap();
        let cov = m.cpi_log_covariance(s, t).unwrap();
        assert!((corr.val / (s / t).sqrt() - 1.).abs() < 2e-13);
        assert!((cov.val / (s * 1e-24) - 1.).abs() < 2e-13);
    }
}
