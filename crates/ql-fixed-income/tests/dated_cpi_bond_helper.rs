use ql_ad::{Dual, Dual2, Real, TapeScope, TapeVar};
use ql_curves::{
    CalibratedCurveSystem, DiscountCurveSlice, FlatForwardCurve, SingleCurveHelper,
    SwapValuationDates, YieldTermStructure, bootstrap_piecewise_curve_helpers,
};
use ql_fixed_income::{
    CalibratedLinkerCpiCurve, CpiBondDates, CpiBondHelperError, CpiBondMarketQuote,
    CpiBondPrincipal, DatedCpiBond, DatedCpiBondCurveHelper, DatedCpiBondTerms,
    DatedCpiLinkerQuote, bootstrap_cpi_curve_from_linkers,
};
use ql_inflation::{
    CpiInterpolation, DatedCpiError, DatedMultiplicativeSeasonality, DatedZciis,
    DatedZciisRateHelper, DatedZciisTerms, MonthlyCpiHistory, MonthlyCpiIndex,
    MonthlyZciisCalibration, MonthlyZciisMarket, MonthlyZeroCurve, MonthlyZeroExtrapolation,
    MonthlyZeroPillar, MonthlyZeroTerms, ZciisSide, cpi_month_offset,
};
use ql_instruments::{DatedBondPrice, DatedFixedBondError, FixedBondPayments};
use ql_time::{
    BitsetCalendar,
    BusinessDayConvention::{Following, ModifiedFollowing, Unadjusted},
    Date, DateGenerationRule, DayCounter, Period, ScheduleBuilder,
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

fn uk_2010_market() -> (
    Date,
    Arc<BitsetCalendar>,
    MonthlyCpiIndex,
    MonthlyCpiHistory,
    MonthlyZeroCurve<f64>,
) {
    let cal = Arc::new(BitsetCalendar::uk_settlement());
    let eval = cal.adjust(d(2010, 6, 1), ModifiedFollowing);
    let dc_zciis = DayCounter::ActActIsda;
    let idx = MonthlyCpiIndex::uk_rpi();

    let fixes = [
        206.1, 207.3, 208.0, 208.9, 209.7, 210.9, 209.8, 211.4, 212.1, 214.0, 215.1, 216.8, 216.5,
        217.2, 218.4, 217.7, 216.0, 212.9, 210.1, 211.4, 211.3, 211.5, 212.8, 213.4, 213.4, 214.4,
        215.3, 216.0, 216.6, 218.0, 217.9, 219.2, 220.7, 222.8,
    ];
    let mut rows = Vec::with_capacity(fixes.len());
    for (j, &v) in fixes.iter().enumerate() {
        rows.push((cpi_month_offset(d(2007, 7, 1), j as i32).unwrap(), v));
    }
    let history = MonthlyCpiHistory::try_new(&idx, rows).unwrap();
    let nom = FlatForwardCurve::with_day_counter(eval, 0.035, dc_zciis.clone());

    let zciis_quotes = [
        (d(2011, 6, 1), 0.03087),
        (d(2012, 6, 1), 0.0312),
        (d(2013, 6, 1), 0.03059),
        (d(2014, 6, 1), 0.0311),
        (d(2015, 6, 1), 0.0315),
        (d(2017, 6, 1), 0.03253),
        (d(2020, 6, 1), 0.03401),
        (d(2025, 6, 1), 0.0352),
        (d(2030, 6, 1), 0.03655),
        (d(2040, 6, 1), 0.03695),
    ];
    let helpers: Vec<_> = zciis_quotes
        .into_iter()
        .map(|(mat, q)| {
            let pay = cal.adjust(mat, ModifiedFollowing);
            let tr = DatedZciis::resolve(
                idx.clone(),
                DatedZciisTerms {
                    side: ZciisSide::PayFixed,
                    notional: 1.0,
                    start: eval,
                    maturity: mat,
                    fixed_payment: pay,
                    inflation_payment: pay,
                    day_counter: dc_zciis.clone(),
                    observation_lag_months: 2,
                    interpolation: CpiInterpolation::Flat,
                },
            )
            .unwrap();
            DatedZciisRateHelper::new(tr, q, MonthlyZeroPillar::Dominant).unwrap()
        })
        .collect();
    let market = MonthlyZciisMarket {
        as_of: eval,
        history: &history,
        discount: &nom,
        discount_clock: &dc_zciis,
        dates: SwapValuationDates::at(eval),
    };
    let terms = MonthlyZeroTerms {
        reference_date: eval,
        base_month: d(2010, 4, 1),
        base_cpi: 222.8,
        clock: dc_zciis.clone(),
        seasonality: None,
        extrapolation: MonthlyZeroExtrapolation::Linear,
    };
    let cal_z = MonthlyZciisCalibration::fit(terms, &market, &helpers).unwrap();
    (eval, cal, idx, history, cal_z.curve)
}

fn make_uk_linker(
    cal: &Arc<BitsetCalendar>,
    idx: &MonthlyCpiIndex,
    issue: Date,
    mat: Date,
    base_cpi: f64,
    real_rate: f64,
    interp: CpiInterpolation,
) -> DatedCpiBond {
    let sch = ScheduleBuilder::new(issue, mat, Period::Months(6), cal.clone())
        .convention(Unadjusted)
        .termination_convention(Unadjusted)
        .rule(DateGenerationRule::Backward)
        .try_build()
        .unwrap();
    DatedCpiBond::from_schedule(
        &sch,
        Period::Months(6),
        FixedBondPayments {
            calendar: cal,
            convention: Following,
            payment_lag_days: 0,
            ex_coupon_days: None,
            redemption_per_100: 100.0,
        },
        DatedCpiBondTerms {
            index: idx.clone(),
            issue_date: issue,
            face: 100.0,
            base_cpi,
            real_coupon_rate: real_rate,
            accrual_clock: DayCounter::Act365Fixed,
            observation_lag_months: 3,
            interpolation: interp,
            principal: CpiBondPrincipal::Full,
        },
    )
    .unwrap()
}

fn short_linker(issue_date: Date, maturity: Date, ex_days: Option<u32>) -> DatedCpiBond {
    let cal = Arc::new(BitsetCalendar::weekend_only());
    let tenor = Period::Months(6);
    let schedule = ScheduleBuilder::new(d(2024, 1, 1), maturity, tenor, cal.clone())
        .convention(Unadjusted)
        .termination_convention(Unadjusted)
        .rule(DateGenerationRule::Forward)
        .try_build()
        .unwrap();
    DatedCpiBond::from_schedule(
        &schedule,
        tenor,
        FixedBondPayments {
            calendar: &cal,
            convention: Following,
            payment_lag_days: 0,
            ex_coupon_days: ex_days.map(|n| (cal.as_ref(), n)),
            redemption_per_100: 100.,
        },
        DatedCpiBondTerms {
            issue_date,
            index: MonthlyCpiIndex::uk_rpi(),
            face: 100.,
            base_cpi: 100.,
            real_coupon_rate: 0.04,
            accrual_clock: DayCounter::Thirty360Euro,
            observation_lag_months: 3,
            interpolation: CpiInterpolation::Flat,
            principal: CpiBondPrincipal::Full,
        },
    )
    .unwrap()
}

#[test]
fn real_curve_settlement_uses_the_contractual_issue_date() {
    let history = MonthlyCpiHistory::empty(&MonthlyCpiIndex::uk_rpi());
    let settle = |issue, settlement| {
        let bond = short_linker(issue, d(2024, 7, 1), None);
        DatedCpiBondCurveHelper::try_new_real_curve(
            &bond,
            settlement,
            settlement,
            DayCounter::Act365Fixed,
            &history,
            None,
            CpiBondMarketQuote::Real(DatedBondPrice::Clean(102.)),
        )?
        .implied_quote(&FlatForwardCurve::new(settlement, 0.))
    };
    assert_eq!(
        settle(d(2024, 1, 15), d(2024, 1, 4)),
        Err(CpiBondHelperError::FixedBond(
            DatedFixedBondError::NotTradable
        )),
    );
    // Issued before the first accrual starts, with no accrued interest yet.
    near(
        settle(d(2023, 12, 15), d(2023, 12, 20)).unwrap(),
        102.,
        1e-13,
    );
}

#[test]
fn settlement_quotes_require_only_their_own_cpi_observations() {
    use CpiBondMarketQuote::{Nominal, Real};
    use DatedBondPrice::{Clean, Dirty};
    let idx = MonthlyCpiIndex::uk_rpi();
    let dc = DayCounter::Act365Fixed;
    let today = d(2024, 6, 20);
    let settlement = d(2024, 6, 27);
    let discount = FlatForwardCurve::new(today, 0.);
    let cpi = MonthlyZeroCurve::new(
        MonthlyZeroTerms {
            reference_date: today,
            base_month: d(2024, 5, 1),
            base_cpi: 120.,
            clock: dc.clone(),
            seasonality: None,
            extrapolation: MonthlyZeroExtrapolation::Reject,
        },
        vec![d(2024, 5, 1), d(2024, 9, 1)],
        vec![0., 0.],
    )
    .unwrap();
    let prices = |bond: &DatedCpiBond, history: &MonthlyCpiHistory, quote| {
        let frozen = DatedCpiBondCurveHelper::try_new(
            bond,
            today,
            settlement,
            dc.clone(),
            history,
            Some(&cpi),
            quote,
        )
        .and_then(|h| h.implied_quote(&discount));
        let linker =
            DatedCpiLinkerQuote::new(bond.clone(), settlement, quote, MonthlyZeroPillar::LastUsed)
                .unwrap()
                .implied_quote(&cpi, today, history, &discount, &dc);
        [frozen, linker]
    };
    let bullet = short_linker(d(2024, 1, 1), d(2024, 7, 1), None);
    let april = MonthlyCpiHistory::try_new(&idx, vec![(d(2024, 4, 1), 120.)]).unwrap();
    // April determines both payment amounts. March only affects accrued or real conversion.
    for p in prices(&bullet, &april, Nominal(Dirty(100.))) {
        near(p.unwrap(), 122.4, 1e-13);
    }
    let missing = |m| {
        std::array::from_fn(|_| {
            Err(CpiBondHelperError::Cpi(DatedCpiError::MissingFixing(d(
                2024, m, 1,
            ))))
        })
    };
    for q in [Nominal(Clean(100.)), Real(Clean(100.)), Real(Dirty(100.))] {
        assert_eq!(prices(&bullet, &april, q), missing(3));
    }
    let march = MonthlyCpiHistory::try_new(&idx, vec![(d(2024, 3, 1), 117.)]).unwrap();
    assert_eq!(prices(&bullet, &march, Nominal(Dirty(100.))), missing(4));

    // The July coupon detached between valuation and settlement. Only the
    // five-month December stub and principal belong to the buyer.
    let detached = short_linker(d(2024, 1, 1), d(2024, 12, 1), Some(5));
    let dirty = 1.2 * (100. + 4. * 5. / 12.);
    let clean = dirty + 1.17 * 4. * 4. / 360.;
    for (q, expected) in [
        (Nominal(Dirty(100.)), dirty),
        (Nominal(Clean(100.)), clean),
        (Real(Dirty(100.)), dirty / 1.17),
        (Real(Clean(100.)), clean / 1.17),
    ] {
        for p in prices(&detached, &march, q) {
            near(p.unwrap(), expected, 1e-13);
        }
    }
}

#[test]
fn linker_calibration_tape_excludes_primal_trials() {
    let today = d(2024, 2, 1);
    let base = d(2024, 1, 1);
    let maturity = d(2024, 7, 1);
    let dc = DayCounter::Act365Fixed;
    let bond = short_linker(base, maturity, None);
    let history = MonthlyCpiHistory::try_new(
        &MonthlyCpiIndex::uk_rpi(),
        vec![(d(2023, 11, 1), 99.), (base, 100.)],
    )
    .unwrap();
    let t = f64::from(d(2024, 4, 1) - base) / 365.;
    let pay = f64::from(maturity - today) / 365.;
    let run = |z: f64, active| {
        let _scope = TapeScope::guard();
        let q = 102. * (1. + z).powf(t) * (-0.03 * pay).exp();
        let price = TapeScope::with_active(|t| t.input(q));
        let rate = if active {
            TapeScope::with_active(|t| t.input(0.03))
        } else {
            TapeVar::from_f64(0.03)
        };
        let helper = DatedCpiLinkerQuote::new(
            bond.clone(),
            today,
            CpiBondMarketQuote::Nominal(DatedBondPrice::Dirty(price)),
            MonthlyZeroPillar::LastUsed,
        )
        .unwrap();
        let curve = bootstrap_cpi_curve_from_linkers(
            MonthlyZeroTerms {
                reference_date: today,
                base_month: base,
                base_cpi: 100.,
                clock: dc.clone(),
                seasonality: None,
                extrapolation: MonthlyZeroExtrapolation::Reject,
            },
            today,
            &history,
            &FlatForwardCurve::new(today, rate),
            &dc,
            &[helper],
            None,
        )
        .unwrap();
        let fitted = curve.rates()[1];
        near(fitted.val(), z, 1e-12);
        let g = TapeScope::gradient_from(fitted);
        near(g.gradient(price), (1. + z) / (q * t), 1e-12);
        if active {
            near(g.gradient(rate), (1. + z) * pay / t, 1e-12);
        }
        TapeScope::with_active(|t| t.len())
    };
    for active in [false, true] {
        assert_eq!(run(0.02, active), run(0.10, active));
    }
}

#[test]
fn real_linker_at_the_curve_origin_has_unit_settlement_discount() {
    let (today, cal, idx, history, _) = uk_2010_market();
    let bond = make_uk_linker(
        &cal,
        &idx,
        d(2008, 12, 15),
        d(2011, 12, 15),
        212.9,
        0.,
        CpiInterpolation::Flat,
    );
    let dc = DayCounter::Act360IncludeLast;
    let helper = DatedCpiBondCurveHelper::try_new_real_curve(
        &bond,
        today,
        today,
        dc,
        &history,
        None,
        CpiBondMarketQuote::Real(DatedBondPrice::Dirty(100.)),
    )
    .unwrap();
    let rate = Dual::<1>::variable(0.04, 0);
    let curve = FlatForwardCurve::new(today, rate);
    let t = helper.pillar_time(today);
    let expected = 100. * (-rate.val * t).exp();
    let price = helper.implied_quote(&curve).unwrap();
    near(price.val, expected, 3e-14);
    near(price.d[0], -t * expected, 6e-14);
    assert_eq!(helper.pillar_time(helper.latest_payment_date()), 0.);
}

#[test]
fn cpi_bond_curve_helper_matches_quantlib_156c70ecb_and_calibrated_curve_system_jet2() {
    let (eval, cal, idx, history, cpi_curve) = uk_2010_market();
    let clock = DayCounter::Act365Fixed;

    let specs = [
        (
            d(2008, 12, 15),
            d(2011, 12, 15),
            212.9,
            0.02,
            CpiBondMarketQuote::Nominal(DatedBondPrice::Clean(105.50)),
            d(2011, 12, 15),
            0.9351212880137388,
        ),
        (
            d(2008, 12, 15),
            d(2013, 12, 15),
            212.9,
            0.0225,
            CpiBondMarketQuote::Nominal(DatedBondPrice::Dirty(111.25)),
            d(2013, 12, 16),
            0.8774025815538641,
        ),
        (
            d(2008, 12, 15),
            d(2016, 12, 15),
            212.9,
            0.025,
            CpiBondMarketQuote::Nominal(DatedBondPrice::Clean(118.40)),
            d(2016, 12, 15),
            0.7914842191398973,
        ),
    ];

    let build_helpers = |bumps: [f64; 3]| -> Vec<DatedCpiBondCurveHelper> {
        specs
            .iter()
            .zip(bumps)
            .map(|(&(issue, mat, base, rate, q, exp_pillar, _), dq)| {
                let bond =
                    make_uk_linker(&cal, &idx, issue, mat, base, rate, CpiInterpolation::Linear);
                let settle = bond.settlement_date(eval, &cal, 2).unwrap();
                let bumped = q.map_value(|x| x + dq);
                let h = DatedCpiBondCurveHelper::try_new(
                    &bond,
                    eval,
                    settle,
                    clock.clone(),
                    &history,
                    Some(&cpi_curve),
                    bumped,
                )
                .unwrap();
                assert_eq!(h.latest_payment_date(), exp_pillar);
                h
            })
            .collect()
    };

    let helpers = build_helpers([0.0; 3]);
    let refs: Vec<&dyn SingleCurveHelper> = helpers.iter().map(|h| h as _).collect();
    let curve = bootstrap_piecewise_curve_helpers(eval, &refs).unwrap();

    // 1. Exact pillar & off-pillar DF verification against compiled QuantLib 156c70ecb oracle.
    for (h, &(_, _, _, _, q, pillar, exp_df)) in helpers.iter().zip(&specs) {
        let t = clock.year_fraction(eval, pillar, None, None);
        near(curve.discount_factor(t), exp_df, 1e-11);
        near(h.implied_quote(&curve).unwrap(), q.raw_value(), 1e-12);
    }
    near(
        curve.discount_factor(clock.year_fraction(eval, d(2012, 6, 15), None, None)),
        0.9203450584515616,
        1e-11,
    );
    near(
        curve.discount_factor(clock.year_fraction(eval, d(2015, 3, 15), None, None)),
        0.8407023674124703,
        1e-11,
    );

    // 2. CalibratedCurveSystem exact first-order DV01 and second-order Dual2<2> quote Hessians!
    let sys = CalibratedCurveSystem::from_single_curve_helpers(eval, &refs).unwrap();
    let target_bond = make_uk_linker(
        &cal,
        &idx,
        d(2009, 6, 15),
        d(2015, 6, 15),
        213.4,
        0.0275,
        CpiInterpolation::Linear,
    );
    let target_settle = target_bond.settlement_date(eval, &cal, 2).unwrap();
    let times = sys.curves[0].times.clone();

    let (val, dv01, gamma) = sys
        .try_value_par_dv01_and_gamma(|theta| {
            let slice = DiscountCurveSlice::new(eval, &times, theta);
            target_bond
                .price(
                    eval,
                    &history,
                    &slice,
                    &clock,
                    CpiBondDates {
                        book: eval,
                        settlement: target_settle,
                        include_book_date_cash: false,
                    },
                    |m| {
                        Ok::<_, CpiBondHelperError>(ql_ad::TapeVar::from_f64(
                            cpi_curve.monthly_level(m)?,
                        ))
                    },
                )
                .unwrap()
                .settlement_value
        })
        .unwrap();

    let reprice_bumped = |bumps: [f64; 3]| -> f64 {
        let hs = build_helpers(bumps);
        let rs: Vec<&dyn SingleCurveHelper> = hs.iter().map(|h| h as _).collect();
        let c = bootstrap_piecewise_curve_helpers(eval, &rs).unwrap();
        target_bond
            .price(
                eval,
                &history,
                &c,
                &clock,
                CpiBondDates {
                    book: eval,
                    settlement: target_settle,
                    include_book_date_cash: false,
                },
                |m| Ok::<_, CpiBondHelperError>(cpi_curve.monthly_level(m)?),
            )
            .unwrap()
            .settlement_value
    };

    near(val, reprice_bumped([0.0; 3]), 1e-12);
    let h = 1e-3;
    for a in 0..3 {
        let mut up = [0.0; 3];
        let mut dn = [0.0; 3];
        up[a] = h;
        dn[a] = -h;
        let fd_grad = (reprice_bumped(up) - reprice_bumped(dn)) / (2.0 * h);
        near(dv01[a], fd_grad, 1e-6);

        let fd_diag = (reprice_bumped(up) - 2.0 * val + reprice_bumped(dn)) / (h * h);
        near(gamma[(a, a)], fd_diag, 2e-5);

        for b in (a + 1)..3 {
            let mut pp = [0.0; 3];
            let mut pm = [0.0; 3];
            let mut mp = [0.0; 3];
            let mut mm = [0.0; 3];
            pp[a] = h;
            pp[b] = h;
            pm[a] = h;
            pm[b] = -h;
            mp[a] = -h;
            mp[b] = h;
            mm[a] = -h;
            mm[b] = -h;
            let fd_cross = (reprice_bumped(pp) - reprice_bumped(pm) - reprice_bumped(mp)
                + reprice_bumped(mm))
                / (4.0 * h * h);
            near(gamma[(a, b)], fd_cross, 2e-5);
            near(gamma[(b, a)], gamma[(a, b)], 1e-13);
        }
    }
}

#[test]
fn real_quote_convention_and_implied_real_discount_curve_bootstrap_cleanly() {
    let (eval, cal, idx, history, cpi_curve) = uk_2010_market();
    let clock = DayCounter::Act365Fixed;
    let nom_disc = FlatForwardCurve::with_day_counter(eval, 0.038, clock.clone());

    let mats = [d(2012, 6, 15), d(2014, 6, 15), d(2017, 6, 15)];
    let rates = [0.015, 0.02, 0.025];
    let mut nom_helpers = Vec::new();
    let mut real_quote_nom_helpers = Vec::new();
    let mut real_curve_helpers = Vec::new();
    let mut real_curve_from_nom_helpers = Vec::new();

    for (i, (&mat, &rate)) in mats.iter().zip(&rates).enumerate() {
        let bond = make_uk_linker(
            &cal,
            &idx,
            d(2009, 6, 15),
            mat,
            213.4,
            rate,
            CpiInterpolation::Linear,
        );
        let settle = bond.settlement_date(eval, &cal, 2).unwrap();
        let val = bond
            .price(
                eval,
                &history,
                &nom_disc,
                &clock,
                CpiBondDates {
                    book: eval,
                    settlement: settle,
                    include_book_date_cash: false,
                },
                |m| Ok::<_, CpiBondHelperError>(cpi_curve.monthly_level(m)?),
            )
            .unwrap();
        let nq = val.nominal_quote.unwrap();
        let ir = bond
            .index_ratio(settle, eval, &history, |m| {
                Ok::<_, CpiBondHelperError>(cpi_curve.monthly_level(m)?)
            })
            .unwrap();
        let rq = nq.to_real(ir).unwrap();

        let (q_nom, q_real) = if i == 1 {
            (
                CpiBondMarketQuote::Nominal(DatedBondPrice::Dirty(nq.dirty_per_100)),
                CpiBondMarketQuote::Real(DatedBondPrice::Dirty(rq.dirty_per_100)),
            )
        } else {
            (
                CpiBondMarketQuote::Nominal(DatedBondPrice::Clean(nq.clean_per_100)),
                CpiBondMarketQuote::Real(DatedBondPrice::Clean(rq.clean_per_100)),
            )
        };
        nom_helpers.push(
            DatedCpiBondCurveHelper::try_new(
                &bond,
                eval,
                settle,
                clock.clone(),
                &history,
                Some(&cpi_curve),
                q_nom,
            )
            .unwrap(),
        );
        real_quote_nom_helpers.push(
            DatedCpiBondCurveHelper::try_new(
                &bond,
                eval,
                settle,
                clock.clone(),
                &history,
                Some(&cpi_curve),
                q_real,
            )
            .unwrap(),
        );

        // Real curve helpers: price on a synthetic real curve of 0.8%.
        let real_disc = FlatForwardCurve::with_day_counter(eval, 0.008, clock.clone());
        let real_px = bond.real_bond();
        let real_dirty = {
            let s_df = real_disc.discount_factor(clock.year_fraction(eval, settle, None, None));
            real_px
                .cashflows()
                .iter()
                .filter(|cf| cf.payment_date > settle)
                .map(|cf| {
                    (cf.amount / 100.0)
                        * 100.0
                        * (real_disc.discount_factor(clock.year_fraction(
                            eval,
                            cf.payment_date,
                            None,
                            None,
                        )) / s_df)
                })
                .sum::<f64>()
        };
        let real_acc = real_px.accrued_per_100(settle).unwrap();
        let real_clean = real_dirty - real_acc;
        let rc_q = if i == 1 {
            CpiBondMarketQuote::Real(DatedBondPrice::Dirty(real_dirty))
        } else {
            CpiBondMarketQuote::Real(DatedBondPrice::Clean(real_clean))
        };
        let rc_nom_q = if i == 1 {
            CpiBondMarketQuote::Nominal(DatedBondPrice::Dirty(real_dirty * ir))
        } else {
            CpiBondMarketQuote::Nominal(DatedBondPrice::Clean(real_clean * ir))
        };
        // Real quote needs NO cpi_curve (`None`).
        real_curve_helpers.push(
            DatedCpiBondCurveHelper::try_new_real_curve(
                &bond,
                eval,
                settle,
                clock.clone(),
                &history,
                None,
                rc_q,
            )
            .unwrap(),
        );
        real_curve_from_nom_helpers.push(
            DatedCpiBondCurveHelper::try_new_real_curve(
                &bond,
                eval,
                settle,
                clock.clone(),
                &history,
                Some(&cpi_curve),
                rc_nom_q,
            )
            .unwrap(),
        );
    }

    let r1: Vec<&dyn SingleCurveHelper> = nom_helpers.iter().map(|h| h as _).collect();
    let r2: Vec<&dyn SingleCurveHelper> = real_quote_nom_helpers.iter().map(|h| h as _).collect();
    let c1 = bootstrap_piecewise_curve_helpers(eval, &r1).unwrap();
    let c2 = bootstrap_piecewise_curve_helpers(eval, &r2).unwrap();
    for (d1, d2) in c1.discounts.iter().zip(&c2.discounts) {
        near(*d1, *d2, 1e-13);
    }

    let rr1: Vec<&dyn SingleCurveHelper> = real_curve_helpers.iter().map(|h| h as _).collect();
    let rr2: Vec<&dyn SingleCurveHelper> =
        real_curve_from_nom_helpers.iter().map(|h| h as _).collect();
    let rc1 = bootstrap_piecewise_curve_helpers(eval, &rr1).unwrap();
    let rc2 = bootstrap_piecewise_curve_helpers(eval, &rr2).unwrap();
    for (d1, d2) in rc1.discounts.iter().zip(&rc2.discounts) {
        near(*d1, *d2, 1e-13);
    }
}

#[test]
fn bootstrap_cpi_curve_from_linkers_reprices_and_lifts_dual_dual2_and_tapevar() {
    let (eval, cal, idx, history, _) = uk_2010_market();
    let dc = DayCounter::Act365Fixed;
    let nom_rate = 0.036;
    let nom_disc = FlatForwardCurve::with_day_counter(eval, nom_rate, dc.clone());

    let pillars = [
        d(2011, 10, 1),
        d(2013, 10, 1),
        d(2015, 10, 1),
        d(2018, 10, 1),
    ];
    let true_rates = [0.026, 0.0285, 0.031, 0.0335];
    let mut curve_dates = vec![d(2010, 4, 1)];
    curve_dates.extend_from_slice(&pillars);
    let mut curve_rates = vec![true_rates[0]];
    curve_rates.extend_from_slice(&true_rates);

    let season_factors = [
        0.996, 0.998, 1.001, 1.003, 1.004, 1.002, 0.999, 0.998, 1.001, 1.002, 0.999, 0.99702811,
    ];
    let prod: f64 = season_factors[..11].iter().product();
    let mut normalized = season_factors;
    normalized[11] = 1.0 / prod;
    let seasonality = DatedMultiplicativeSeasonality::new(d(2010, 4, 1), normalized).unwrap();

    let terms = MonthlyZeroTerms {
        reference_date: eval,
        base_month: d(2010, 4, 1),
        base_cpi: 222.8,
        clock: dc.clone(),
        seasonality: None,
        extrapolation: MonthlyZeroExtrapolation::Reject,
    };
    let true_curve = MonthlyZeroCurve::new_with_seasonality(
        terms.clone(),
        curve_dates,
        curve_rates,
        Some(seasonality.clone()),
    )
    .unwrap();

    // Four ordered linkers whose LastUsed pillars match `pillars` (`[2011-10-01, ..., 2018-10-01]`).
    let maturities = [
        d(2011, 12, 15),
        d(2013, 12, 15),
        d(2015, 12, 15),
        d(2018, 12, 15),
    ];
    let real_coupons = [0.015, 0.020, 0.0225, 0.025];

    let mut bonds = Vec::with_capacity(4);
    let mut settles = Vec::with_capacity(4);
    let mut quotes_f64 = Vec::with_capacity(4);

    for (i, (&mat, &cpn)) in maturities.iter().zip(&real_coupons).enumerate() {
        let b = make_uk_linker(
            &cal,
            &idx,
            d(2009, 6, 15),
            mat,
            213.4,
            cpn,
            CpiInterpolation::Linear,
        );
        let settle = b.settlement_date(eval, &cal, 2).unwrap();
        let pv = b
            .price(
                eval,
                &history,
                &nom_disc,
                &dc,
                CpiBondDates {
                    book: eval,
                    settlement: settle,
                    include_book_date_cash: false,
                },
                |m| Ok::<_, CpiBondHelperError>(true_curve.monthly_level(m)?),
            )
            .unwrap()
            .nominal_quote
            .unwrap();
        let ir = b
            .index_ratio(settle, eval, &history, |m| {
                Ok::<_, CpiBondHelperError>(true_curve.monthly_level(m)?)
            })
            .unwrap();
        let rq = pv.to_real(ir).unwrap();
        let q = match i {
            0 => CpiBondMarketQuote::Nominal(DatedBondPrice::Clean(pv.clean_per_100)),
            1 => CpiBondMarketQuote::Nominal(DatedBondPrice::Dirty(pv.dirty_per_100)),
            2 => CpiBondMarketQuote::Real(DatedBondPrice::Clean(rq.clean_per_100)),
            _ => CpiBondMarketQuote::Real(DatedBondPrice::Dirty(rq.dirty_per_100)),
        };
        bonds.push(b);
        settles.push(settle);
        quotes_f64.push(q);
    }

    let helpers_f64: Vec<_> = (0..4)
        .map(|i| {
            let h = DatedCpiLinkerQuote::new(
                bonds[i].clone(),
                settles[i],
                quotes_f64[i],
                MonthlyZeroPillar::LastUsed,
            )
            .unwrap();
            assert_eq!(h.pillar_date(), pillars[i]);
            h
        })
        .collect();

    let cal_res = CalibratedLinkerCpiCurve::fit_with_seasonality(
        terms.clone(),
        eval,
        &history,
        &nom_disc,
        &dc,
        &helpers_f64,
        Some(seasonality.clone()),
    )
    .unwrap();
    for (got, &want) in cal_res.curve.rates()[1..].iter().zip(&true_rates) {
        near(*got, want, 1e-12);
    }
    for h in &helpers_f64 {
        near(
            h.implied_quote(&cal_res.curve, eval, &history, &nom_disc, &dc)
                .unwrap(),
            h.quote().raw_value(),
            1e-12,
        );
    }

    // Target off-pillar linker priced on the calibrated CPI curve.
    let hold_bond = make_uk_linker(
        &cal,
        &idx,
        d(2010, 3, 15),
        d(2016, 9, 15),
        220.7,
        0.018,
        CpiInterpolation::Linear,
    );
    let hold_settle = hold_bond.settlement_date(eval, &cal, 2).unwrap();

    // 1. Dual<4> quote-seed projection vs bootstrap_cpi_curve_from_linkers<Dual<4>> vs FD.
    let seeds: [[f64; 4]; 4] = std::array::from_fn(|i| std::array::from_fn(|j| f64::from(i == j)));
    let seeded_curve = cal_res.with_quote_seeds(&seeds).unwrap();
    let helpers_d4: Vec<DatedCpiLinkerQuote<Dual<4>>> = (0..4)
        .map(|i| {
            DatedCpiLinkerQuote::new(
                bonds[i].clone(),
                settles[i],
                quotes_f64[i].map_value(|v| Dual::variable(v, i)),
                MonthlyZeroPillar::LastUsed,
            )
            .unwrap()
        })
        .collect();
    let nom_d4 =
        FlatForwardCurve::with_day_counter(eval, Dual::<4>::from_value(nom_rate), dc.clone());
    let lifted_d4 = bootstrap_cpi_curve_from_linkers(
        terms.clone(),
        eval,
        &history,
        &nom_d4,
        &dc,
        &helpers_d4,
        Some(seasonality.clone()),
    )
    .unwrap();
    for (a, b) in seeded_curve.rates().iter().zip(lifted_d4.rates()) {
        near(a.val, b.val, 1e-13);
        for k in 0..4 {
            near(a.d[k], b.d[k], 1e-11);
        }
    }

    // 2. Dual2<3> & TapeVar second-order IFT Hessian wrt quotes[1], quotes[3], and nom_rate!
    let eval_d2 = |dq1: Dual2<3>, dq3: Dual2<3>, r_nom: Dual2<3>| -> Dual2<3> {
        let hs: Vec<DatedCpiLinkerQuote<Dual2<3>>> = (0..4)
            .map(|i| {
                let q = match i {
                    1 => quotes_f64[i].map_value(|v| Dual2::from_value(v) + dq1),
                    3 => quotes_f64[i].map_value(|v| Dual2::from_value(v) + dq3),
                    _ => quotes_f64[i].map_value(Dual2::from_value),
                };
                DatedCpiLinkerQuote::new(
                    bonds[i].clone(),
                    settles[i],
                    q,
                    MonthlyZeroPillar::LastUsed,
                )
                .unwrap()
            })
            .collect();
        let disc = FlatForwardCurve::with_day_counter(eval, r_nom, dc.clone());
        let cpi = bootstrap_cpi_curve_from_linkers(
            terms.clone(),
            eval,
            &history,
            &disc,
            &dc,
            &hs,
            Some(seasonality.clone()),
        )
        .unwrap();
        hold_bond
            .price(
                eval,
                &history,
                &disc,
                &dc,
                CpiBondDates {
                    book: eval,
                    settlement: hold_settle,
                    include_book_date_cash: false,
                },
                |m| Ok::<_, CpiBondHelperError>(cpi.monthly_level(m)?),
            )
            .unwrap()
            .settlement_value
    };

    let jet2 = eval_d2(
        Dual2::variable(0.0, 0),
        Dual2::variable(0.0, 1),
        Dual2::variable(nom_rate, 2),
    );

    // Cross-check Dual2<3> against Hessian-enabled TapeVar AND verify TapeScope::rollback_on_err!
    let guard = TapeScope::guard_with_hessian();
    let v_dq1 = TapeScope::with_active(|t| t.input(0.0));
    let v_dq3 = TapeScope::with_active(|t| t.input(0.0));
    let v_rnom = TapeScope::with_active(|t| t.input(nom_rate));

    let hs_tv: Vec<DatedCpiLinkerQuote<ql_ad::TapeVar>> = (0..4)
        .map(|i| {
            let q = match i {
                1 => quotes_f64[i].map_value(|v| ql_ad::TapeVar::from_f64(v) + v_dq1),
                3 => quotes_f64[i].map_value(|v| ql_ad::TapeVar::from_f64(v) + v_dq3),
                _ => quotes_f64[i].map_value(ql_ad::TapeVar::from_f64),
            };
            DatedCpiLinkerQuote::new(bonds[i].clone(), settles[i], q, MonthlyZeroPillar::LastUsed)
                .unwrap()
        })
        .collect();
    let disc_tv = FlatForwardCurve::with_day_counter(eval, v_rnom, dc.clone());

    // Verify TapeScope::rollback_on_err rewinds internal AD ops when bootstrap fails (e.g. unsorted pillars).
    let mut bad_hs_tv = hs_tv.clone();
    bad_hs_tv.swap(1, 2);
    let mark_err = TapeScope::with_active(|t| t.ops.len());
    assert!(
        bootstrap_cpi_curve_from_linkers(
            terms.clone(),
            eval,
            &history,
            &disc_tv,
            &dc,
            &bad_hs_tv,
            Some(seasonality.clone()),
        )
        .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.ops.len()), mark_err);
    let cpi_tv = bootstrap_cpi_curve_from_linkers(
        terms.clone(),
        eval,
        &history,
        &disc_tv,
        &dc,
        &hs_tv,
        Some(seasonality.clone()),
    )
    .unwrap();
    let out_tv = hold_bond
        .price(
            eval,
            &history,
            &disc_tv,
            &dc,
            CpiBondDates {
                book: eval,
                settlement: hold_settle,
                include_book_date_cash: false,
            },
            |m| Ok::<_, CpiBondHelperError>(cpi_tv.monthly_level(m)?),
        )
        .unwrap()
        .settlement_value;
    let mut tape = guard.stop().expect("active Hessian tape");
    let (tv_val, tv_grad, tv_hess) = tape.value_grad_and_hessian(&out_tv, &[v_dq1, v_dq3, v_rnom]);
    tape.clear();

    near(tv_val, jet2.val, 1e-11);
    for a in 0..3 {
        near(tv_grad[a], jet2.d1[a], 1e-9);
        for b in 0..3 {
            near(tv_hess[a][b], jet2.d2[a][b], 1e-7);
        }
    }

    // Central finite-difference check on quote and rate Hessian entries.
    let eval_f64 = |dq1: f64, dq3: f64, r: f64| -> f64 {
        eval_d2(
            Dual2::from_value(dq1),
            Dual2::from_value(dq3),
            Dual2::from_value(r),
        )
        .val
    };
    let hq = 1e-3;
    let hr = 1e-5;
    near(
        jet2.d1[0],
        (eval_f64(hq, 0.0, nom_rate) - eval_f64(-hq, 0.0, nom_rate)) / (2.0 * hq),
        1e-7,
    );
    near(
        jet2.d1[2],
        (eval_f64(0.0, 0.0, nom_rate + hr) - eval_f64(0.0, 0.0, nom_rate - hr)) / (2.0 * hr),
        1e-5,
    );
    let fd_cross_q1_r = (eval_f64(hq, 0.0, nom_rate + hr)
        - eval_f64(hq, 0.0, nom_rate - hr)
        - eval_f64(-hq, 0.0, nom_rate + hr)
        + eval_f64(-hq, 0.0, nom_rate - hr))
        / (4.0 * hq * hr);
    near(jet2.d2[0][2], fd_cross_q1_r, 1e-4);
}

#[test]
fn real_quote_converts_small_index_ratios_before_scaling_to_points() {
    let a = d(2024, 6, 25);
    let bond = short_linker(d(2024, 1, 1), d(2024, 7, 1), None);
    let h = MonthlyCpiHistory::try_new(
        &bond.terms().index,
        vec![(d(2024, 3, 1), 1e-305), (d(2024, 4, 1), 1e-305)],
    )
    .unwrap();
    let quote = CpiBondMarketQuote::Real(DatedBondPrice::Dirty(102.));
    let dc = DayCounter::Act365Fixed;
    let flat = FlatForwardCurve::new(a, 0.);
    let nominal =
        DatedCpiBondCurveHelper::try_new(&bond, a, a, dc.clone(), &h, None, quote).unwrap();
    let real =
        DatedCpiBondCurveHelper::try_new_real_curve(&bond, a, a, dc, &h, None, quote).unwrap();
    near(nominal.implied_quote(&flat).unwrap(), 102., 2e-13);
    near(real.implied_quote(&flat).unwrap(), 102., 2e-13);
}
