mod common;

use common::{near, ymd};
use ql_ad::{ArenaTape, Dual, Dual2, Real, TapeScope, TapeVar};
use ql_curves::{
    Compounding, FixingPolicy, FlatForwardCurve, IndexFixings, InterestRate, RateIndex,
    SwapPayment, SwapValuationDates, YieldTermStructure,
};
use ql_instruments::{
    DatedIborSwap, DatedIborSwapTerms, IborCouponConvention, IborCouponForecast, IndexMarket,
    SwapType, YieldCashflow, try_cashflows_npv_at_yield,
};
use ql_math::{brent_solve, probabilist_gauss_hermite};
use ql_models::HullWhite1F;
use ql_rates::{
    CashAnnuityModel, DatedBermudanSwaption, DatedCapFloor, DatedCapFloorStrike, DatedCapFloorlet,
    DatedEuropeanSwaption, DatedMarkovFunctional, DatedSwapIndex, DatedSwapIndexTerms,
    DatedSwaptionSettlement, FdHullWhiteSwaptionEngine, FdSwaptionScheme, Gaussian1dCapFloorEngine,
    HwExerciseRight, MarkovFunctionalError, MfCalibrationInstrument, MfModelSettings,
    MfPayoffExtrapolation, MfSmilePretreatment, MfSmileSource, MfStateProcess, OptionletModel,
    SwaptionVolQuote,
};
use ql_time::{
    BitsetCalendar, BusinessDayConvention, Date, DateGenerationRule, DayCounter, Frequency, Period,
    ScheduleBuilder, Thirty360Convention,
};
use std::sync::Arc;

fn clean_ibor_6m() -> Arc<RateIndex> {
    Arc::new(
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
    )
}

fn clean_swap_index_1y(ibor: Arc<RateIndex>) -> DatedSwapIndex {
    DatedSwapIndex::new(
        DatedSwapIndexTerms {
            family_name: "CleanSwap1Y".into(),
            tenor: Period::Years(5),
            fixing_days: 0,
            fixing_calendar: Arc::new(BitsetCalendar::null_calendar()),
            fixed_leg_tenor: Period::Years(1),
            fixed_leg_convention: BusinessDayConvention::Unadjusted,
            fixed_leg_clock: DayCounter::Act365Fixed,
            ibor_index: ibor,
            forecast: IborCouponForecast::AtPar,
        },
        vec![],
    )
    .unwrap()
}

fn build_clean_swap(
    start: Date,
    end: Date,
    notional: f64,
    ibor: Arc<RateIndex>,
    side: SwapType,
) -> DatedIborSwap {
    let cal = Arc::new(BitsetCalendar::null_calendar());
    let fixed_sched = ScheduleBuilder::new(start, end, Period::Years(1), cal.clone())
        .convention(BusinessDayConvention::Unadjusted)
        .termination_convention(BusinessDayConvention::Unadjusted)
        .rule(DateGenerationRule::Forward)
        .build();
    let float_sched = ScheduleBuilder::new(start, end, Period::Months(6), cal.clone())
        .convention(BusinessDayConvention::Unadjusted)
        .termination_convention(BusinessDayConvention::Unadjusted)
        .rule(DateGenerationRule::Forward)
        .build();
    let pay = SwapPayment {
        calendar: &cal,
        convention: BusinessDayConvention::Unadjusted,
        lag_business_days: 0,
    };
    DatedIborSwap::from_schedules(
        &fixed_sched,
        &float_sched,
        DatedIborSwapTerms {
            side,
            notional,
            index: ibor,
            fixed_tenor: Period::Years(1),
            float_tenor: Period::Months(6),
            fixed_clock: DayCounter::Act365Fixed,
            float_clock: DayCounter::Act365Fixed,
            fixed_payment: pay,
            float_payment: pay,
            coupon_convention: IborCouponConvention::default(),
        },
    )
    .unwrap()
}

#[test]
fn kahale_skipped_knots_and_fitted_pieces_stay_aligned() {
    let origin = ymd(2023, 1, 1);
    let curve = FlatForwardCurve::new(origin, 0.03);
    let settings = MfModelSettings::default()
        .with_y_grid_points(5)
        .with_gauss_hermite_points(8)
        .with_smile_pretreatment(MfSmilePretreatment::Kahale {
            interpolate_interior: true,
            exponential_extrapolation: false,
            delete_arbitrage_points: false,
            moneyness_checkpoints: vec![0.75, 1., 1.01, 1.1],
        });
    let model = DatedMarkovFunctional::from_caplet_smiles(
        &curve,
        DayCounter::Act365Fixed,
        0.02,
        vec![],
        vec![0.01],
        &[(
            origin.add_days(365),
            MfSmileSource::flat_shifted_black(0.02, 0.01),
        )],
        &clean_ibor_6m(),
        settings,
    )
    .unwrap();
    assert!(model.martingale_residual(0).unwrap().abs() < 1e-12);
    assert!(
        model.discrete_numeraire_surface()[1]
            .windows(2)
            .all(|p| p[0] >= p[1])
    );
}

#[test]
fn narrow_normal_smile_inversion_differentiates_the_actual_call_spread() {
    let origin = ymd(2023, 1, 1);
    let expiry = origin.add_days(365);
    let dc = DayCounter::Act365Fixed;
    let yf = dc.year_fraction(expiry, expiry.add_months(6, false), None, None);
    type J = ql_ad::Jet1<Dual2<1>>;
    let c = J::from_f64;
    let curve = FlatForwardCurve::new(origin, c(0.03));
    let settings = MfModelSettings::default()
        .with_y_grid_points(4)
        .with_y_std_devs(4.)
        .with_gauss_hermite_points(12)
        .with_adjust_yts(false)
        .with_digital_gap(1e-7)
        .with_market_rate_accuracy(1e-15)
        .with_smile_pretreatment(MfSmilePretreatment::None);
    let sigma = J::variable(Dual2::variable(1e-7, 0));
    let model = DatedMarkovFunctional::from_caplet_smiles(
        &curve,
        dc,
        c(0.02),
        vec![],
        vec![c(0.01)],
        &[(expiry, MfSmileSource::flat_normal(sigma))],
        &clean_ibor_6m(),
        settings,
    )
    .unwrap();

    // At y = 1 solve [C(K-g/2) - C(K+g/2)] / g = Phi(-1).
    // Implicit derivatives from Gaussian CDFs and densities at the two
    // strikes, holding the absolute gap fixed, evaluated at 85 digits.
    let num = model.discrete_numeraire_surface()[1][5];
    let rate = (c((0.03 * yf).exp()) / num - 1.) / yf;
    let atm = model.slice_diagnostics().unwrap()[0].atm_rate;
    near(
        (rate.val() - atm.val()) / sigma.val(),
        1.04147637349329,
        2e-8,
    );
    near(rate.v.d1[0], 0.9589358156086232, 2e-10);
    near(rate.v.d2[0][0] * sigma.val(), 0.08077238319931867, 2e-10);
    near(
        rate.dv.d2[0][0] * sigma.val().powi(2),
        -0.23633768508369023,
        2e-10,
    );
}

#[test]
fn normal_sabr_clamps_the_quote_but_prices_the_actual_digital_strikes() {
    let origin = ymd(2023, 1, 1);
    let expiry = origin.add_days(365);
    let dc = DayCounter::Act365Fixed;
    let yf = dc.year_fraction(expiry, expiry.add_months(6, false), None, None);
    let ibor = clean_ibor_6m();
    let vanilla = DatedMarkovFunctional::from_caplet_smiles(
        &FlatForwardCurve::new(origin, 0.03),
        dc.clone(),
        0.02,
        vec![],
        vec![0.01],
        &[(
            expiry,
            MfSmileSource::Sabr {
                alpha: 0.02,
                beta: 0.5,
                nu: 0.4,
                rho: -0.25,
                shift: 0.,
                normal: true,
            },
        )],
        &ibor,
        MfModelSettings::default().with_y_grid_points(8),
    )
    .unwrap();
    assert!(vanilla.martingale_residual(0).unwrap().abs() < 1e-12);

    // At y = -1 both sides of the put spread are below -shift.
    // Hagan's normal quote at shifted K=1e-5 has a closed form for beta=1, nu=0.
    let f = 2e-6_f64;
    let k = 1e-5_f64;
    let alpha = Dual2::<1>::variable(0.5, 0);
    let c = Dual2::<1>::from_value;
    let d = (f / k).ln().powi(2);
    let fixed_vol =
        alpha * (f * k).sqrt() * (1. + d / 24. + d * d / 1920.) * (c(1.) - alpha * alpha / 24.);
    for shift in [0., 0.01] {
        let r = ((f - shift) * yf).ln_1p() / yf;
        let curve = FlatForwardCurve::new(origin, c(r));
        let state_rate = |source| {
            let model = DatedMarkovFunctional::from_caplet_smiles(
                &curve,
                dc.clone(),
                c(0.02),
                vec![],
                vec![c(0.01)],
                &[(expiry, source)],
                &ibor,
                MfModelSettings::default()
                    .with_smile_pretreatment(MfSmilePretreatment::None)
                    .with_y_grid_points(4)
                    .with_y_std_devs(4.)
                    .with_rate_bounds(-0.02, 0.05)
                    .with_adjust_yts(false)
                    .with_digital_gap(1e-7)
                    .with_market_rate_accuracy(1e-15),
            )
            .unwrap();
            (c((r * yf).exp()) / model.discrete_numeraire_surface()[1][3] - 1.) / yf
        };
        let observed = state_rate(MfSmileSource::Sabr {
            alpha,
            beta: 1.,
            rho: c(0.),
            nu: c(0.),
            shift,
            normal: true,
        });
        let expected = state_rate(MfSmileSource::flat_normal(fixed_vol));
        assert!(expected.val + 5e-8 < -shift);
        near(observed.val, expected.val, 3e-15);
        near(observed.d1[0], expected.d1[0], 2e-14);
        near(observed.d2[0][0], expected.d2[0][0], 2e-13);
    }
}

#[test]
fn narrow_market_rate_bounds_do_not_reverse_the_digital_bracket() {
    let origin = ymd(2023, 1, 1);
    let expiry = origin.add_days(365);
    let dc = DayCounter::Act365Fixed;
    let yf = dc.year_fraction(expiry, expiry.add_months(6, false), None, None);
    let curve = FlatForwardCurve::new(origin, (0.03 * yf).ln_1p() / yf);
    let model = DatedMarkovFunctional::from_caplet_smiles(
        &curve,
        dc,
        0.02,
        vec![],
        vec![0.01],
        &[(expiry, MfSmileSource::flat_normal(0.01))],
        &clean_ibor_6m(),
        MfModelSettings::default()
            .with_smile_pretreatment(MfSmilePretreatment::None)
            .with_rate_bounds(0.0299996, 0.0300004)
            .with_y_grid_points(8),
    )
    .unwrap();
    assert!(model.martingale_residual(0).unwrap().abs() < 1e-12);
}

#[test]
fn tiny_flat_rates_keep_their_sign_in_the_calibration_forwards() {
    let origin = ymd(2023, 1, 1);
    let expiry = origin.add_days(365);
    let dc = DayCounter::Act365Fixed;
    let ibor = clean_ibor_6m();
    let swap = clean_swap_index_1y(ibor.clone());
    for r in [-1e-18, 1e-18] {
        let c = FlatForwardCurve::new(origin, Dual::<1>::variable(r, 0));
        let settings = MfModelSettings::default()
            .with_smile_pretreatment(MfSmilePretreatment::None)
            .with_rate_bounds(-0.2, 0.2)
            .with_y_grid_points(8);
        let v = Dual::<1>::from_value;
        let source = MfSmileSource::flat_normal(v(0.01));
        let cap = DatedMarkovFunctional::from_caplet_smiles(
            &c,
            dc.clone(),
            v(0.02),
            vec![],
            vec![v(0.01)],
            &[(expiry, source.clone())],
            &ibor,
            settings.clone(),
        )
        .unwrap();
        let swpt = DatedMarkovFunctional::from_swaption_smiles(
            &c,
            dc.clone(),
            v(0.02),
            vec![],
            vec![v(0.01)],
            &[(expiry, Period::Years(1), source)],
            &swap,
            settings,
        )
        .unwrap();
        for model in [cap, swpt] {
            let diag = &model.slice_diagnostics().unwrap()[0];
            for g in [diag.atm_rate, diag.market_zero_rate] {
                near(g.val / r, 1., 1e-14);
                near(g.d[0], 1., 1e-14);
            }
        }
    }
}

#[test]
fn mf_state_process_matches_cpp_quantlib_156c70ecb_oracle() {
    let proc = MfStateProcess::new(0.03_f64, vec![1.0, 3.0], vec![0.008, 0.012, 0.015]).unwrap();
    near(proc.expectation(0.5, 0.01, 4.0), 0.01, 1e-16);
    near(proc.std_deviation(0.5, 4.0), 0.02794977075202948, 1e-16);
    near(proc.variance(0.5, 4.0), 0.0007811896850910028, 1e-17);

    let proc0 = MfStateProcess::new(0.0_f64, vec![1.0, 3.0], vec![0.008, 0.012, 0.015]).unwrap();
    near(proc0.std_deviation(0.5, 4.0), 0.02564176280991617, 1e-16);
    near(proc0.variance(0.5, 4.0), 0.0006575000000000001, 1e-17);
}

#[test]
fn markov_functional_boundary_slopes_interpolate_the_four_end_knots() {
    let ref_date = ymd(2024, 6, 14);
    let expiry = ymd(2025, 6, 14);
    let curve = FlatForwardCurve::new(ref_date, 0.03);
    let model = DatedMarkovFunctional::from_swaption_smiles(
        &curve,
        DayCounter::Act365Fixed,
        0.02,
        vec![],
        vec![0.01],
        &[(expiry, Period::Years(3), MfSmileSource::flat_black(0.20))],
        &clean_swap_index_1y(clean_ibor_6m()),
        MfModelSettings {
            monotonic_spline: false,
            ..MfModelSettings::default()
                .with_y_grid_points(8)
                .with_y_std_devs(4.)
                .with_smile_pretreatment(MfSmilePretreatment::None)
        },
    )
    .unwrap();
    let t = model.time_from_reference(expiry).unwrap();
    let z = model.y_grid_standard();
    for (x, h) in [(z[0], z[1] - z[0]), (-z[0], z[0] - z[1])] {
        // The same endpoint derivative from four samples of the first
        // cubic piece and from the four knots used by the boundary rule.
        let slope = |step: f64| {
            let [a, b, c, d] = [0., 1., 2., 3.].map(|i| model.numeraire(t, x + i * step));
            (18. * (b - a) - 9. * (c - a) + 2. * (d - a)) / (6. * step)
        };
        near(slope(h * 0.25), slope(h), 2e-13);
    }
}

#[test]
fn markov_functional_rejects_nonfinite_strike_lanes_and_payoffs() {
    type D = Dual<1>;
    let today = ymd(2024, 6, 14);
    let expiry = ymd(2025, 6, 14);
    let tenor = Period::Years(3);
    let dc = DayCounter::Act365Fixed;
    let curve = FlatForwardCurve::new(today, D::from_value(0.03));
    let ibor = clean_ibor_6m();
    let mf = DatedMarkovFunctional::from_swaption_smiles(
        &curve,
        dc.clone(),
        D::from_value(0.02),
        vec![],
        vec![D::from_value(0.01)],
        &[(expiry, tenor, MfSmileSource::flat_black(D::from_value(0.2)))],
        &clean_swap_index_1y(ibor.clone()),
        MfModelSettings::default()
            .with_y_grid_points(8)
            .with_smile_pretreatment(MfSmilePretreatment::None),
    )
    .unwrap();
    let history = IndexFixings::empty(&ibor);
    let market = IndexMarket {
        as_of: today,
        history: &history,
        policy: FixingPolicy::default(),
        forward: &curve,
        curve_clock: &dc,
    };
    for k in [
        D::from_value(f64::NAN),
        D {
            val: 10.0,
            d: [f64::NAN],
        },
    ] {
        for result in [
            mf.model_swaption_price_internal(expiry, tenor, k, true, false),
            mf.model_caplet_price_internal(expiry, k, true, false),
            mf.zerobond_option(
                expiry,
                expiry,
                ymd(2026, 6, 14),
                k,
                true,
                Some((&curve, &dc)),
            ),
            mf.price_caplet(expiry, &ibor, k, true, &market, &curve, &dc, 8, 6.0),
            mf.price_caplet(today, &ibor, k, true, &market, &curve, &dc, 8, 6.0),
        ] {
            assert!(matches!(
                result,
                Err(MarkovFunctionalError::InvalidInstrument)
            ));
        }
    }
    assert!(matches!(
        mf.model_swaption_price_internal(expiry, tenor, D::from_value(-f64::MAX), true, false),
        Err(MarkovFunctionalError::Numerical)
    ));
}

#[test]
fn gaussian_spot_overnight_rates_honor_past_resets_and_lockout() {
    type D = Dual<1>;
    let today = ymd(2024, 7, 8);
    let dc = DayCounter::Act365Fixed;
    let curve = FlatForwardCurve::new(today, D::variable(0.03, 0));
    let mf = DatedMarkovFunctional::from_caplet_smiles(
        &curve,
        dc.clone(),
        D::from_value(0.02),
        vec![],
        vec![D::from_value(0.01)],
        &[(
            ymd(2025, 7, 8),
            MfSmileSource::flat_black(D::from_value(0.2)),
        )],
        &clean_ibor_6m(),
        MfModelSettings::default()
            .with_y_grid_points(8)
            .with_smile_pretreatment(MfSmilePretreatment::None),
    )
    .unwrap();
    let gsr = ql_rates::DatedGsrModel::constant(
        today,
        dc.clone(),
        D::from_value(0.02),
        D::from_value(0.01),
        10.,
    )
    .unwrap();
    let index = Arc::new(RateIndex::sofr());
    let history = IndexFixings::try_new(
        &index,
        vec![
            (ymd(2024, 7, 1), 0.01),
            (ymd(2024, 7, 2), 0.09),
            (ymd(2024, 7, 3), 0.01),
            (ymd(2024, 7, 5), 0.09),
        ],
    )
    .unwrap();
    let market = IndexMarket {
        as_of: today,
        history: &history,
        policy: FixingPolicy::default(),
        forward: &curve,
        curve_clock: &dc,
    };
    for lockout_days in [0, 2] {
        let coupon = ql_instruments::OvernightCoupon::resolve(
            index.clone(),
            ymd(2024, 7, 1),
            ymd(2024, 7, 12),
            ymd(2024, 7, 15),
            DayCounter::Act360,
            ql_instruments::OvernightConvention {
                lockout_days,
                ..Default::default()
            },
        )
        .unwrap();
        let expected = coupon
            .value(&market, 1.0, D::one(), D::zero())
            .unwrap()
            .effective_index_rate;
        for rate in [
            mf.overnight_compounded_rate(&coupon, &market, today, D::zero())
                .unwrap(),
            gsr.overnight_compounded_rate(&coupon, &market, today, D::zero())
                .unwrap(),
        ] {
            assert_eq!(rate.val, expected.val);
            assert_eq!(rate.d, expected.d);
            assert!(rate.d[0] > 0.0);
        }
        if lockout_days == 2 {
            // As of July 9 only the July 9 deposit is reprojected. Its rate applies
            // on July 9, 10 and 11. Earlier resets keep their spot growth.
            let obs = ymd(2024, 7, 9);
            let maturity = ymd(2024, 7, 10);
            let z = D::from_value(0.7);
            let growth = curve.discount_factor(1. / 365.) / curve.discount_factor(2. / 365.);
            let tau = coupon.compounding_fraction().unwrap();
            let check = |rate: D, bond: D| {
                let target = ((D::one() + expected * tau) / (growth * bond).powf(3.) - 1.) / tau;
                near(rate.val, target.val, 1e-12);
                near(rate.d[0], target.d[0], 1e-11);
            };
            check(
                mf.overnight_compounded_rate(&coupon, &market, obs, z)
                    .unwrap(),
                mf.zerobond_at_dates(&curve, &dc, obs, maturity, z).unwrap(),
            );
            check(
                gsr.overnight_compounded_rate(&coupon, &market, obs, z)
                    .unwrap(),
                gsr.zerobond_at_dates(&curve, &dc, obs, maturity, z)
                    .unwrap(),
            );
        }
    }
}

#[test]
fn markov_functional_swaption_flat_and_sabr_kahale_match_cpp_156c70ecb_oracle() {
    let ref_date = ymd(2024, 6, 14);
    let dc = DayCounter::Act365Fixed;
    let curve = FlatForwardCurve::new(ref_date, 0.03_f64);
    let ibor = clean_ibor_6m();
    let swap_idx = clean_swap_index_1y(ibor.clone());

    let step_dates = vec![ymd(2025, 6, 14), ymd(2026, 6, 14)];
    let vols = vec![0.010, 0.012, 0.014];
    let expiries = [ymd(2025, 6, 14), ymd(2026, 6, 14), ymd(2027, 6, 14)];
    let tenors = [Period::Years(3), Period::Years(2), Period::Years(1)];

    let settings = MfModelSettings::default()
        .with_y_grid_points(16)
        .with_y_std_devs(7.0)
        .with_gauss_hermite_points(32)
        .with_smile_pretreatment(MfSmilePretreatment::None)
        .with_payoff_extrapolation(MfPayoffExtrapolation::Cubic);

    let slices: Vec<_> = expiries
        .iter()
        .copied()
        .zip(tenors.iter().copied())
        .map(|(e, ten)| (e, ten, MfSmileSource::flat_black(0.20)))
        .collect();

    let mf = DatedMarkovFunctional::from_swaption_smiles(
        &curve,
        dc.clone(),
        0.02,
        step_dates.clone(),
        vols,
        &slices,
        &swap_idx,
        settings,
    )
    .unwrap();

    // Martingale normalization residuals E^{T*}[1/N(t_i, y_{t_i})] - P(0, t_i)/P(0, T*) == 0
    for i in 0..mf.calibration_slices_len() {
        near(mf.martingale_residual(i).unwrap(), 0.0, 1e-13);
    }

    // Exact C++ QuantLib 156c70ecb numeraire & deflated zerobond surface values (marketRateAccuracy = 1e-7)
    near(mf.numeraire(0.0, 0.0), 0.8868475421427249, 1e-13);
    near(mf.numeraire(1.0, -1.0), 0.9300715328339368, 5e-8);
    near(mf.numeraire(1.0, 0.0), 0.9155333240917903, 5e-8);
    near(mf.numeraire(1.0, 1.0), 0.8982232562893643, 5e-8);
    near(
        mf.zerobond(1.0, 3.0, -1.0).unwrap(),
        0.9539363858240458,
        5e-8,
    );
    near(
        mf.zerobond(1.0, 3.0, 0.0).unwrap(),
        0.9431323834091142,
        5e-8,
    );
    near(mf.zerobond(1.0, 3.0, 1.0).unwrap(), 0.93003460831167, 5e-8);
    near(
        mf.zerobond(1.5, 2.5, 0.5).unwrap(),
        0.9676417114115418,
        5e-8,
    );

    let fixings = IndexFixings::empty(&ibor);
    let market = IndexMarket {
        as_of: ref_date,
        history: &fixings,
        policy: FixingPolicy::default(),
        forward: &curve,
        curve_clock: &dc,
    };

    let large_swap = build_clean_swap(
        expiries[0],
        ymd(2028, 6, 14),
        1e6,
        ibor.clone(),
        SwapType::Payer,
    );
    assert!(matches!(
        mf.price_european_swaption(
            &large_swap,
            expiries[0],
            f64::MAX / 2.0,
            f64::MAX,
            DatedSwaptionSettlement::Physical,
            &market,
            &curve,
            &dc,
            8,
            6.0,
        ),
        Err(MarkovFunctionalError::Numerical)
    ));

    let swap_2y2y = build_clean_swap(
        ymd(2026, 6, 14),
        ymd(2028, 6, 14),
        1.0,
        ibor.clone(),
        SwapType::Payer,
    );
    for (strike, cpp_npv) in [
        (0.020, 0.01923050951776593),
        (0.030, 0.006547769138675249),
        (0.045, 0.0007158823769760539),
    ] {
        let npv = mf
            .price_european_swaption(
                &swap_2y2y,
                ymd(2026, 6, 14),
                strike,
                0.0,
                DatedSwaptionSettlement::Physical,
                &market,
                &curve,
                &dc,
                64,
                7.0,
            )
            .unwrap();
        near(npv, cpp_npv, 2e-8);
    }

    // Bermudan 3-exercise coterminal swaption against C++ Gaussian1dSwaptionEngine(mf)
    let berm_swap = build_clean_swap(
        ymd(2025, 6, 14),
        ymd(2028, 6, 14),
        100.0,
        ibor.clone(),
        SwapType::Payer,
    );
    let rights: Vec<_> = expiries
        .iter()
        .map(|&d| HwExerciseRight {
            notice: d,
            effective: d,
        })
        .collect();
    let berm = DatedBermudanSwaption::new(berm_swap, rights, 0.0305, 1.0, 0.0).unwrap();
    let berm_npv = mf
        .price_bermudan_swaption(&berm, &market, &curve, &dc, 64, 7.0)
        .unwrap();
    near(berm_npv, 0.8666516950421924, 5e-5);

    // Secondary step-volatility calibration (`FixedFirstVolatility` default fix_mask = None)
    let swap_1y2y = build_clean_swap(
        ymd(2025, 6, 14),
        ymd(2027, 6, 14),
        1.0,
        ibor.clone(),
        SwapType::Payer,
    );
    let swap_2y1y = build_clean_swap(
        ymd(2026, 6, 14),
        ymd(2027, 6, 14),
        1.0,
        ibor.clone(),
        SwapType::Payer,
    );
    let cal_basket = vec![
        MfCalibrationInstrument::Swaption {
            swap: swap_1y2y,
            expiry: ymd(2025, 6, 14),
            strike: None,
            quote_model: OptionletModel::ShiftedLognormal { shift: 0.0 },
            volatility: 0.24,
        },
        MfCalibrationInstrument::Swaption {
            swap: swap_2y1y,
            expiry: ymd(2026, 6, 14),
            strike: None,
            quote_model: OptionletModel::ShiftedLognormal { shift: 0.0 },
            volatility: 0.24,
        },
    ];
    let cal_res = mf
        .calibrate_step_volatilities(
            &cal_basket,
            &market,
            &curve,
            &dc,
            &dc,
            None,
            64,
            7.0,
            200,
            1e-10,
        )
        .unwrap();
    near(cal_res.model.volatilities()[0], 0.010, 1e-15);
    near(cal_res.model.volatilities()[1], 0.01621299507428397, 2e-4);
    near(cal_res.model.volatilities()[2], 0.0216878910430642, 2e-4);
    assert!(cal_res.rmse < 1e-6, "rmse={}", cal_res.rmse);

    // SABR + Kahale smile pretreatment against C++ QuantLib 156c70ecb
    let settings_kahale = MfModelSettings::quantlib_default()
        .with_y_grid_points(16)
        .with_y_std_devs(7.0)
        .with_gauss_hermite_points(32);
    let sabr_slices: Vec<_> = expiries
        .iter()
        .copied()
        .zip(tenors.iter().copied())
        .map(|(e, ten)| {
            (
                e,
                ten,
                MfSmileSource::sabr_shifted_lognormal(0.045, 0.6, 0.35, -0.25, 0.0),
            )
        })
        .collect();
    let mf_sabr = DatedMarkovFunctional::from_swaption_smiles(
        &curve,
        dc.clone(),
        0.02,
        step_dates,
        vec![0.010, 0.010, 0.010],
        &sabr_slices,
        &swap_idx,
        settings_kahale,
    )
    .unwrap();
    for (strike, cpp_npv) in [
        (0.020, 0.01952768229080965),
        (0.030, 0.006115660114085865),
        (0.045, 0.0003641216700644851),
    ] {
        let npv = mf_sabr
            .price_european_swaption(
                &swap_2y2y,
                ymd(2026, 6, 14),
                strike,
                0.0,
                DatedSwaptionSettlement::Physical,
                &market,
                &curve,
                &dc,
                64,
                7.0,
            )
            .unwrap();
        near(npv, cpp_npv, 2e-5);
    }
}

#[test]
fn markov_functional_caplet_calibration_and_ad_sensitivities_match_oracle() {
    let ref_date = ymd(2024, 6, 14);
    let dc = DayCounter::Act365Fixed;
    let ibor = clean_ibor_6m();
    let cap_expiries = [
        ymd(2024, 12, 14),
        ymd(2025, 6, 14),
        ymd(2025, 12, 14),
        ymd(2026, 6, 14),
    ];
    let step_dates = vec![ymd(2024, 12, 14), ymd(2025, 6, 14)];
    let settings = MfModelSettings::default()
        .with_y_grid_points(16)
        .with_y_std_devs(7.0)
        .with_gauss_hermite_points(32)
        .with_smile_pretreatment(MfSmilePretreatment::None)
        .with_payoff_extrapolation(MfPayoffExtrapolation::Cubic);

    let eval_cap_flr = |r: Dual<2>, vol: Dual<2>| -> (Dual<2>, Dual<2>) {
        let curve = FlatForwardCurve::new(ref_date, r);
        let slices: Vec<_> = cap_expiries
            .iter()
            .map(|&e| (e, MfSmileSource::flat_black(vol)))
            .collect();
        let mf = DatedMarkovFunctional::from_caplet_smiles(
            &curve,
            dc.clone(),
            Dual::from_value(0.025),
            step_dates.clone(),
            vec![
                Dual::from_value(0.011),
                Dual::from_value(0.012),
                Dual::from_value(0.013),
            ],
            &slices,
            &ibor,
            settings.clone(),
        )
        .unwrap();
        let cal = Arc::new(BitsetCalendar::null_calendar());
        let sched =
            ScheduleBuilder::new(ymd(2024, 12, 14), ymd(2026, 12, 14), Period::Months(6), cal)
                .convention(BusinessDayConvention::Unadjusted)
                .termination_convention(BusinessDayConvention::Unadjusted)
                .rule(DateGenerationRule::Forward)
                .build();
        let make_cf = |strike: Dual<2>, is_cap: bool| {
            let coupons: Vec<_> = sched
                .dates()
                .windows(2)
                .map(|w| DatedCapFloorlet {
                    coupon: ql_instruments::IborCoupon::resolve(
                        ibor.clone(),
                        w[0],
                        w[1],
                        w[1],
                        DayCounter::Act365Fixed,
                        None,
                        Default::default(),
                    )
                    .unwrap(),
                    notional: 100.0,
                    gearing: Dual::from_value(1.0),
                    spread: Dual::from_value(0.0),
                    strikes: if is_cap {
                        DatedCapFloorStrike::Cap(strike)
                    } else {
                        DatedCapFloorStrike::Floor(strike)
                    },
                    timing: None,
                })
                .collect();
            DatedCapFloor::new(coupons).unwrap()
        };
        let fixings = IndexFixings::empty(&ibor);
        let market = IndexMarket {
            as_of: ref_date,
            history: &fixings,
            policy: FixingPolicy::default(),
            forward: &curve,
            curve_clock: &dc,
        };
        let dates = SwapValuationDates::at(ref_date);
        let eng = Gaussian1dCapFloorEngine::default();
        let cap_v = eng
            .price(
                &make_cf(Dual::from_value(0.032), true),
                &mf,
                &market,
                &curve,
                &dc,
                dates,
            )
            .unwrap()
            .npv;
        let flr_v = eng
            .price(
                &make_cf(Dual::from_value(0.028), false),
                &mf,
                &market,
                &curve,
                &dc,
                dates,
            )
            .unwrap()
            .npv;
        (cap_v, flr_v)
    };

    let (cap_ad, flr_ad) = eval_cap_flr(Dual::variable(0.03, 0), Dual::variable(0.22, 1));
    near(cap_ad.val, 0.4082155899060902, 2e-6);
    near(flr_ad.val, 0.3408197206839377, 2e-6);

    // Finite-difference check on curve zero-rate delta & smile Black-vol vega through full MF calibration!
    let eps = 1e-6;
    let (cap_rp, _) = eval_cap_flr(Dual::from_value(0.03 + eps), Dual::from_value(0.22));
    let (cap_rm, _) = eval_cap_flr(Dual::from_value(0.03 - eps), Dual::from_value(0.22));
    near(cap_ad.d[0], (cap_rp.val - cap_rm.val) / (2.0 * eps), 2e-4);

    let (cap_vp, _) = eval_cap_flr(Dual::from_value(0.03), Dual::from_value(0.22 + eps));
    let (cap_vm, _) = eval_cap_flr(Dual::from_value(0.03), Dual::from_value(0.22 - eps));
    near(cap_ad.d[1], (cap_vp.val - cap_vm.val) / (2.0 * eps), 2e-4);

    // ArenaTape rollback_on_err hygiene check
    let guard = TapeScope::guard();
    let r_tv = TapeScope::with_active(|t| t.input(0.03));
    let len_before = TapeScope::with_active(|t| t.len());
    let curve_tv = FlatForwardCurve::new(ref_date, r_tv);
    let err = DatedMarkovFunctional::from_caplet_smiles(
        &curve_tv,
        dc,
        ql_ad::TapeVar::from_f64(0.025),
        vec![ymd(2025, 6, 14)],
        vec![
            ql_ad::TapeVar::from_f64(-0.01),
            ql_ad::TapeVar::from_f64(0.01),
        ],
        &[(
            ymd(2025, 6, 14),
            MfSmileSource::flat_black(ql_ad::TapeVar::from_f64(0.20)),
        )],
        &ibor,
        settings,
    );
    assert!(matches!(err, Err(MarkovFunctionalError::InvalidParameters)));
    let len_after = TapeScope::with_active(|t| t.len());
    assert_eq!(len_after, len_before);
    let mut tape: ArenaTape = guard.stop().unwrap();
    tape.clear();
}

#[test]
fn markov_functional_kahale_ad_multicurve_caplet_validation_and_zcb_parity() {
    use ql_ad::Dual2;
    use ql_curves::YieldTermStructure;

    let ref_date = ymd(2024, 6, 14);
    let dc = DayCounter::Act365Fixed;
    let ibor = clean_ibor_6m();
    let swap_idx = clean_swap_index_1y(ibor.clone());
    let expiries = [ymd(2025, 6, 14), ymd(2026, 6, 14)];
    let tenors = [Period::Years(2), Period::Years(1)];
    let step_dates = vec![ymd(2025, 6, 14)];
    let swap_1y2y = build_clean_swap(
        ymd(2025, 6, 14),
        ymd(2027, 6, 14),
        100.0,
        ibor.clone(),
        SwapType::Payer,
    );

    // 1. Default Kahale (`interpolate_interior = false, exponential_extrapolation = true`) AND
    // interpolated Black-wing Kahale (`interpolate_interior = true, exponential_extrapolation = false`)
    // preserve exact AD sensitivities wrt curve rate & SABR parameters (`Dual`, `Dual2`, `ArenaTape`).
    for (mode_idx, kahale_mode) in [
        MfSmilePretreatment::default(),
        MfSmilePretreatment::Kahale {
            interpolate_interior: false,
            exponential_extrapolation: false,
            delete_arbitrage_points: false,
            moneyness_checkpoints: Vec::new(),
        },
        MfSmilePretreatment::Kahale {
            interpolate_interior: true,
            exponential_extrapolation: true,
            delete_arbitrage_points: false,
            moneyness_checkpoints: vec![0.3, 0.6, 0.8, 1.0, 1.2, 1.5, 2.0],
        },
    ]
    .into_iter()
    .enumerate()
    {
        let settings_k = MfModelSettings::default()
            .with_y_grid_points(12)
            .with_y_std_devs(6.0)
            .with_gauss_hermite_points(24)
            .with_market_rate_accuracy(1e-12)
            .with_smile_pretreatment(kahale_mode.clone());

        let eval_swpn = |r: Dual<3>, alpha: Dual<3>, nu: Dual<3>| {
            let curve = FlatForwardCurve::new(ref_date, r);
            let slices: Vec<_> = expiries
                .iter()
                .copied()
                .zip(tenors.iter().copied())
                .map(|(e, t)| {
                    (
                        e,
                        t,
                        MfSmileSource::sabr_shifted_lognormal(
                            alpha,
                            0.6,
                            nu,
                            Dual::from_value(-0.2),
                            0.01,
                        ),
                    )
                })
                .collect();
            let mf = DatedMarkovFunctional::from_swaption_smiles(
                &curve,
                dc.clone(),
                Dual::from_value(0.02),
                step_dates.clone(),
                vec![Dual::from_value(0.010), Dual::from_value(0.011)],
                &slices,
                &swap_idx,
                settings_k.clone(),
            )
            .unwrap();
            let fix = IndexFixings::empty(&ibor);
            let mkt = IndexMarket {
                as_of: ref_date,
                history: &fix,
                policy: FixingPolicy::default(),
                forward: &curve,
                curve_clock: &dc,
            };
            mf.price_european_swaption(
                &swap_1y2y,
                ymd(2025, 6, 14),
                Dual::from_value(0.035),
                Dual::from_value(0.0),
                DatedSwaptionSettlement::Physical,
                &mkt,
                &curve,
                &dc,
                32,
                6.0,
            )
            .unwrap()
        };

        let ad = eval_swpn(
            Dual::variable(0.03, 0),
            Dual::variable(0.065, 1),
            Dual::variable(0.25, 2),
        );
        assert!(
            ad.d[0].abs() > 0.1 && ad.d[1].abs() > 0.1 && ad.d[2].abs() > 1e-3,
            "unexpected zero Kahale AD sensitivity: {ad:?}"
        );
        let eps = 1e-6;
        let rp = eval_swpn(
            Dual::from_value(0.03 + eps),
            Dual::from_value(0.065),
            Dual::from_value(0.25),
        )
        .val;
        let rm = eval_swpn(
            Dual::from_value(0.03 - eps),
            Dual::from_value(0.065),
            Dual::from_value(0.25),
        )
        .val;
        let ap = eval_swpn(
            Dual::from_value(0.03),
            Dual::from_value(0.065 + eps),
            Dual::from_value(0.25),
        )
        .val;
        let am = eval_swpn(
            Dual::from_value(0.03),
            Dual::from_value(0.065 - eps),
            Dual::from_value(0.25),
        )
        .val;
        let np = eval_swpn(
            Dual::from_value(0.03),
            Dual::from_value(0.065),
            Dual::from_value(0.25 + eps),
        )
        .val;
        let nm = eval_swpn(
            Dual::from_value(0.03),
            Dual::from_value(0.065),
            Dual::from_value(0.25 - eps),
        )
        .val;
        let fd0 = (rp - rm) / (2.0 * eps);
        let fd1 = (ap - am) / (2.0 * eps);
        let fd2 = (np - nm) / (2.0 * eps);
        assert!(
            (ad.d[0] - fd0).abs() <= 2e-2
                && (ad.d[1] - fd1).abs() <= 2e-2
                && (ad.d[2] - fd2).abs() <= 2e-2,
            "mode={mode_idx} ad={ad:?} fd=({fd0}, {fd1}, {fd2})"
        );
    }

    // Dual2 Hessian & ArenaTape adjoints under default Kahale + `lo_bound = lower_rate_bound - shift` sensitivity
    let settings_def = MfModelSettings::default()
        .with_y_grid_points(10)
        .with_y_std_devs(7.0)
        .with_gauss_hermite_points(20)
        .with_market_rate_accuracy(1e-12);
    let eval_d2 = |r: Dual2<2>, shift: Dual2<2>| {
        let curve = FlatForwardCurve::new(ref_date, r);
        let mf = DatedMarkovFunctional::from_caplet_smiles(
            &curve,
            dc.clone(),
            Dual2::from_value(0.02),
            vec![],
            vec![Dual2::from_value(0.012)],
            &[(
                ymd(2025, 6, 14),
                MfSmileSource::flat_shifted_black(Dual2::from_value(0.65), shift),
            )],
            &ibor,
            settings_def.clone(),
        )
        .unwrap();
        let fix = IndexFixings::empty(&ibor);
        let mkt = IndexMarket {
            as_of: ref_date,
            history: &fix,
            policy: FixingPolicy::default(),
            forward: &curve,
            curve_clock: &dc,
        };
        mf.price_caplet(
            ymd(2025, 6, 14),
            &ibor,
            Dual2::from_value(0.03),
            true,
            &mkt,
            &curve,
            &dc,
            32,
            6.5,
        )
        .unwrap()
    };
    let jet = eval_d2(Dual2::variable(0.03, 0), Dual2::variable(0.02, 1));
    let h = 1e-5;
    let sp = eval_d2(Dual2::variable(0.03, 0), Dual2::from_value(0.02 + h));
    let sm = eval_d2(Dual2::variable(0.03, 0), Dual2::from_value(0.02 - h));
    assert!(jet.d1[1].abs() > 1e-3);
    near(jet.d1[1], (sp.val - sm.val) / (2.0 * h), 2e-4);
    near(jet.d2[0][1], (sp.d1[0] - sm.d1[0]) / (2.0 * h), 5e-3);

    let guard = TapeScope::guard();
    let r_tv = TapeScope::with_active(|t| t.input(0.03));
    let sh_tv = TapeScope::with_active(|t| t.input(0.02));
    let c_tv = FlatForwardCurve::new(ref_date, r_tv);
    let mf_tv = DatedMarkovFunctional::from_caplet_smiles(
        &c_tv,
        dc.clone(),
        ql_ad::TapeVar::from_f64(0.02),
        vec![],
        vec![ql_ad::TapeVar::from_f64(0.012)],
        &[(
            ymd(2025, 6, 14),
            MfSmileSource::flat_shifted_black(ql_ad::TapeVar::from_f64(0.65), sh_tv),
        )],
        &ibor,
        settings_def.clone(),
    )
    .unwrap();
    let fix = IndexFixings::empty(&ibor);
    let mkt_tv = IndexMarket {
        as_of: ref_date,
        history: &fix,
        policy: FixingPolicy::default(),
        forward: &c_tv,
        curve_clock: &dc,
    };
    let pv_tv = mf_tv
        .price_caplet(
            ymd(2025, 6, 14),
            &ibor,
            ql_ad::TapeVar::from_f64(0.03),
            true,
            &mkt_tv,
            &c_tv,
            &dc,
            32,
            6.5,
        )
        .unwrap();
    let mut tape: ArenaTape = guard.stop().unwrap();
    let adjoints = tape.gradient_from(pv_tv);
    near(adjoints.gradient(r_tv), jet.d1[0], 2e-7);
    near(adjoints.gradient(sh_tv), jet.d1[1], 2e-7);
    tape.clear();

    // 2. Multi-curve `price_caplet` parity, `Gaussian1dCapFloorEngine` match, & secondary caplet calibration
    let fwd_curve = FlatForwardCurve::new(ref_date, 0.042_f64);
    let disc_curve = FlatForwardCurve::new(ref_date, 0.015_f64);
    let cap_exps = [ymd(2025, 6, 14), ymd(2025, 12, 14)];
    let mf_mc = DatedMarkovFunctional::from_caplet_smiles(
        &fwd_curve,
        dc.clone(),
        0.02,
        vec![ymd(2025, 6, 14)],
        vec![0.010, 0.012],
        &cap_exps
            .iter()
            .map(|&d| (d, MfSmileSource::flat_black(0.22)))
            .collect::<Vec<_>>(),
        &ibor,
        MfModelSettings::default()
            .with_y_grid_points(32)
            .with_y_std_devs(7.0),
    )
    .unwrap();
    let mkt_mc = IndexMarket {
        as_of: ref_date,
        history: &fix,
        policy: FixingPolicy::default(),
        forward: &fwd_curve,
        curve_clock: &dc,
    };
    let cap_pv = mf_mc
        .price_caplet(
            ymd(2025, 6, 14),
            &ibor,
            0.038,
            true,
            &mkt_mc,
            &disc_curve,
            &dc,
            64,
            7.0,
        )
        .unwrap();
    let flr_pv = mf_mc
        .price_caplet(
            ymd(2025, 6, 14),
            &ibor,
            0.038,
            false,
            &mkt_mc,
            &disc_curve,
            &dc,
            64,
            7.0,
        )
        .unwrap();
    let cf_one = DatedCapFloor::new(vec![DatedCapFloorlet {
        coupon: ql_instruments::IborCoupon::resolve(
            ibor.clone(),
            ymd(2025, 6, 14),
            ymd(2025, 12, 14),
            ymd(2025, 12, 14),
            dc.clone(),
            None,
            Default::default(),
        )
        .unwrap(),
        notional: 1.0,
        gearing: 1.0,
        spread: 0.0,
        strikes: DatedCapFloorStrike::Cap(0.038),
        timing: None,
    }])
    .unwrap();
    let eng_pv = Gaussian1dCapFloorEngine::default()
        .price(
            &cf_one,
            &mf_mc,
            &mkt_mc,
            &disc_curve,
            &dc,
            SwapValuationDates::at(ref_date),
        )
        .unwrap()
        .npv;
    near(cap_pv, eng_pv, 1e-12);
    let fwd0 = mf_mc
        .ibor_forward_rate(&ibor, &mkt_mc, ymd(2025, 6, 14), ref_date, 0.0)
        .unwrap();
    let dcf = dc.year_fraction(ymd(2025, 6, 14), ymd(2025, 12, 14), None, None);
    let df_pay =
        disc_curve.discount_factor(dc.year_fraction(ref_date, ymd(2025, 12, 14), None, None));
    near(cap_pv - flr_pv, (fwd0 - 0.038) * dcf * df_pay, 5e-7);

    let cap_cal = mf_mc
        .calibrate_step_volatilities(
            &[MfCalibrationInstrument::Caplet {
                fixing_date: ymd(2025, 12, 14),
                index: (*ibor).clone(),
                strike: Some(0.040),
                quote_model: OptionletModel::ShiftedLognormal { shift: 0.0 },
                volatility: 0.22,
            }],
            &mkt_mc,
            &disc_curve,
            &dc,
            &dc,
            None,
            64,
            7.0,
            100,
            1e-9,
        )
        .unwrap();
    assert!(cap_cal.rmse < 1e-6, "caplet cal rmse={}", cap_cal.rmse);

    // 3. `zerobond_option` wing orientation (`Some(!is_call)`) put-call parity under Cubic extrapolation
    for k_zcb in [0.94, 0.985, 0.995] {
        let zc = mf_mc
            .zerobond_option(
                ymd(2025, 6, 14),
                ymd(2025, 6, 14),
                ymd(2025, 12, 14),
                k_zcb,
                true,
                Some((&disc_curve, &dc)),
            )
            .unwrap();
        let zp = mf_mc
            .zerobond_option(
                ymd(2025, 6, 14),
                ymd(2025, 6, 14),
                ymd(2025, 12, 14),
                k_zcb,
                false,
                Some((&disc_curve, &dc)),
            )
            .unwrap();
        let p_val =
            disc_curve.discount_factor(dc.year_fraction(ref_date, ymd(2025, 6, 14), None, None));
        near(zc - zp, df_pay - k_zcb * p_val, 2e-6);
    }

    // 4. `MfSmileSource` domain validation
    let bad_sources = [
        MfSmileSource::InterpolatedBlack {
            strikes: vec![],
            black_vols: vec![],
            shift: 0.0,
        },
        MfSmileSource::InterpolatedBlack {
            strikes: vec![0.02, 0.04],
            black_vols: vec![0.20],
            shift: 0.0,
        },
        MfSmileSource::InterpolatedBlack {
            strikes: vec![0.04, 0.02],
            black_vols: vec![0.20, 0.20],
            shift: 0.0,
        },
        MfSmileSource::InterpolatedBlack {
            strikes: vec![0.02, 0.04],
            black_vols: vec![0.0, 0.20],
            shift: 0.0,
        },
        MfSmileSource::flat_black(0.0),
        MfSmileSource::sabr_shifted_lognormal(0.0, 0.5, 0.2, 0.0, 0.0),
        MfSmileSource::sabr_shifted_lognormal(0.03, 1.5, 0.2, 0.0, 0.0),
        MfSmileSource::sabr_shifted_lognormal(0.03, 0.5, -0.1, 0.0, 0.0),
        MfSmileSource::sabr_shifted_lognormal(0.03, 0.5, 0.2, 1.0, 0.0),
    ];
    for bad in bad_sources {
        let res = DatedMarkovFunctional::from_caplet_smiles(
            &fwd_curve,
            dc.clone(),
            0.02,
            vec![],
            vec![0.01],
            &[(ymd(2025, 6, 14), bad)],
            &ibor,
            MfModelSettings::default(),
        );
        assert!(matches!(res, Err(MarkovFunctionalError::InvalidSmile)));
    }
}

fn build_clean_swap_with_fixed_tenor(
    start: Date,
    end: Date,
    fixed_tenor: Period,
    notional: f64,
    ibor: Arc<RateIndex>,
    side: SwapType,
) -> DatedIborSwap {
    let cal = Arc::new(BitsetCalendar::null_calendar());
    let fixed_sched = ScheduleBuilder::new(start, end, fixed_tenor, cal.clone())
        .convention(BusinessDayConvention::Unadjusted)
        .termination_convention(BusinessDayConvention::Unadjusted)
        .rule(DateGenerationRule::Forward)
        .build();
    let float_sched = ScheduleBuilder::new(start, end, Period::Months(6), cal.clone())
        .convention(BusinessDayConvention::Unadjusted)
        .termination_convention(BusinessDayConvention::Unadjusted)
        .rule(DateGenerationRule::Forward)
        .build();
    let pay = SwapPayment {
        calendar: &cal,
        convention: BusinessDayConvention::Unadjusted,
        lag_business_days: 0,
    };
    DatedIborSwap::from_schedules(
        &fixed_sched,
        &float_sched,
        DatedIborSwapTerms {
            side,
            notional,
            index: ibor,
            fixed_tenor,
            float_tenor: Period::Months(6),
            fixed_clock: DayCounter::Act365Fixed,
            float_clock: DayCounter::Act365Fixed,
            fixed_payment: pay,
            float_payment: pay,
            coupon_convention: IborCouponConvention::default(),
        },
    )
    .unwrap()
}

fn irr_annuity_scalar(swap: &DatedIborSwap, exercise: Date, s: f64, nu: f64) -> f64 {
    let active: Vec<_> = swap
        .fixed_leg()
        .iter()
        .filter(|f| f.accrual_start >= exercise && f.payment_date > exercise)
        .collect();
    let mut last = active[0].accrual_start;
    let mut cum_t = 0.0;
    let ln_base = (s / nu).ln_1p();
    let mut ann = 0.0;
    for f in active {
        let step = swap.fixed_clock().year_fraction(
            last,
            f.payment_date,
            Some(f.reference_start),
            Some(f.reference_end),
        );
        cum_t += step;
        last = f.payment_date;
        ann += swap.notional() * f.fraction * (-nu * cum_t * ln_base).exp();
    }
    ann
}

#[test]
fn markov_functional_par_yield_matches_fd_hull_white_and_zero_vol_limit() {
    let ref_date = ymd(2024, 6, 14);
    let dc = DayCounter::Act365Fixed;
    let ibor = clean_ibor_6m();
    let swap_idx = clean_swap_index_1y(ibor.clone());
    let fix = IndexFixings::empty(&ibor);

    // 1. Agreement with independent FdHullWhiteSwaptionEngine (and Bachelier par-yield sanity)
    // on a flat curve with HW 1F matched at the calibration expiry.
    let curve = FlatForwardCurve::new(ref_date, 0.035_f64);
    let mkt = IndexMarket {
        as_of: ref_date,
        history: &fix,
        policy: FixingPolicy::default(),
        forward: &curve,
        curve_clock: &dc,
    };
    let hw = HullWhite1F {
        a: 0.03_f64,
        sigma: 0.010,
    };
    let fd_hw = FdHullWhiteSwaptionEngine::new(140, 141, 4, 1e-5, FdSwaptionScheme::CrankNicolson);

    let ex = ymd(2025, 6, 14);
    let swap_imm_payer =
        build_clean_swap(ex, ymd(2028, 6, 14), 100.0, ibor.clone(), SwapType::Payer);
    let s0_imm = swap_imm_payer
        .price(
            &mkt,
            &curve,
            &dc,
            SwapValuationDates::at(ref_date),
            0.0,
            1.0,
            0.0,
        )
        .unwrap();
    let fwd_imm = s0_imm.fair_fixed_rate.unwrap();

    let invert_hw_normal_vol = |c_swap: &DatedIborSwap, c_ex: Date| -> f64 {
        let c_s0 = c_swap
            .price(
                &mkt,
                &curve,
                &dc,
                SwapValuationDates::at(ref_date),
                0.0,
                1.0,
                0.0,
            )
            .unwrap();
        let c_fwd = c_s0.fair_fixed_rate.unwrap();
        let c_t = dc.year_fraction(ref_date, c_ex, None, None);
        let hw_phys = fd_hw
            .price_european(
                &DatedEuropeanSwaption::new(
                    c_swap.clone(),
                    c_ex,
                    c_fwd,
                    0.0,
                    DatedSwaptionSettlement::Physical,
                )
                .unwrap(),
                &hw,
                &mkt,
                &curve,
                &dc,
                &dc,
            )
            .unwrap();
        brent_solve(
            |v| {
                OptionletModel::Normal
                    .unit_price(c_fwd, c_fwd, c_t, v, true)
                    .unwrap()
                    * c_s0.fixed_annuity
                    - hw_phys
            },
            1e-5,
            0.10,
            1e-12,
            100,
        )
        .unwrap()
    };

    // Calibrate full coterminal basket out to T* = 2029-06-14 (1Yx4Y, 2Yx3Y, 3Yx2Y, 4Yx1Y)
    // to HW 1F ATM normal vols so every coupon date of both immediate and deferred swaps lies <= T*.
    let coterminal = [
        (ymd(2025, 6, 14), Period::Years(4)),
        (ymd(2026, 6, 14), Period::Years(3)),
        (ymd(2027, 6, 14), Period::Years(2)),
        (ymd(2028, 6, 14), Period::Years(1)),
    ];
    let slices: Vec<_> = coterminal
        .iter()
        .map(|&(c_ex, c_ten)| {
            let c_swap =
                build_clean_swap(c_ex, ymd(2029, 6, 14), 100.0, ibor.clone(), SwapType::Payer);
            (
                c_ex,
                c_ten,
                MfSmileSource::flat_normal(invert_hw_normal_vol(&c_swap, c_ex)),
            )
        })
        .collect();
    let sigma_n = invert_hw_normal_vol(&swap_imm_payer, ex);

    let mf = DatedMarkovFunctional::from_swaption_smiles(
        &curve,
        dc.clone(),
        hw.a,
        vec![],
        vec![hw.sigma],
        &slices,
        &swap_idx,
        MfModelSettings::default()
            .with_y_grid_points(32)
            .with_y_std_devs(7.0)
            .with_gauss_hermite_points(32)
            .with_rate_bounds(-0.20, 2.0)
            .with_smile_pretreatment(MfSmilePretreatment::None),
    )
    .unwrap();

    // Immediate settlement (start == ex): DiscountCurve == SwapRate, agrees with FD Hull-White
    // across Payer/Receiver and ITM/ATM/OTM strikes, and ATM cash vs physical is close yet distinct.
    for side in [SwapType::Payer, SwapType::Receiver] {
        let swap = build_clean_swap(ex, ymd(2028, 6, 14), 100.0, ibor.clone(), side);
        for &strike in &[0.025, fwd_imm, 0.045] {
            let mf_dc = mf
                .price_european_swaption(
                    &swap,
                    ex,
                    strike,
                    0.0,
                    DatedSwaptionSettlement::ParYield(CashAnnuityModel::DiscountCurve),
                    &mkt,
                    &curve,
                    &dc,
                    64,
                    7.0,
                )
                .unwrap();
            let mf_sr = mf
                .price_european_swaption(
                    &swap,
                    ex,
                    strike,
                    0.0,
                    DatedSwaptionSettlement::ParYield(CashAnnuityModel::SwapRate),
                    &mkt,
                    &curve,
                    &dc,
                    64,
                    7.0,
                )
                .unwrap();
            near(mf_dc, mf_sr, 1e-12);

            let eu_py = DatedEuropeanSwaption::new(
                swap.clone(),
                ex,
                strike,
                0.0,
                DatedSwaptionSettlement::ParYield(CashAnnuityModel::DiscountCurve),
            )
            .unwrap();
            let hw_dc = fd_hw
                .price_european(&eu_py, &hw, &mkt, &curve, &dc, &dc)
                .unwrap();
            let tol = if (strike - fwd_imm).abs() < 1e-12 {
                1e-3
            } else {
                5e-3
            };
            assert!(
                (mf_dc - hw_dc).abs() < tol,
                "immediate {side:?} K={strike}: mf={mf_dc}, hw={hw_dc}, diff={}",
                (mf_dc - hw_dc).abs()
            );

            // Check against Bachelier par-yield market price (same order, small IRR convexity gap).
            let bach_dc = eu_py
                .price(&mkt, &curve, &dc, ref_date, &dc, false, |_| {
                    Ok(SwaptionVolQuote {
                        model: OptionletModel::Normal,
                        volatility: sigma_n,
                    })
                })
                .unwrap()
                .npv;
            assert!(
                (mf_dc - bach_dc).abs() < 5e-2,
                "immediate {side:?} K={strike}: mf={mf_dc}, bachelier={bach_dc}"
            );
        }

        // ATM cash vs physical relationship: close but strictly not equal due to annuity convexity.
        let atm_cash = mf
            .price_european_swaption(
                &swap,
                ex,
                fwd_imm,
                0.0,
                DatedSwaptionSettlement::ParYield(CashAnnuityModel::DiscountCurve),
                &mkt,
                &curve,
                &dc,
                64,
                7.0,
            )
            .unwrap();
        let atm_phys = mf
            .price_european_swaption(
                &swap,
                ex,
                fwd_imm,
                0.0,
                DatedSwaptionSettlement::Physical,
                &mkt,
                &curve,
                &dc,
                64,
                7.0,
            )
            .unwrap();
        assert!(atm_cash > 0.0 && atm_phys > 0.0);
        assert!(
            (atm_cash - atm_phys).abs() > 1e-4,
            "ATM {side:?}: cash={atm_cash} and phys={atm_phys} should differ"
        );
        assert!(
            (atm_cash - atm_phys).abs() / atm_phys < 0.05,
            "ATM {side:?}: cash={atm_cash} and phys={atm_phys} should be close"
        );
    }

    // Deferred settlement (start > ex) with all dates on calibrated slices (ex=1Y, start=2Y, end=5Y):
    // both DiscountCurve and SwapRate match FD Hull-White tightly, including their gap-discounting differential.
    let disc_mc = FlatForwardCurve::new(ref_date, 0.025_f64);
    let fwd_mc = FlatForwardCurve::new(ref_date, 0.042_f64);
    let mkt_mc = IndexMarket {
        as_of: ref_date,
        history: &fix,
        policy: FixingPolicy::default(),
        forward: &fwd_mc,
        curve_clock: &dc,
    };
    let start_grid_def = ymd(2026, 6, 14);
    let end_grid_def = ymd(2029, 6, 14);
    for (side, strike) in [(SwapType::Payer, 0.038), (SwapType::Receiver, 0.046)] {
        let swap_def = build_clean_swap(start_grid_def, end_grid_def, 100.0, ibor.clone(), side);
        let mut mf_vals = [0.0; 2];
        let mut hw_vals = [0.0; 2];
        for (i, cm) in [CashAnnuityModel::DiscountCurve, CashAnnuityModel::SwapRate]
            .into_iter()
            .enumerate()
        {
            let mf_pv = mf
                .price_european_swaption(
                    &swap_def,
                    ex,
                    strike,
                    0.0,
                    DatedSwaptionSettlement::ParYield(cm),
                    &mkt_mc,
                    &disc_mc,
                    &dc,
                    64,
                    7.0,
                )
                .unwrap();
            let eu_def = DatedEuropeanSwaption::new(
                swap_def.clone(),
                ex,
                strike,
                0.0,
                DatedSwaptionSettlement::ParYield(cm),
            )
            .unwrap();
            let hw_pv = fd_hw
                .price_european(&eu_def, &hw, &mkt_mc, &disc_mc, &dc, &dc)
                .unwrap();
            assert!(
                (mf_pv - hw_pv).abs() < 2e-2,
                "deferred multi-curve {side:?} {cm:?}: mf={mf_pv}, hw={hw_pv}, diff={}",
                (mf_pv - hw_pv).abs()
            );
            mf_vals[i] = mf_pv;
            hw_vals[i] = hw_pv;
        }
        // DiscountCurve discounts the 1Y settlement gap on the 2.5% OIS curve vs SwapRate at the ~4.3% swap rate.
        let mf_gap_diff = mf_vals[0] - mf_vals[1];
        let hw_gap_diff = hw_vals[0] - hw_vals[1];
        assert!(
            mf_gap_diff.abs() > 1e-2,
            "deferred {side:?}: DiscountCurve ({}) and SwapRate ({}) must differ",
            mf_vals[0],
            mf_vals[1]
        );
        assert!(
            (mf_gap_diff - hw_gap_diff).abs() < 1e-3,
            "deferred multi-curve {side:?} DiscountCurve-SwapRate diff: mf={mf_gap_diff}, hw={hw_gap_diff}"
        );
    }

    let start_def = ymd(2025, 7, 14);
    let end_def = ymd(2028, 7, 14);

    // 2. Zero-vol limit equals exact discounted intrinsic * A_IRR(S_0) for both DiscountCurve and SwapRate,
    // including zero state-process volatility (`vols = [0.0]`) and tiny smile volatility.
    let zero_slices: Vec<_> = coterminal
        .iter()
        .map(|&(c_ex, c_ten)| (c_ex, c_ten, MfSmileSource::flat_normal(1e-6)))
        .collect();
    for state_vol in [0.01_f64, 0.0_f64] {
        let mf_zero = DatedMarkovFunctional::from_swaption_smiles(
            &curve,
            dc.clone(),
            0.03,
            vec![],
            vec![state_vol],
            &zero_slices,
            &swap_idx,
            MfModelSettings::default()
                .with_y_grid_points(24)
                .with_y_std_devs(7.0)
                .with_gauss_hermite_points(32)
                .with_market_rate_accuracy(1e-12)
                .with_rate_bounds(-0.10, 2.0)
                .with_smile_pretreatment(MfSmilePretreatment::None),
        )
        .unwrap();

        let cases = [
            (
                ex,
                ymd(2028, 6, 14),
                Period::Years(1),
                1.0,
                SwapType::Payer,
                0.025,
                CashAnnuityModel::DiscountCurve,
            ),
            (
                start_def,
                end_def,
                Period::Months(6),
                2.0,
                SwapType::Payer,
                0.025,
                CashAnnuityModel::DiscountCurve,
            ),
            (
                start_def,
                end_def,
                Period::Months(6),
                2.0,
                SwapType::Receiver,
                0.055,
                CashAnnuityModel::SwapRate,
            ),
            (
                ex,
                ymd(2028, 6, 14),
                Period::Years(1),
                1.0,
                SwapType::Payer,
                0.065,
                CashAnnuityModel::DiscountCurve,
            ),
        ];
        for (start, end, fixed_tenor, nu, side, strike, cm) in cases {
            let swap = build_clean_swap_with_fixed_tenor(
                start,
                end,
                fixed_tenor,
                100.0,
                ibor.clone(),
                side,
            );
            let pv = mf_zero
                .price_european_swaption(
                    &swap,
                    ex,
                    strike,
                    0.0,
                    DatedSwaptionSettlement::ParYield(cm),
                    &mkt_mc,
                    &disc_mc,
                    &dc,
                    48,
                    7.0,
                )
                .unwrap();
            let s0 = swap
                .price(
                    &mkt_mc,
                    &disc_mc,
                    &dc,
                    SwapValuationDates::at(ref_date),
                    0.0,
                    1.0,
                    0.0,
                )
                .unwrap()
                .fair_fixed_rate
                .unwrap();
            let a_irr = irr_annuity_scalar(&swap, ex, s0, nu);
            let df_settle0 = match cm {
                CashAnnuityModel::DiscountCurve => {
                    disc_mc.discount_factor(dc.year_fraction(ref_date, start, None, None))
                }
                CashAnnuityModel::SwapRate => {
                    let df_ex = disc_mc.discount_factor(dc.year_fraction(ref_date, ex, None, None));
                    let gap = dc.year_fraction(ex, start, None, None);
                    df_ex * (-nu * gap * (s0 / nu).ln_1p()).exp()
                }
            };
            let omega = if side == SwapType::Payer { 1.0 } else { -1.0 };
            let expected = df_settle0 * a_irr * (omega * (s0 - strike)).max(0.0);
            near(pv, expected, 1e-4);
        }

        // Expired ParYield swaption returns 0.0 (consistent with physical path).
        let expired = mf_zero
            .price_european_swaption(
                &swap_imm_payer,
                ref_date,
                0.025,
                0.0,
                DatedSwaptionSettlement::ParYield(CashAnnuityModel::DiscountCurve),
                &mkt,
                &curve,
                &dc,
                32,
                7.0,
            )
            .unwrap();
        assert_eq!(expired, 0.0);
    }
}

#[test]
fn markov_functional_par_yield_payer_receiver_parity() {
    let ref_date = ymd(2024, 6, 14);
    let dc = DayCounter::Act365Fixed;
    let ibor = clean_ibor_6m();
    let swap_idx = clean_swap_index_1y(ibor.clone());
    let fix = IndexFixings::empty(&ibor);

    let disc = FlatForwardCurve::new(ref_date, 0.025_f64);
    let fwd = FlatForwardCurve::new(ref_date, 0.041_f64);
    let mkt = IndexMarket {
        as_of: ref_date,
        history: &fix,
        policy: FixingPolicy::default(),
        forward: &fwd,
        curve_clock: &dc,
    };

    let expiries = [ymd(2025, 6, 14), ymd(2026, 6, 14)];
    let tenors = [Period::Years(3), Period::Years(2)];
    let slices: Vec<_> = expiries
        .iter()
        .copied()
        .zip(tenors.iter().copied())
        .map(|(e, t)| {
            (
                e,
                t,
                MfSmileSource::sabr_shifted_lognormal(0.06, 0.5, 0.30, -0.25, 0.01),
            )
        })
        .collect();
    let mf = DatedMarkovFunctional::from_swaption_smiles(
        &fwd,
        dc.clone(),
        0.02,
        vec![ymd(2025, 6, 14)],
        vec![0.010, 0.012],
        &slices,
        &swap_idx,
        MfModelSettings::default()
            .with_y_grid_points(32)
            .with_y_std_devs(7.0)
            .with_gauss_hermite_points(32),
    )
    .unwrap();

    let gh = probabilist_gauss_hermite(64).unwrap();
    let num0 = mf.numeraire_at_date(&disc, &dc, ref_date, 0.0).unwrap();

    let configs = [
        (
            ymd(2025, 6, 14),
            ymd(2025, 6, 14),
            ymd(2028, 6, 14),
            Period::Years(1),
            1.0,
            0.0,
            CashAnnuityModel::DiscountCurve,
        ),
        (
            ymd(2026, 6, 14),
            ymd(2026, 7, 14),
            ymd(2028, 7, 14),
            Period::Months(6),
            2.0,
            0.0025,
            CashAnnuityModel::DiscountCurve,
        ),
        (
            ymd(2026, 6, 14),
            ymd(2026, 7, 14),
            ymd(2028, 7, 14),
            Period::Months(6),
            2.0,
            0.0025,
            CashAnnuityModel::SwapRate,
        ),
    ];

    for (ex, start, end, fixed_tenor, nu, spread, cm) in configs {
        let payer_swap = build_clean_swap_with_fixed_tenor(
            start,
            end,
            fixed_tenor,
            100.0,
            ibor.clone(),
            SwapType::Payer,
        );
        let recv_swap = build_clean_swap_with_fixed_tenor(
            start,
            end,
            fixed_tenor,
            100.0,
            ibor.clone(),
            SwapType::Receiver,
        );
        let gap = dc.year_fraction(ex, start, None, None);

        for &strike in &[0.030, 0.043, 0.056] {
            let pv_payer = mf
                .price_european_swaption(
                    &payer_swap,
                    ex,
                    strike,
                    spread,
                    DatedSwaptionSettlement::ParYield(cm),
                    &mkt,
                    &disc,
                    &dc,
                    128,
                    7.0,
                )
                .unwrap();
            let pv_recv = mf
                .price_european_swaption(
                    &recv_swap,
                    ex,
                    strike,
                    spread,
                    DatedSwaptionSettlement::ParYield(cm),
                    &mkt,
                    &disc,
                    &dc,
                    128,
                    7.0,
                )
                .unwrap();

            // Independent Gauss-Hermite expectation of N(0,0) * E^{T*}[DF_settle * (S - K) * A_IRR(S) / N(T, Z)].
            let mut expected = 0.0;
            for (&z, &w) in gh.nodes().iter().zip(gh.weights()) {
                let mut fixed_ann = 0.0;
                for f in payer_swap.fixed_leg() {
                    fixed_ann += payer_swap.notional()
                        * f.fraction
                        * mf.zerobond_at_dates(&disc, &dc, ex, f.payment_date, z)
                            .unwrap();
                }
                let mut float_leg = 0.0;
                for c in payer_swap.floating_leg() {
                    let fwd_r = mf
                        .ibor_forward_rate(c.index(), &mkt, c.fixing_date(), ex, z)
                        .unwrap();
                    let zb = mf
                        .zerobond_at_dates(&disc, &dc, ex, c.payment_date(), z)
                        .unwrap();
                    float_leg +=
                        (fwd_r + spread) * (payer_swap.notional() * c.accrual_fraction()) * zb;
                }
                let s = float_leg / fixed_ann;
                let a_irr = irr_annuity_scalar(&payer_swap, ex, s, nu);
                let df_settle = match cm {
                    CashAnnuityModel::DiscountCurve => {
                        mf.zerobond_at_dates(&disc, &dc, ex, start, z).unwrap()
                    }
                    CashAnnuityModel::SwapRate => (-nu * gap * (s / nu).ln_1p()).exp(),
                };
                let num = mf.numeraire_at_date(&disc, &dc, ex, z).unwrap();
                expected += w * df_settle * (s - strike) * a_irr / num;
            }
            expected *= num0;
            near(pv_payer - pv_recv, expected, 2e-5);
        }
    }
}

#[test]
fn markov_functional_par_yield_ad_sensitivities_and_error_rollback() {
    let ref_date = ymd(2024, 6, 14);
    let dc = DayCounter::Act365Fixed;
    let ibor = clean_ibor_6m();
    let swap_idx = clean_swap_index_1y(ibor.clone());
    let fix = IndexFixings::empty(&ibor);

    let ex = ymd(2025, 6, 14);
    let start = ymd(2025, 7, 14);
    let end = ymd(2028, 7, 14);
    let swap = build_clean_swap_with_fixed_tenor(
        start,
        end,
        Period::Months(6),
        100.0,
        ibor.clone(),
        SwapType::Payer,
    );

    let settings = MfModelSettings::default()
        .with_y_grid_points(12)
        .with_y_std_devs(6.5)
        .with_gauss_hermite_points(24)
        .with_market_rate_accuracy(1e-12)
        .with_smile_pretreatment(MfSmilePretreatment::None);

    fn build_mf<T: Real>(
        ref_date: Date,
        dc: &DayCounter,
        ex: Date,
        swap_idx: &DatedSwapIndex,
        settings: &MfModelSettings,
        r: T,
    ) -> DatedMarkovFunctional<T> {
        let curve = FlatForwardCurve::new(ref_date, r);
        DatedMarkovFunctional::from_swaption_smiles(
            &curve,
            dc.clone(),
            T::from_f64(0.02),
            vec![],
            vec![T::from_f64(0.010)],
            &[(
                ex,
                Period::Years(3),
                MfSmileSource::flat_black(T::from_f64(0.22)),
            )],
            swap_idx,
            settings.clone(),
        )
        .unwrap()
    }

    #[allow(clippy::too_many_arguments)]
    fn price_e2e<T: Real>(
        ref_date: Date,
        dc: &DayCounter,
        ex: Date,
        swap: &DatedIborSwap,
        swap_idx: &DatedSwapIndex,
        fix: &IndexFixings,
        settings: &MfModelSettings,
        cm: CashAnnuityModel,
        r: T,
        k: T,
    ) -> T {
        let curve = FlatForwardCurve::new(ref_date, r);
        let mkt = IndexMarket {
            as_of: ref_date,
            history: fix,
            policy: FixingPolicy::default(),
            forward: &curve,
            curve_clock: dc,
        };
        let mf = build_mf(ref_date, dc, ex, swap_idx, settings, r);
        mf.price_european_swaption(
            swap,
            ex,
            k,
            T::zero(),
            DatedSwaptionSettlement::ParYield(cm),
            &mkt,
            &curve,
            dc,
            32,
            6.5,
        )
        .unwrap()
    }

    let r0 = 0.032_f64;
    let k0 = 0.028_f64;
    let h = 1e-6;

    for cm in [CashAnnuityModel::DiscountCurve, CashAnnuityModel::SwapRate] {
        let d1 = price_e2e(
            ref_date,
            &dc,
            ex,
            &swap,
            &swap_idx,
            &fix,
            &settings,
            cm,
            Dual::<2>::variable(r0, 0),
            Dual::variable(k0, 1),
        );
        let d2 = price_e2e(
            ref_date,
            &dc,
            ex,
            &swap,
            &swap_idx,
            &fix,
            &settings,
            cm,
            Dual2::<2>::variable(r0, 0),
            Dual2::variable(k0, 1),
        );

        let fd_r = (price_e2e(
            ref_date,
            &dc,
            ex,
            &swap,
            &swap_idx,
            &fix,
            &settings,
            cm,
            r0 + h,
            k0,
        ) - price_e2e(
            ref_date,
            &dc,
            ex,
            &swap,
            &swap_idx,
            &fix,
            &settings,
            cm,
            r0 - h,
            k0,
        )) / (2.0 * h);
        let fd_k = (price_e2e(
            ref_date,
            &dc,
            ex,
            &swap,
            &swap_idx,
            &fix,
            &settings,
            cm,
            r0,
            k0 + h,
        ) - price_e2e(
            ref_date,
            &dc,
            ex,
            &swap,
            &swap_idx,
            &fix,
            &settings,
            cm,
            r0,
            k0 - h,
        )) / (2.0 * h);

        assert!(d1.d[0].abs() > 1.0 && d1.d[1].abs() > 1.0);
        near(d1.val, d2.val, 1e-12);
        near(d1.d[0], fd_r, 5e-4);
        near(d1.d[1], fd_k, 5e-4);
        near(d2.d1[0], d1.d[0], 1e-9);
        near(d2.d1[1], d1.d[1], 1e-9);

        // End-to-end Dual2 Hessian wrt (r, K) vs central FD of Dual d1.
        let rp = price_e2e(
            ref_date,
            &dc,
            ex,
            &swap,
            &swap_idx,
            &fix,
            &settings,
            cm,
            Dual::<2>::variable(r0 + h, 0),
            Dual::from_value(k0),
        );
        let rm = price_e2e(
            ref_date,
            &dc,
            ex,
            &swap,
            &swap_idx,
            &fix,
            &settings,
            cm,
            Dual::<2>::variable(r0 - h, 0),
            Dual::from_value(k0),
        );
        let kp = price_e2e(
            ref_date,
            &dc,
            ex,
            &swap,
            &swap_idx,
            &fix,
            &settings,
            cm,
            Dual::<2>::variable(r0, 0),
            Dual::from_value(k0 + h),
        );
        let km = price_e2e(
            ref_date,
            &dc,
            ex,
            &swap,
            &swap_idx,
            &fix,
            &settings,
            cm,
            Dual::<2>::variable(r0, 0),
            Dual::from_value(k0 - h),
        );
        let fd_rr = (rp.d[0] - rm.d[0]) / (2.0 * h);
        let fd_rk = (kp.d[0] - km.d[0]) / (2.0 * h);
        assert!(
            (d2.d2[0][0] - fd_rr).abs() <= 1e-3 * fd_rr.abs().max(1.0),
            "{cm:?}: d2_rr={} vs fd_rr={fd_rr}",
            d2.d2[0][0]
        );
        assert!(
            (d2.d2[0][1] - fd_rk).abs() <= 1e-3 * fd_rk.abs().max(1.0),
            "{cm:?}: d2_rk={} vs fd_rk={fd_rk}",
            d2.d2[0][1]
        );
        near(d2.d2[1][0], d2.d2[0][1], 1e-10);

        // Exact Dual2 Hessian of `price_european_swaption` wrt external curve rate and strike.
        let mf_const_d2 = build_mf(
            ref_date,
            &dc,
            ex,
            &swap_idx,
            &settings,
            Dual2::<2>::from_value(r0),
        );
        let mf_const_d1 = build_mf(
            ref_date,
            &dc,
            ex,
            &swap_idx,
            &settings,
            Dual::<2>::from_value(r0),
        );
        let eval_ext_d1 = |r: Dual<2>, k: Dual<2>| {
            let c = FlatForwardCurve::new(ref_date, r);
            let m = IndexMarket {
                as_of: ref_date,
                history: &fix,
                policy: FixingPolicy::default(),
                forward: &c,
                curve_clock: &dc,
            };
            mf_const_d1
                .price_european_swaption(
                    &swap,
                    ex,
                    k,
                    Dual::zero(),
                    DatedSwaptionSettlement::ParYield(cm),
                    &m,
                    &c,
                    &dc,
                    32,
                    6.5,
                )
                .unwrap()
        };
        let c_ext_d2 = FlatForwardCurve::new(ref_date, Dual2::variable(r0, 0));
        let m_ext_d2 = IndexMarket {
            as_of: ref_date,
            history: &fix,
            policy: FixingPolicy::default(),
            forward: &c_ext_d2,
            curve_clock: &dc,
        };
        let ext_d2 = mf_const_d2
            .price_european_swaption(
                &swap,
                ex,
                Dual2::variable(k0, 1),
                Dual2::zero(),
                DatedSwaptionSettlement::ParYield(cm),
                &m_ext_d2,
                &c_ext_d2,
                &dc,
                32,
                6.5,
            )
            .unwrap();
        let erp = eval_ext_d1(Dual::variable(r0 + h, 0), Dual::from_value(k0));
        let erm = eval_ext_d1(Dual::variable(r0 - h, 0), Dual::from_value(k0));
        let ekp = eval_ext_d1(Dual::variable(r0, 0), Dual::from_value(k0 + h));
        let ekm = eval_ext_d1(Dual::variable(r0, 0), Dual::from_value(k0 - h));
        near(ext_d2.d2[0][0], (erp.d[0] - erm.d[0]) / (2.0 * h), 1e-4);
        near(ext_d2.d2[0][1], (ekp.d[0] - ekm.d[0]) / (2.0 * h), 1e-4);
        near(ext_d2.d2[1][0], ext_d2.d2[0][1], 1e-10);

        // TapeVar reverse-mode adjoints must match forward-mode Dual derivatives.
        let guard = TapeScope::guard();
        let r_tv = TapeScope::with_active(|t| t.input(r0));
        let k_tv = TapeScope::with_active(|t| t.input(k0));
        let pv_tv = price_e2e(
            ref_date, &dc, ex, &swap, &swap_idx, &fix, &settings, cm, r_tv, k_tv,
        );
        let mut tape: ArenaTape = guard.stop().unwrap();
        let adj = tape.gradient_from(pv_tv);
        near(pv_tv.val(), d1.val, 1e-10);
        near(adj.gradient(r_tv), d1.d[0], 1e-8);
        near(adj.gradient(k_tv), d1.d[1], 1e-8);
        tape.clear();
    }

    // 5. Tape length unchanged on error paths (mid-loop invalid IRR domain, bad grid, bad strike, bad tenor).
    let guard = TapeScope::guard();
    let r_tv = TapeScope::with_active(|t| t.input(r0));
    let k_tv = TapeScope::with_active(|t| t.input(k0));
    let curve_tv = FlatForwardCurve::new(ref_date, r_tv);
    let mkt_tv = IndexMarket {
        as_of: ref_date,
        history: &fix,
        policy: FixingPolicy::default(),
        forward: &curve_tv,
        curve_clock: &dc,
    };
    let mf_tv = build_mf(ref_date, &dc, ex, &swap_idx, &settings, r_tv);

    let annual_swap = build_clean_swap(ex, ymd(2028, 6, 14), 100.0, ibor.clone(), SwapType::Payer);
    let bad_tenor_swap = build_clean_swap_with_fixed_tenor(
        ex,
        ymd(2028, 6, 14),
        Period::Months(5),
        100.0,
        ibor.clone(),
        SwapType::Payer,
    );

    let len_before = TapeScope::with_active(|t| t.len());

    // Mid-loop IRR domain error: annual fixed leg (nu = 1) with spread = -1.5 drives 1 + S / nu <= 0
    // after TapeVar operations have already executed inside the state loop.
    let err_irr = mf_tv.price_european_swaption(
        &annual_swap,
        ex,
        k_tv,
        TapeVar::from_f64(-1.5),
        DatedSwaptionSettlement::ParYield(CashAnnuityModel::DiscountCurve),
        &mkt_tv,
        &curve_tv,
        &dc,
        16,
        6.5,
    );
    assert!(matches!(err_irr, Err(MarkovFunctionalError::Numerical)));
    assert_eq!(TapeScope::with_active(|t| t.len()), len_before);

    let err_grid = mf_tv.price_european_swaption(
        &annual_swap,
        ex,
        k_tv,
        TapeVar::from_f64(0.0),
        DatedSwaptionSettlement::ParYield(CashAnnuityModel::DiscountCurve),
        &mkt_tv,
        &curve_tv,
        &dc,
        1,
        6.5,
    );
    assert!(matches!(
        err_grid,
        Err(MarkovFunctionalError::InvalidSettings)
    ));
    assert_eq!(TapeScope::with_active(|t| t.len()), len_before);

    let err_nan = mf_tv.price_european_swaption(
        &annual_swap,
        ex,
        TapeVar::from_f64(f64::NAN),
        TapeVar::from_f64(0.0),
        DatedSwaptionSettlement::ParYield(CashAnnuityModel::SwapRate),
        &mkt_tv,
        &curve_tv,
        &dc,
        16,
        6.5,
    );
    assert!(matches!(
        err_nan,
        Err(MarkovFunctionalError::InvalidInstrument)
    ));
    assert_eq!(TapeScope::with_active(|t| t.len()), len_before);

    let err_tenor = mf_tv.price_european_swaption(
        &bad_tenor_swap,
        ex,
        k_tv,
        TapeVar::from_f64(0.0),
        DatedSwaptionSettlement::ParYield(CashAnnuityModel::DiscountCurve),
        &mkt_tv,
        &curve_tv,
        &dc,
        16,
        6.5,
    );
    assert!(matches!(
        err_tenor,
        Err(MarkovFunctionalError::InvalidInstrument)
    ));
    assert_eq!(TapeScope::with_active(|t| t.len()), len_before);

    let mut tape: ArenaTape = guard.stop().unwrap();
    tape.clear();
}

#[test]
fn markov_functional_par_yield_swap_rate_day_counters_and_mid_swap_rejection() {
    let ref_date = ymd(2025, 6, 16);
    let dc_curve = DayCounter::Act365Fixed;
    let cal = Arc::new(BitsetCalendar::null_calendar());
    let ibor_6m = Arc::new(
        RateIndex::ibor(
            "Euribor6M",
            Period::Months(6),
            cal.clone(),
            2,
            BusinessDayConvention::Unadjusted,
            false,
            DayCounter::Act360,
        )
        .unwrap(),
    );
    let swap_idx = clean_swap_index_1y(ibor_6m.clone());
    let fix_6m = IndexFixings::empty(&ibor_6m);
    let curve = FlatForwardCurve::new(ref_date, 0.08_f64);
    let mkt = IndexMarket {
        as_of: ref_date,
        history: &fix_6m,
        policy: FixingPolicy::default(),
        forward: &curve,
        curve_clock: &dc_curve,
    };

    let slices = [
        (
            ymd(2026, 6, 16),
            Period::Years(3),
            MfSmileSource::flat_normal(1e-6),
        ),
        (
            ymd(2026, 8, 31),
            Period::Years(3),
            MfSmileSource::flat_normal(1e-6),
        ),
        (
            ymd(2026, 12, 18),
            Period::Years(2),
            MfSmileSource::flat_normal(1e-6),
        ),
    ];
    let mf_zero = DatedMarkovFunctional::from_swaption_smiles(
        &curve,
        dc_curve.clone(),
        0.02,
        vec![],
        vec![0.0],
        &slices,
        &swap_idx,
        MfModelSettings::default()
            .with_y_grid_points(24)
            .with_y_std_devs(7.0)
            .with_gauss_hermite_points(32)
            .with_market_rate_accuracy(1e-12)
            .with_rate_bounds(-0.10, 2.0)
            .with_smile_pretreatment(MfSmilePretreatment::None),
    )
    .unwrap();

    let pay = SwapPayment {
        calendar: &cal,
        convention: BusinessDayConvention::Unadjusted,
        lag_business_days: 0,
    };

    let cases = [
        (
            DayCounter::Act365FixedCanadian,
            ymd(2026, 6, 16),
            ymd(2026, 6, 18),
            ymd(2028, 6, 18),
        ),
        (
            DayCounter::ActActIsma,
            ymd(2026, 6, 16),
            ymd(2026, 6, 18),
            ymd(2028, 6, 18),
        ),
        (
            DayCounter::Thirty360(Thirty360Convention::BondBasis),
            ymd(2026, 8, 31),
            ymd(2026, 9, 2),
            ymd(2028, 9, 2),
        ),
    ];

    for (fixed_dc, ex, eff, mat) in cases {
        let fixed_sched = ScheduleBuilder::new(eff, mat, Period::Months(6), cal.clone())
            .convention(BusinessDayConvention::Unadjusted)
            .termination_convention(BusinessDayConvention::Unadjusted)
            .rule(DateGenerationRule::Forward)
            .try_build()
            .unwrap();
        let float_sched = ScheduleBuilder::new(eff, mat, Period::Months(6), cal.clone())
            .convention(BusinessDayConvention::Unadjusted)
            .termination_convention(BusinessDayConvention::Unadjusted)
            .rule(DateGenerationRule::Forward)
            .try_build()
            .unwrap();
        let swap = DatedIborSwap::from_schedules(
            &fixed_sched,
            &float_sched,
            DatedIborSwapTerms {
                side: SwapType::Payer,
                notional: 1_000_000.0,
                index: ibor_6m.clone(),
                fixed_tenor: Period::Months(6),
                float_tenor: Period::Months(6),
                fixed_clock: fixed_dc.clone(),
                float_clock: DayCounter::Act360,
                fixed_payment: pay,
                float_payment: pay,
                coupon_convention: IborCouponConvention::default(),
            },
        )
        .unwrap();

        let s0 = swap
            .price(
                &mkt,
                &curve,
                &dc_curve,
                SwapValuationDates::at(ref_date),
                0.0,
                1.0,
                0.0,
            )
            .unwrap()
            .fair_fixed_rate
            .unwrap();
        let y = InterestRate::try_new(
            s0,
            fixed_dc.clone(),
            Compounding::Compounded(Frequency::Semiannual),
        )
        .unwrap();
        let flows: Vec<YieldCashflow<f64>> = swap.fixed_unit_leg().collect();

        for cm in [CashAnnuityModel::SwapRate, CashAnnuityModel::DiscountCurve] {
            let pv = mf_zero
                .price_european_swaption(
                    &swap,
                    ex,
                    0.02,
                    0.0,
                    DatedSwaptionSettlement::ParYield(cm),
                    &mkt,
                    &curve,
                    &dc_curve,
                    32,
                    7.0,
                )
                .unwrap();
            let settle_date = match cm {
                CashAnnuityModel::SwapRate => ex,
                CashAnnuityModel::DiscountCurve => eff,
            };
            let ann =
                try_cashflows_npv_at_yield(&flows, &y, settle_date, settle_date, false).unwrap();
            let df_settle =
                curve.discount_factor(dc_curve.year_fraction(ref_date, settle_date, None, None));
            let expected = df_settle * ann * (s0 - 0.02);
            near(pv, expected, 1e-4);
        }
    }

    // Mid-swap exercise (swap starts before exercise, including case with empty active_float)
    // must return Err(MarkovFunctionalError::InvalidInstrument) matching DatedEuropeanSwaption::new.
    let ibor_12m = Arc::new(
        RateIndex::ibor(
            "Euribor12M",
            Period::Months(12),
            cal.clone(),
            2,
            BusinessDayConvention::Unadjusted,
            false,
            DayCounter::Act360,
        )
        .unwrap(),
    );
    let fix_12m = IndexFixings::empty(&ibor_12m);
    let mkt_12m = IndexMarket {
        as_of: ref_date,
        history: &fix_12m,
        policy: FixingPolicy::default(),
        forward: &curve,
        curve_clock: &dc_curve,
    };
    let mid_fixed = ScheduleBuilder::new(
        ymd(2025, 6, 18),
        ymd(2027, 6, 18),
        Period::Months(6),
        cal.clone(),
    )
    .convention(BusinessDayConvention::Unadjusted)
    .termination_convention(BusinessDayConvention::Unadjusted)
    .rule(DateGenerationRule::Forward)
    .try_build()
    .unwrap();
    let mid_float = ScheduleBuilder::new(
        ymd(2025, 6, 18),
        ymd(2027, 6, 18),
        Period::Months(12),
        cal.clone(),
    )
    .convention(BusinessDayConvention::Unadjusted)
    .termination_convention(BusinessDayConvention::Unadjusted)
    .rule(DateGenerationRule::Forward)
    .try_build()
    .unwrap();
    let mid_swap = DatedIborSwap::from_schedules(
        &mid_fixed,
        &mid_float,
        DatedIborSwapTerms {
            side: SwapType::Receiver,
            notional: 1_000_000.0,
            index: ibor_12m,
            fixed_tenor: Period::Months(6),
            float_tenor: Period::Months(12),
            fixed_clock: DayCounter::Act365Fixed,
            float_clock: DayCounter::Act360,
            fixed_payment: pay,
            float_payment: pay,
            coupon_convention: IborCouponConvention::default(),
        },
    )
    .unwrap();

    for ex in [ymd(2026, 12, 18), ymd(2026, 6, 18)] {
        assert!(
            DatedEuropeanSwaption::new(
                mid_swap.clone(),
                ex,
                0.04,
                0.0,
                DatedSwaptionSettlement::ParYield(CashAnnuityModel::DiscountCurve),
            )
            .is_err()
        );
        for cm in [CashAnnuityModel::DiscountCurve, CashAnnuityModel::SwapRate] {
            let err = mf_zero.price_european_swaption(
                &mid_swap,
                ex,
                0.04,
                0.0,
                DatedSwaptionSettlement::ParYield(cm),
                &mkt_12m,
                &curve,
                &dc_curve,
                32,
                7.0,
            );
            assert!(
                matches!(err, Err(MarkovFunctionalError::InvalidInstrument)),
                "expected InvalidInstrument for mid-swap exercise {ex} ({cm:?}), got {err:?}"
            );
        }
    }
}

fn stub_model() -> DatedMarkovFunctional {
    let at = ymd(2025, 1, 1);
    let curve = FlatForwardCurve::new(at, 0.07);
    DatedMarkovFunctional::from_caplet_smiles(
        &curve,
        DayCounter::Act365Fixed,
        0.02,
        vec![at.add_days(365)],
        vec![0.01, 0.01],
        &[
            (at.add_days(365), MfSmileSource::flat_normal(0.015)),
            (at.add_days(730), MfSmileSource::flat_normal(0.015)),
        ],
        &clean_ibor_6m(),
        MfModelSettings::default()
            .with_y_grid_points(16)
            .with_y_std_devs(7.)
            .with_gauss_hermite_points(16)
            .with_smile_pretreatment(MfSmilePretreatment::None),
    )
    .unwrap()
}

#[test]
fn a_short_at_par_stub_uses_the_resolved_deposit_for_both_settlements() {
    let m = stub_model();
    let at = m.reference_date();
    let s = at.add_days(365);
    let e = s.add_months(3, false);
    let dc = DayCounter::Act365Fixed;
    let f = FlatForwardCurve::new(at, 0.07);
    let price = |tenor, settlement| {
        let index = Arc::new(
            RateIndex::ibor(
                "stub",
                tenor,
                Arc::new(BitsetCalendar::null_calendar()),
                0,
                BusinessDayConvention::Unadjusted,
                false,
                dc.clone(),
            )
            .unwrap(),
        );
        let swap = build_clean_swap(s, e, 1., index.clone(), SwapType::Payer);
        assert_eq!(swap.floating_leg()[0].fixing_end_date(), e);
        let history = IndexFixings::empty(&index);
        let market = IndexMarket {
            as_of: at,
            history: &history,
            forward: &f,
            policy: Default::default(),
            curve_clock: &dc,
        };
        m.price_european_swaption(&swap, s, 0.07, 0., settlement, &market, &f, &dc, 16, 7.)
            .unwrap()
    };
    for settle in [
        DatedSwaptionSettlement::Physical,
        DatedSwaptionSettlement::ParYield(CashAnnuityModel::DiscountCurve),
        DatedSwaptionSettlement::ParYield(CashAnnuityModel::SwapRate),
    ] {
        near(
            price(Period::Months(6), settle),
            price(Period::Months(3), settle),
            1e-14,
        );
    }
    let gross = 1. + 0.07 * dc.year_fraction(s, e, None, None);
    let put = m
        .zerobond_option(s, s, e, 1. / gross, false, Some((&f, &dc)))
        .unwrap();
    near(
        price(Period::Months(6), DatedSwaptionSettlement::Physical),
        gross * put,
        5e-14,
    );
}

#[test]
fn tiny_market_carry_is_preserved_in_forecasts_and_an_already_reset_caplet() {
    let m = stub_model();
    let at = m.reference_date();
    let dc = DayCounter::Act365Fixed;
    let ibor = clean_ibor_6m();
    let history = IndexFixings::empty(&ibor);
    let index = clean_swap_index_1y(ibor.clone());
    for r in [-1e-18, 1e-18] {
        let f = FlatForwardCurve::new(at, r);
        let market = IndexMarket {
            as_of: at,
            history: &history,
            forward: &f,
            policy: Default::default(),
            curve_clock: &dc,
        };
        let reset = at.add_days(365);
        near(
            m.ibor_forward_rate(&ibor, &market, reset, at, 0.).unwrap() / r,
            1.,
            2e-14,
        );
        let pv = m
            .price_caplet(at, &ibor, 0., r > 0., &market, &f, &dc, 8, 7.)
            .unwrap();
        near(
            pv / r.abs(),
            dc.year_fraction(at, at.add_months(6, false), None, None),
            2e-14,
        );
        let swap_market = ql_rates::DatedSwapIndexMarket {
            index: &index,
            ibor: IndexMarket {
                as_of: at,
                history: &history,
                forward: &f,
                policy: Default::default(),
                curve_clock: &dc,
            },
            discount: &f,
            discount_clock: &dc,
            today: ql_curves::TodayFixing::Forecast,
        };
        near(
            m.cms_swap_rate(&swap_market, reset, Period::Years(1), at, 0.)
                .unwrap()
                / r,
            1.,
            2e-14,
        );
    }
}

#[test]
fn mf_standardized_transitions_are_invariant_to_common_volatility_scale() {
    let state = |s| MfStateProcess::new(0.02, vec![1.], vec![s, 2. * s]).unwrap();
    let base = state(1.);
    for s in [1e-200, 1e200] {
        let m = state(s);
        near(
            m.std_deviation(0., 2.) / s,
            base.std_deviation(0., 2.),
            2e-14,
        );
        for (u, v) in m
            .y_grid(8., 8, 2., 0.75, -1.25)
            .iter()
            .zip(base.y_grid(8., 8, 2., 0.75, -1.25))
        {
            near(*u, v, 2e-14);
        }
    }
}

#[test]
fn secondary_calibration_respects_the_fixed_initial_volatility_scale() {
    let m = stub_model();
    let at = m.reference_date();
    let dc = DayCounter::Act365Fixed;
    let ibor = clean_ibor_6m();
    let history = IndexFixings::empty(&ibor);
    let f = FlatForwardCurve::new(at, 0.07);
    let market = IndexMarket {
        as_of: at,
        history: &history,
        forward: &f,
        policy: Default::default(),
        curve_clock: &dc,
    };
    let fix = at.add_days(550);
    let end = ibor.maturity_date(fix).unwrap();
    let t = dc.year_fraction(at, fix, None, None);
    let ann = dc.year_fraction(fix, end, None, None)
        * f.discount_factor(dc.year_fraction(at, end, None, None));
    let k = m.ibor_forward_rate(&ibor, &market, fix, at, 0.).unwrap();
    let target = m
        .with_volatilities(vec![0.01, 0.017])
        .unwrap()
        .price_caplet(fix, &ibor, k, true, &market, &f, &dc, 16, 7.)
        .unwrap();
    let quote = ql_vol::implied_normal_vol(k, k, t, target / ann, true).unwrap();
    let mut fitted = None;
    // One unlagged floating coupon is a caplet on the same deposit.
    for (n, scale) in [
        (1., 0.01),
        (1., 1e-12),
        (1., 1e4),
        (1e-14, 0.01),
        (1e160, 0.01),
    ] {
        let basket = [if n == 1. {
            MfCalibrationInstrument::Caplet {
                fixing_date: fix,
                index: (*ibor).clone(),
                strike: Some(k),
                quote_model: OptionletModel::Normal,
                volatility: quote,
            }
        } else {
            MfCalibrationInstrument::Swaption {
                expiry: fix,
                swap: build_clean_swap(fix, end, n, ibor.clone(), SwapType::Payer),
                strike: Some(k),
                quote_model: OptionletModel::Normal,
                volatility: quote,
            }
        }];
        let initial = m.with_volatilities(vec![scale, scale]).unwrap();
        let fit = initial
            .calibrate_step_volatilities(
                &basket,
                &market,
                &f,
                &dc,
                &dc,
                None,
                16,
                7.,
                100,
                n * 1e-10,
            )
            .unwrap();
        near(fit.rows[0].market_value / n, target, 1e-14);
        near(fit.rows[0].model_value / n, target, 1e-10);
        near(fit.rmse / n, fit.rows[0].residual.abs() / n, 1e-14);
        let ratio = fit.calibrated_volatilities[1] / scale;
        near(ratio, *fitted.get_or_insert(ratio), 1e-5);
    }
}

#[test]
fn mf_variance_retains_positive_intervals_shorter_than_a_clock_ulp() {
    let model = MfStateProcess::new(0., vec![1.], vec![2., 3.]).unwrap();
    let dt = 2_f64.powi(-60);
    near(model.variance(0., dt) / dt, 4., 1e-14);
    near(model.variance(2., dt) / dt, 9., 1e-14);
}

#[test]
fn unchanged_markov_volatilities_do_not_move_off_grid_coupon_discounts() {
    let model = stub_model();
    let repeated = model
        .with_volatilities(model.volatilities().to_vec())
        .unwrap();
    let changed = model.with_volatilities(vec![0.01, 0.017]).unwrap();
    let restored = changed
        .with_volatilities(model.volatilities().to_vec())
        .unwrap();
    for rebuilt in [repeated, restored] {
        let deviation = model
            .discrete_numeraire_surface()
            .iter()
            .flatten()
            .zip(rebuilt.discrete_numeraire_surface().iter().flatten())
            .map(|(a, b)| (a - b).abs())
            .fold(0., f64::max);
        near(deviation, 0., 1e-14);
    }
}
