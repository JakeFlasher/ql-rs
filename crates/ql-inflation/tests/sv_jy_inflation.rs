//! Comprehensive Independent Verification Suite for the Exact Affine Stochastic-Volatility
//! Jarrow–Yildirim (`SV-JY`) Hybrid Inflation–Rates Engine.

use ql_ad::{Dual, Dual2, Real, TapeScope, TapeVar};
use ql_curves::{FlatForwardCurve, SwapPayment, SwapValuationDates};
use ql_inflation::{
    AnalyticJy3fEngine, CpiCouponBase, CpiInterpolation, CpiLegRedemption,
    DatedFlooredInflationBond, DatedJy3fModel, DatedLpiSwap, DatedLpiSwapKind, DatedLpiSwapTerms,
    DatedMultiplicativeSeasonality, DatedYoyCapFloor, DatedYoyCapFloorTerms, DatedYoyError,
    DatedYoyStrike, DatedZciis, DatedZciisTerms, InflationSwapSide, Jy3fFactorVol, Jy3fMarket,
    Jy3fMcConfig, Jy3fParams, MonthlyCpiHistory, MonthlyCpiIndex, MonthlyYoyHistory,
    MonthlyZeroCurve, MonthlyZeroExtrapolation, MonthlyZeroTerms, SvJyAdiConfig,
    SvJyBermudanYyiisSwaption, SvJyBermudanZciisSwaption, SvJyCalibrationConfig,
    SvJyCalibrationInstrument, SvJyCalibrationQuote, SvJyCallableFlooredLinker, SvJyComplex,
    SvJyCorrelation, SvJyFactorVol, SvJyFourierConfig, SvJyInflationError, SvJyLinkerCoupon,
    SvJyLinkerExerciseEvent, SvJyLinkerStrikeType, SvJyLpiSwapKind, SvJyLpiSwapSpec,
    SvJyLsmcConfig, SvJyMcConfig, SvJyModel, SvJyParams, SvJyRiccatiConfig, YoyHistory,
    YoySwapIndex, ZciisSide, calibrate_sv_jy_smile, cpi_month_offset,
    price_bermudan_yyiis_swaption_adi, price_bermudan_yyiis_swaption_lsmc,
    price_bermudan_zciis_swaption_adi, price_bermudan_zciis_swaption_lsmc,
    price_callable_floored_linker_adi, price_callable_floored_linker_lsmc, price_dated_lpi_swap_mc,
    price_european_ratio_option_mc, price_lpi_swap_mc, solve_callable_floored_linker_oas,
    verify_mc_bond_conservation,
};
use ql_time::{
    BitsetCalendar,
    BusinessDayConvention::{self, ModifiedFollowing, Unadjusted},
    Date, DateGenerationRule, DayCounter, Period, Schedule, ScheduleBuilder,
};
use std::sync::Arc;

fn d(y: i32, m: u8, day: u8) -> Date {
    Date::from_ymd(y, m, day).unwrap()
}

fn near(got: f64, want: f64, tol: f64, label: &str) {
    assert!(
        (got - want).abs() <= tol,
        "{label}: got {got:.15e} vs want {want:.15e} (diff {:.3e} > tol {tol:.3e})",
        (got - want).abs()
    );
}

fn sample_sv_jy<T: Real>(xi_v: T, rho_iv: T) -> SvJyModel<T> {
    let p = SvJyParams::continuous(
        T::from_f64(0.05),
        T::from_f64(0.04),
        SvJyFactorVol::piecewise(
            vec![2.0, 5.0],
            vec![T::from_f64(0.008), T::from_f64(0.010), T::from_f64(0.009)],
        ),
        SvJyFactorVol::piecewise(vec![3.0], vec![T::from_f64(0.006), T::from_f64(0.007)]),
        SvJyFactorVol::piecewise(
            vec![2.0, 5.0],
            vec![T::from_f64(0.022), T::from_f64(0.028), T::from_f64(0.025)],
        ),
        T::from_f64(1.2),
        T::from_f64(1.0),
        xi_v,
        T::from_f64(1.0),
        SvJyCorrelation {
            rho_nr: T::from_f64(0.55),
            rho_ni: T::from_f64(-0.20),
            rho_nv: T::from_f64(-0.15),
            rho_ri: T::from_f64(0.25),
            rho_rv: T::from_f64(-0.10),
            rho_iv,
        },
    );
    SvJyModel::new(p).unwrap()
}

fn flat_curve_factors(r_nom: f64, r_real: f64, t: f64) -> (f64, f64) {
    let pn = (-r_nom * t).exp();
    let fwd_ratio = ((r_nom - r_real) * t).exp();
    (pn, fwd_ratio)
}

#[test]
fn mc_lpi_keeps_first_positive_observation_and_subsequent_coupons() {
    let m = sample_sv_jy(0.5, -0.4);
    let spec = SvJyLpiSwapSpec {
        notional: 100.,
        fixed_rate: 0.,
        kind: SvJyLpiSwapKind::ZeroCoupon,
        pay_fixed: true,
        period_times: vec![1e-12, 1.],
        nominal_discounts: vec![1., 0.96],
        forward_cpi_ratios: vec![1., 1.02],
        floor_rate: Some(0.01),
        cap_rate: Some(0.01),
    };
    let cfg = SvJyMcConfig {
        num_paths: 4,
        steps_per_year: 1,
        ..Default::default()
    };
    let value = price_lpi_swap_mc(&m, &spec, cfg).unwrap();
    // Both observed ratios are pinned by the collar, irrespective of the path.
    near(value.expected_lpi_indices[0], 1.01, 1e-14, "first reset");
    near(
        value.npv,
        96. * (1.01_f64.powi(2) - 1.),
        1e-12,
        "second reset",
    );
    let short = SvJyLpiSwapSpec {
        period_times: vec![1e-12, 4e-12],
        floor_rate: Some(0.),
        cap_rate: Some(0.),
        ..spec
    };
    let value = price_lpi_swap_mc(&m, &short, cfg).unwrap();
    assert_eq!(value.expected_lpi_indices, [1., 1.]);
}

fn deterministic_sv_jy() -> SvJyModel<f64> {
    let mut params = sample_sv_jy(0., 0.).params().clone();
    params.sigma_n = SvJyFactorVol::constant(0.);
    params.sigma_r = SvJyFactorVol::constant(0.);
    params.sigma_i = SvJyFactorVol::constant(0.);
    SvJyModel::new(params).unwrap()
}

#[test]
fn nested_periodic_lpi_fair_rate_matches_fractional_compounding() {
    use ql_ad::Jet1;
    fn seed_pair<T: Real>(x: T) -> Jet1<Jet1<T>> {
        Jet1::variable(Jet1::variable(x))
    }
    let ratio = seed_pair(seed_pair(seed_pair(Dual2::<1>::variable(1.03, 0))));
    let model = deterministic_sv_jy().map_scalars(Real::from_f64);
    let spec = SvJyLpiSwapSpec {
        notional: Real::one(),
        fixed_rate: Real::zero(),
        kind: SvJyLpiSwapKind::PeriodicCompounded,
        pay_fixed: true,
        period_times: vec![0.4],
        nominal_discounts: vec![Real::one()],
        forward_cpi_ratios: vec![ratio],
        floor_rate: None,
        cap_rate: None,
    };
    let cfg = SvJyMcConfig {
        num_paths: 4,
        steps_per_year: 1,
        ..Default::default()
    };
    let rate = price_lpi_swap_mc(&model, &spec, cfg)
        .unwrap()
        .fair_fixed_rate
        .unwrap();
    // At par (1 + rate)^0.4 = ratio. Order eight requires a fourth Newton step.
    let a = 1. / 0.4;
    let expected = (0..8).fold(1.03_f64.powf(a - 8.), |v, j| v * (a - f64::from(j)));
    near(
        rate.dv.dv.dv.dv.dv.dv.d2[0][0],
        expected,
        1e-10,
        "annualized risk",
    );
}

#[test]
fn linker_credits_each_early_coupon_once_with_rannacher_damping() {
    let model = deterministic_sv_jy();
    let adi = SvJyAdiConfig {
        n_x: 5,
        n_y: 5,
        n_v: 5,
        steps_per_year: 1,
        rannacher_steps: 2,
        ..Default::default()
    };
    let mc = SvJyLsmcConfig {
        train_paths: 64,
        eval_paths: 64,
        steps_per_year: 1,
        ..Default::default()
    };
    for payment_time in [1e-12, 1.5e-11] {
        let linker = SvJyCallableFlooredLinker {
            notional: 100.,
            maturity_time: 1.,
            maturity_discount_factor: 1.,
            maturity_forward_cpi_ratio: 1.,
            deflation_floor_ratio: 0.,
            accrued_at_valuation: 0.,
            coupons: vec![SvJyLinkerCoupon {
                payment_time,
                accrual_fraction: 1.,
                real_coupon_rate: 0.05,
                discount_factor: 1.,
                forward_cpi_ratio: 1.,
            }],
            events: vec![],
        };
        let v = price_callable_floored_linker_adi(&model, &linker, 0., &adi).unwrap();
        near(v.dirty_npv, 105., 1e-11, "ADI coupon and principal");
        let mut fast = model.params().clone();
        fast.kappa_v = 2_000.;
        let fast = SvJyModel::new(fast).unwrap();
        let fast_pv = price_callable_floored_linker_adi(&fast, &linker, 0., &adi).unwrap();
        near(
            fast_pv.dirty_npv,
            105.,
            1e-10,
            "constant variance under rapid reversion",
        );
        let v = price_callable_floored_linker_lsmc(&model, &linker, 0., mc).unwrap();
        near(v.npv, 105., 1e-11, "MC coupon and principal");
    }
}

#[test]
fn linker_clean_price_rejects_overflow_after_accrued_subtraction() {
    type D = Dual<1>;
    let model = deterministic_sv_jy().map_scalars(D::from_value);
    let cfg = SvJyAdiConfig {
        n_x: 5,
        n_y: 5,
        n_v: 5,
        steps_per_year: 1,
        ..Default::default()
    };
    let bond = SvJyCallableFlooredLinker {
        notional: D {
            val: 100.,
            d: [1e296],
        },
        maturity_time: 1.,
        maturity_discount_factor: D::one(),
        maturity_forward_cpi_ratio: D::one(),
        deflation_floor_ratio: D::zero(),
        accrued_at_valuation: D {
            val: 1.,
            d: [-f64::MAX],
        },
        coupons: vec![],
        events: vec![],
    };
    for err in [
        price_callable_floored_linker_adi(&model, &bond, D::zero(), &cfg).unwrap_err(),
        solve_callable_floored_linker_oas(&model, &bond, bond.notional, &cfg).unwrap_err(),
    ] {
        assert!(matches!(err, SvJyInflationError::NumericalFailure(_)));
    }
}

#[test]
fn simultaneous_linker_rights_require_matching_units_in_both_engines_and_orders() {
    use SvJyLinkerStrikeType::{Nominal, Real};
    let model = deterministic_sv_jy();
    let adi = SvJyAdiConfig {
        n_x: 5,
        n_y: 5,
        n_v: 5,
        steps_per_year: 1,
        ..Default::default()
    };
    let mc = SvJyLsmcConfig {
        train_paths: 64,
        eval_paths: 64,
        steps_per_year: 1,
        ..Default::default()
    };
    let event = |is_call, strike_type, time| SvJyLinkerExerciseEvent {
        time,
        is_call,
        strike_type,
        strike_price: if is_call { 105. } else { 95. },
        accrued_interest: 0.,
        discount_factor: 1.,
        forward_cpi_ratio: 1.15,
    };
    for (call, put, call_ratio) in [
        (Nominal, Real, 1.15),
        (Real, Nominal, 1.15),
        (Nominal, Nominal, 1.15),
        (Real, Real, 1.15),
        (Real, Real, 1.01),
    ] {
        for put_time in [0.5, 0.75] {
            let mut bond = SvJyCallableFlooredLinker {
                notional: 100.,
                maturity_time: 1.,
                maturity_discount_factor: 1.,
                maturity_forward_cpi_ratio: 1.2,
                deflation_floor_ratio: 0.,
                accrued_at_valuation: 0.,
                coupons: vec![],
                events: vec![event(true, call, 0.5), event(false, put, put_time)],
            };
            bond.events[0].forward_cpi_ratio = call_ratio;
            let invalid = if put_time != 0.5 {
                None
            } else if call != put {
                Some("simultaneous linker call and put must both be nominal or both be real")
            } else if call == Real && call_ratio != 1.15 {
                Some("simultaneous real linker strikes need the same forward CPI ratio")
            } else {
                None
            };
            for _ in 0..2 {
                let grid = price_callable_floored_linker_adi(&model, &bond, 0., &adi);
                let paths = price_callable_floored_linker_lsmc(&model, &bond, 0., mc);
                if let Some(message) = invalid {
                    for err in [
                        bond.validate().unwrap_err(),
                        grid.unwrap_err(),
                        paths.unwrap_err(),
                    ] {
                        assert!(matches!(
                            err,
                            SvJyInflationError::InvalidParameters(reason) if reason == message
                        ));
                    }
                } else {
                    // The put is below the maturity value, so only the call can bind.
                    let expected = if call == Nominal {
                        105.
                    } else {
                        120_f64.min(105. * call_ratio)
                    };
                    near(
                        grid.unwrap().dirty_npv,
                        expected,
                        1e-11,
                        "ADI linker rights",
                    );
                    near(paths.unwrap().npv, expected, 1e-11, "LSMC linker rights");
                }
                bond.events.reverse();
            }
        }
    }
}

#[test]
fn simultaneous_linker_obstacles_share_one_continuation_and_spread_exposure() {
    let model = deterministic_sv_jy();
    for strike_type in [SvJyLinkerStrikeType::Nominal, SvJyLinkerStrikeType::Real] {
        let exercise = |is_call, strike_price| SvJyLinkerExerciseEvent {
            time: 0.5,
            is_call,
            strike_type,
            strike_price,
            accrued_interest: 0.,
            discount_factor: 1.,
            forward_cpi_ratio: 1.,
        };
        for (eps, put, call, notional) in [
            (1., 100., 100., 100.),
            (1e-170, 100., 100., 100.),
            (1e-308, 100., 100., 100.),
            (1., 99.75, 100.25, 100.5),
            (0., 100., 100., 100.),
        ] {
            let cfg = SvJyAdiConfig {
                n_x: 5,
                n_y: 5,
                n_v: 5,
                steps_per_year: 1,
                smooth_exercise_eps: eps,
                ..Default::default()
            };
            let mut bond = SvJyCallableFlooredLinker {
                notional,
                maturity_time: 1.,
                maturity_discount_factor: 1.,
                maturity_forward_cpi_ratio: 1.,
                deflation_floor_ratio: 0.,
                accrued_at_valuation: 0.,
                coupons: vec![],
                events: vec![exercise(true, call), exercise(false, put)],
            };
            // The put and call options are written on the same ex-coupon bond.
            let radius = |k: f64| (notional - k).hypot(eps);
            let expected = 0.5 * (put + call + radius(put) - radius(call));
            for _ in 0..2 {
                let price = price_callable_floored_linker_adi(&model, &bond, 0., &cfg).unwrap();
                near(price.dirty_npv, expected, 1e-11, "two-sided exercise");
                let oas = solve_callable_floored_linker_oas(&model, &bond, expected, &cfg).unwrap();
                near(oas.oas, 0., 1e-12, "exercise OAS");
                if put == call {
                    // The claim is a single payment at exercise, even at the common strike.
                    near(oas.dv_ds, -50., 1e-10, "exercise duration");
                    near(oas.d2v_ds2, 25., 1e-9, "exercise convexity");
                }
                bond.events.reverse();
            }
        }
    }
}

#[test]
fn projected_real_strikes_retain_the_cash_and_risk_of_an_indexed_payment() {
    fn marked<T: Real>(
        model: &SvJyModel,
        bond: &SvJyCallableFlooredLinker,
        grid: &SvJyAdiConfig,
        strikes: &[T],
    ) -> T {
        let mut live = bond.map_scalars(T::from_f64);
        for e in &mut live.events {
            e.strike_price = strikes[usize::from(e.is_call)];
        }
        price_callable_floored_linker_adi(&model.map_scalars(T::from_f64), &live, T::zero(), grid)
            .unwrap()
            .dirty_npv
    }

    let model = sample_sv_jy(0.2, 0.);
    let grid = SvJyAdiConfig {
        n_x: 5,
        n_y: 5,
        n_v: 5,
        steps_per_year: 1,
        ..Default::default()
    };
    let price = |bond: &SvJyCallableFlooredLinker| {
        price_callable_floored_linker_adi(&model, bond, 0., &grid)
            .unwrap()
            .dirty_npv
    };
    for (notional, k) in [(1e6, 1e-12), (100., 100.), (1e-12, 1e6)] {
        let event = |is_call| SvJyLinkerExerciseEvent {
            time: 0.5,
            is_call,
            strike_type: SvJyLinkerStrikeType::Real,
            strike_price: k,
            accrued_interest: 0.,
            discount_factor: 1.,
            forward_cpi_ratio: 1.,
        };
        let mut bond = SvJyCallableFlooredLinker {
            notional,
            maturity_time: 1.,
            maturity_discount_factor: 1.,
            maturity_forward_cpi_ratio: 1.,
            deflation_floor_ratio: 0.,
            accrued_at_valuation: 0.,
            coupons: vec![],
            events: vec![event(true), event(false)],
        };
        // At a common strike the ex-coupon payment equals an indexed coupon of size k.
        let v = price(&bond);
        bond.coupons.push(SvJyLinkerCoupon {
            payment_time: 0.5,
            accrual_fraction: 1.,
            real_coupon_rate: k / notional,
            discount_factor: 1.,
            forward_cpi_ratio: 1.,
        });
        near(price(&bond) / k, 2. * v / k, 1e-12, "indexed payment");
        bond.coupons.clear();
        let risk = solve_callable_floored_linker_oas(&model, &bond, v, &grid).unwrap();
        near(risk.oas, 0., 1e-12, "projected OAS");
        near(risk.oad, 0.5, 1e-12, "projected duration");
        near(risk.oac, 0.25, 1e-12, "projected convexity");

        if k != notional {
            // In either remote tail the in-the-money right suffices.
            bond.events.retain(|e| e.is_call == (notional > k));
            near(price(&bond) / k, v / k, 1e-12, "one-sided exercise");
        }
        let strikes = [Dual2::<2>::variable(k, 0), Dual2::variable(k, 1)];
        let val = marked(&model, &bond, &grid, &strikes);
        near(val.d1.iter().sum(), v / k, 1e-12, "indexed strike slope");
        near(
            val.d2.iter().flatten().sum::<f64>() * k,
            0.,
            1e-12,
            "indexed strike curvature",
        );
        if k == notional {
            let (_, grad) =
                TapeScope::value_and_gradient(&[k, k], |x| marked(&model, &bond, &grid, x));
            for (g, d) in grad.into_iter().zip(val.d1) {
                assert!(d > 0.);
                near(g, d, 1e-10, "independent strike risk");
            }
        }
    }
}

fn one_year_linker(notional: f64) -> (SvJyCallableFlooredLinker, SvJyAdiConfig) {
    let bond = SvJyCallableFlooredLinker {
        notional,
        maturity_time: 1.,
        maturity_discount_factor: 1.,
        maturity_forward_cpi_ratio: 1.,
        deflation_floor_ratio: 0.,
        accrued_at_valuation: 0.,
        coupons: vec![],
        events: vec![],
    };
    let grid = SvJyAdiConfig {
        n_x: 5,
        n_y: 5,
        n_v: 5,
        steps_per_year: 1,
        ..Default::default()
    };
    (bond, grid)
}

#[test]
fn linker_oas_bracketing_is_invariant_to_cash_units() {
    let model = deterministic_sv_jy();
    for notional in [100., 1e-200, 1e170] {
        let (bond, grid) = one_year_linker(notional);
        for spread in [-0.4_f64, -0.15, 0., 0.15, 0.4] {
            let price = notional * (-spread).exp();
            let r = solve_callable_floored_linker_oas(&model, &bond, price, &grid).unwrap();
            near(r.oas, spread, 1e-12, "one-year OAS");
            near(r.oad, 1., 1e-12, "duration");
            near(r.oac, 1., 1e-12, "convexity");
        }
    }
}

#[test]
fn nested_linker_oas_risk_matches_a_one_year_zero_coupon_claim() {
    type J = ql_ad::Jet1<Dual2<1>>;
    let c = J::from_f64;
    let model = deterministic_sv_jy().map_scalars(c);
    let (bond, grid) = one_year_linker(1.);
    let bond = bond.map_scalars(c);
    let q = J::variable(Dual2::variable(0.97, 0));
    let r = solve_callable_floored_linker_oas(&model, &bond, q, &grid).unwrap();
    near(r.oas.val(), -q.val().ln(), 1e-12, "one-year OAS");
    near(r.oas.dv.val, -q.val().recip(), 1e-12, "inverse duration");
    near(r.oas.dv.d1[0], q.val().powi(-2), 1e-12, "spread curvature");
    near(
        r.oas.dv.d2[0][0],
        -2. * q.val().powi(-3),
        1e-12,
        "third derivative",
    );
    near(r.dirty_npv.dv.d2[0][0], 0., 1e-12, "repriced cash");
    assert!(matches!(
        solve_callable_floored_linker_oas(&model, &bond, q, &SvJyAdiConfig { n_x: 4, ..grid }),
        Err(SvJyInflationError::InvalidGridConfig(_))
    ));
    assert!(matches!(
        solve_callable_floored_linker_oas(&model, &bond, c(4.), &grid),
        Err(SvJyInflationError::OasSolveFailed)
    ));
}

#[test]
fn linker_lsmc_preserves_discount_units_and_rejects_nonfinite_training_cash() {
    let model = deterministic_sv_jy();
    let cfg = SvJyLsmcConfig {
        train_paths: 64,
        eval_paths: 64,
        steps_per_year: 1,
        ..Default::default()
    };
    let mut linker = SvJyCallableFlooredLinker {
        notional: 100.,
        maturity_time: 1.,
        maturity_discount_factor: 1e-40,
        maturity_forward_cpi_ratio: 1.,
        deflation_floor_ratio: 0.,
        accrued_at_valuation: 0.,
        coupons: vec![],
        events: vec![SvJyLinkerExerciseEvent {
            time: 0.5,
            is_call: false,
            strike_type: SvJyLinkerStrikeType::Nominal,
            strike_price: 95.,
            accrued_interest: 0.,
            discount_factor: 1e-40,
            forward_cpi_ratio: 1.,
        }],
    };
    // The exercise and maturity discounts cancel, so the put is worthless.
    let v = price_callable_floored_linker_lsmc(&model, &linker, 0., cfg).unwrap();
    near(v.npv / 1e-40, 100., 1e-11, "continuation in exercise units");
    let mut conflicting = linker.clone();
    conflicting.events.push(SvJyLinkerExerciseEvent {
        is_call: true,
        strike_price: 250.,
        discount_factor: 0.5,
        ..linker.events[0]
    });
    assert!(matches!(
        conflicting.validate(),
        Err(SvJyInflationError::InvalidParameters(_))
    ));
    // Overflow in every training path used to leave a zero continuation estimate.
    linker.notional = f64::MAX;
    linker.maturity_forward_cpi_ratio = 2.;
    linker.maturity_discount_factor = 1.;
    linker.events[0].discount_factor = 1.;
    assert!(matches!(
        price_callable_floored_linker_lsmc(&model, &linker, 0., cfg),
        Err(SvJyInflationError::NumericalFailure(_))
    ));
}

#[test]
fn zero_coupon_lpi_retains_npv_when_the_annual_rate_is_unrepresentable() {
    let model = deterministic_sv_jy();
    let cfg = SvJyMcConfig {
        num_paths: 4,
        steps_per_year: 1,
        ..Default::default()
    };
    for (period, growth) in [(0.001, -0.05), (0.00001, 0.05), (1., -1. + 1e-15)] {
        let mut trade = SvJyLpiSwapSpec {
            notional: 100.,
            fixed_rate: 0.,
            kind: SvJyLpiSwapKind::ZeroCoupon,
            pay_fixed: true,
            period_times: vec![period],
            nominal_discounts: vec![1.],
            forward_cpi_ratios: vec![1.01],
            floor_rate: Some(growth),
            cap_rate: Some(growth),
        };
        let value = price_lpi_swap_mc(&model, &trade, cfg).unwrap();
        near(value.npv, 100. * growth, 1e-13, "single reset");
        if period == 1. {
            trade.fixed_rate = value.fair_fixed_rate.unwrap();
            let at_par = price_lpi_swap_mc(&model, &trade, cfg).unwrap();
            near(at_par.npv, 0., 1e-13, "representable near -1");
        } else {
            assert_eq!(value.fair_fixed_rate, None);
        }
    }
}

#[test]
fn periodic_lpi_fair_rate_recovers_high_annualized_short_period_growth() {
    let m = sample_sv_jy(0.5, -0.4);
    let spec = SvJyLpiSwapSpec {
        notional: 100.,
        fixed_rate: 0.,
        kind: SvJyLpiSwapKind::PeriodicCompounded,
        pay_fixed: true,
        period_times: vec![0.01, 0.02],
        nominal_discounts: vec![0.999, 0.998],
        forward_cpi_ratios: vec![1.01, 1.02],
        floor_rate: Some(0.05),
        cap_rate: Some(0.05),
    };
    let cfg = SvJyMcConfig {
        num_paths: 4,
        steps_per_year: 1,
        ..Default::default()
    };
    for (period, scale) in [(0.01, 1.), (0.01, 1e-40), (0.001, 1.), (0.0001, 1.)] {
        let mut trade = spec.clone();
        trade.period_times = vec![period, 2. * period];
        trade
            .nominal_discounts
            .iter_mut()
            .for_each(|df| *df *= scale);
        let value = price_lpi_swap_mc(&m, &trade, cfg).unwrap();
        trade.fixed_rate = value.fair_fixed_rate.unwrap();
        let expected = 1.05_f64.powf(1. / period) - 1.;
        near(
            trade.fixed_rate / expected,
            1.,
            1e-12,
            "annualized index growth",
        );
        let at_par = price_lpi_swap_mc(&m, &trade, cfg).unwrap();
        near(at_par.npv / scale, 0., 1e-13, "fair rate repricing");
    }
}

#[test]
fn svjy_checks_dates_before_intrinsic_and_validates_discounted_cash() {
    let m = sample_sv_jy(0.5, -0.4);
    let cfg = SvJyFourierConfig::default();
    for (start, end, pay) in [
        (2., 1., 1.),
        (-1., -1., 0.),
        (0., 0., f64::NAN),
        (1., 1., 0.5),
    ] {
        assert!(matches!(
            m.adjusted_forward_ratio(start, end, pay, 1., cfg.riccati),
            Err(SvJyInflationError::InvalidDates)
        ));
        assert!(matches!(
            m.price_yoy_optionlet(100., 1., 0.96, start, end, pay, 1.02, 0.01, true, cfg),
            Err(SvJyInflationError::InvalidDates)
        ));
    }
    let same_day = m
        .price_zc_cpi_option(100., 1., 0., 0., 1.25, 1., true, cfg)
        .unwrap();
    assert_eq!(same_day.npv, 25.);
    for result in [
        m.price_zc_cpi_option(f64::MAX, 2., 0., 0., 1.25, 1., true, cfg),
        m.price_yoy_optionlet(f64::MAX, 0.5, 2., 0., 0., 0., 1.5, 0., true, cfg),
        m.price_european_zciis_swaption(f64::MAX, 2., 0., 1., 1.25, 1., true, cfg),
    ] {
        assert_eq!(result.unwrap().npv, 0.5 * f64::MAX);
    }
    for result in [
        m.price_zc_cpi_option(f64::MAX, 1., 0., 0., 3., 1., true, cfg),
        m.price_yoy_optionlet(f64::MAX, 1., 1., 0., 0., 0., 3., 0., true, cfg),
        m.price_european_zciis_swaption(f64::MAX, 1., 0., 1., 3., 1., true, cfg),
    ] {
        assert!(matches!(
            result,
            Err(SvJyInflationError::NumericalFailure(_))
        ));
    }
}

#[test]
fn excessive_svjy_time_grids_fail_before_expansion() {
    let m = sample_sv_jy(0.5, -0.4);
    let swaption = SvJyBermudanZciisSwaption {
        notional: 100.,
        strike_ratio: 1.01,
        exercise_times: vec![1.],
        maturity_time: 2.,
        discount_factor_tm: 0.96,
        forward_cpi_ratio_tm: 1.02,
        is_payer: true,
    };
    let adi = SvJyAdiConfig {
        rannacher_steps: usize::MAX,
        ..SvJyAdiConfig::default_2d()
    };
    assert!(matches!(
        price_bermudan_zciis_swaption_adi(&m, &swaption, &adi),
        Err(SvJyInflationError::InvalidGridConfig(_))
    ));
    let lsmc = SvJyLsmcConfig {
        train_paths: 2_000_000,
        ..Default::default()
    };
    let bermudan = SvJyBermudanZciisSwaption {
        exercise_times: vec![0.25, 0.5, 0.75, 1.],
        ..swaption
    };
    assert!(matches!(
        price_bermudan_zciis_swaption_lsmc(&m, &bermudan, &[1.; 4], &[1.; 4], lsmc),
        Err(SvJyInflationError::InvalidGridConfig(_))
    ));
    // At 64 paths the regression grid fits, but the triangular convexity table alone exceeds 256 MiB.
    let periods = 6_000;
    let dense = SvJyBermudanYyiisSwaption {
        notional: 100.,
        fixed_rate: 0.02,
        is_payer: true,
        period_times: (1..=periods + 1)
            .map(|k| k as f64 / periods as f64)
            .collect(),
        exercise_period_indices: (0..periods).collect(),
        nominal_discounts: vec![1.; periods + 1],
        forward_cpi_ratios: vec![1.; periods + 1],
    };
    let small = SvJyLsmcConfig {
        train_paths: 64,
        ..Default::default()
    };
    assert!(matches!(
        price_bermudan_yyiis_swaption_lsmc(&m, &dense, small),
        Err(SvJyInflationError::InvalidGridConfig(_))
    ));
    assert!(matches!(
        price_bermudan_yyiis_swaption_adi(&m, &dense, &SvJyAdiConfig::default()),
        Err(SvJyInflationError::InvalidGridConfig(_))
    ));
    let ode = SvJyRiccatiConfig {
        min_steps_per_segment: usize::MAX,
        ..Default::default()
    };
    assert!(matches!(
        m.zciis_swaption_characteristic_function(1., 2., SvJyComplex::one(), ode),
        Err(SvJyInflationError::InvalidGridConfig(_))
    ));
    assert!(matches!(
        price_european_ratio_option_mc(
            &m,
            1.,
            0.,
            1.,
            f64::MAX,
            1.,
            1.,
            1.,
            true,
            SvJyMcConfig::default(),
        ),
        Err(SvJyInflationError::InvalidGridConfig(_))
    ));
}

#[test]
fn mc_rejects_missing_qe_moments_and_rolls_back() {
    let (_, gradient) = TapeScope::value_and_gradient(&[4.2], |vars| {
        let sigma_i = vars[0];
        let cfg = SvJyMcConfig {
            num_paths: 2,
            steps_per_year: 1,
            ..Default::default()
        };
        // m = 1, Var(V') = xi^2. The quadratic branch requires 2*a*A < 1,
        // and the exponential branch A < beta, where A = sigma_i * rho_iv / xi.
        for xi in [1., 2.] {
            let mut p = sample_sv_jy(xi, 0.5)
                .params()
                .map_scalars(TapeVar::from_f64);
            p.kappa_v = TapeVar::zero();
            p.sigma_i = SvJyFactorVol::constant(sigma_i);
            let m = SvJyModel::new(p).unwrap();
            let one = TapeVar::one();
            let before = TapeScope::with_active(|t| t.ops.len());
            let result =
                price_european_ratio_option_mc(&m, one, 0., 1., 1., one, one, one, true, cfg);
            assert!(matches!(
                result,
                Err(SvJyInflationError::NumericalFailure(_))
            ));
            assert_eq!(TapeScope::with_active(|t| t.ops.len()), before);
        }
        sigma_i * sigma_i
    });
    assert_eq!(gradient[0], 8.4);
}

fn build_dated_fixture(
    as_of: Date,
) -> (
    MonthlyCpiIndex,
    MonthlyCpiHistory,
    MonthlyZeroCurve<f64>,
    DatedMultiplicativeSeasonality,
    FlatForwardCurve<f64>,
    DayCounter,
    SwapValuationDates,
) {
    let idx = MonthlyCpiIndex::eu_hicpxt();
    let dc = DayCounter::Act365Fixed;
    let base_m = cpi_month_offset(as_of, -3).unwrap();
    let avail_m = idx.availability_month(as_of).unwrap();
    let mut rows = Vec::new();
    let mut base_cpi = 100.0;
    for k in -36..=0 {
        let m = cpi_month_offset(avail_m, k).unwrap();
        let lvl = 100.0 * (1.023_f64).powf((k + 36) as f64 / 12.0);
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
    let rates = vec![0.022, 0.0235, 0.025, 0.0265, 0.027];
    let terms = MonthlyZeroTerms {
        reference_date: as_of,
        base_month: base_m,
        base_cpi,
        clock: dc.clone(),
        seasonality: None,
        extrapolation: MonthlyZeroExtrapolation::Flat,
    };
    let zero_curve = MonthlyZeroCurve::new(terms, pillars, rates).unwrap();
    let seasonality = DatedMultiplicativeSeasonality::from_unnormalized(
        d(2020, 1, 1),
        [
            0.996, 1.001, 1.006, 1.004, 1.002, 1.000, 0.995, 0.997, 1.001, 1.003, 1.000, 0.995,
        ],
    )
    .unwrap();
    let discount = FlatForwardCurve::new(as_of, 0.035);
    let dates = SwapValuationDates::at(as_of);
    (idx, history, zero_curve, seasonality, discount, dc, dates)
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

// ============================================================================
// Exact Martingale Identity + 6-State Smooth-QE Bond Conservation
// ============================================================================

#[test]
fn test_1_exact_martingale_identity_and_mc_bond_conservation() {
    let model = sample_sv_jy(0.65_f64, -0.55_f64);
    let riccati = SvJyRiccatiConfig::default();
    let i0 = 112.5_f64;

    // 1a. Exact martingale identity phi_{0,T}^T(-i) == I_fwd(0,T) / I_0 (< 1e-13).
    for &t in &[0.5, 1.0, 2.5, 5.0, 10.0] {
        let i_fwd = i0 * (0.024 * t).exp();
        let fwd_ratio = i_fwd / i0;
        let phi_neg_i = model
            .characteristic_function(
                0.0,
                t,
                t,
                fwd_ratio,
                SvJyComplex::from_f64(0.0, -1.0),
                riccati,
            )
            .unwrap();
        near(phi_neg_i.re, fwd_ratio, 1e-13, &format!("phi(-i) re T={t}"));
        near(phi_neg_i.im, 0.0, 1e-13, &format!("phi(-i) im T={t}"));

        // Normalization phi(0) == 1.
        let phi_0 = model
            .characteristic_function(0.0, t, t, fwd_ratio, SvJyComplex::zero(), riccati)
            .unwrap();
        near(phi_0.re, 1.0, 1e-14, &format!("phi(0) re T={t}"));
        near(phi_0.im, 0.0, 1e-14, &format!("phi(0) im T={t}"));
    }

    // 1b. Exact European ZCIIS swaption martingale identity for T_e < T_m and kappa = 0 limit.
    let mut p0 = model.params().clone();
    p0.kappa_n = 0.0;
    p0.kappa_r = 0.0;
    let model_k0 = SvJyModel::new(p0).unwrap();
    for m in [&model, &model_k0] {
        let swpt_cf = m
            .zciis_swaption_characteristic_function(
                2.0,
                7.0,
                SvJyComplex::from_f64(0.0, -1.0),
                riccati,
            )
            .unwrap();
        near(swpt_cf.transform.re, 1.0, 1e-13, "swaption martingale re");
        near(swpt_cf.transform.im, 0.0, 1e-13, "swaption martingale im");
    }

    // 1c. Exact 6-state Smooth-QE MC discounted nominal & real bond conservation (< 2 SE).
    let (r_nom, r_real) = (0.038, 0.014);
    let (t_obs, t_bond) = (2.0, 5.0);
    let (p0_obs, r_fwd_obs) = flat_curve_factors(r_nom, r_real, t_obs);
    let (p0_bond, r_fwd_bond) = flat_curve_factors(r_nom, r_real, t_bond);
    let rep = verify_mc_bond_conservation(
        &model,
        t_obs,
        t_bond,
        p0_obs,
        p0_bond,
        i0,
        i0 * r_fwd_obs,
        i0 * r_fwd_bond,
        SvJyMcConfig {
            num_paths: 24_000,
            steps_per_year: 24,
            seed: 2026_0001,
            antithetic: true,
        },
    )
    .unwrap();

    let nom_err = (rep.mc_discounted_nominal_bond - rep.exact_nominal_bond).abs();
    let real_err = (rep.mc_discounted_real_bond_cpi - rep.exact_real_bond_cpi).abs();
    assert!(
        nom_err < 2.0 * rep.nominal_std_error + 1e-5,
        "Nominal bond conservation failed: err={nom_err:.3e}, 2*SE={:.3e}",
        2.0 * rep.nominal_std_error
    );
    assert!(
        real_err < 2.0 * rep.real_std_error + 1e-3,
        "Real bond conservation failed: err={real_err:.3e}, 2*SE={:.3e}",
        2.0 * rep.real_std_error
    );
}

// ============================================================================
// Exact 3F Gaussian JY Limit (xi_v -> 0, v0 = theta_v = 1)
// Matching DatedJy3fModel Across ZCIIS, YoY, DatedFlooredInflationBond & DatedLpiSwap
// ============================================================================

#[test]
fn test_2_gaussian_jy_limit_matches_dated_jy3f_across_all_products() {
    let as_of = d(2025, 4, 15);
    let (idx, history, zero_curve, seasonality, discount, dc, dates) = build_dated_fixture(as_of);
    let market = Jy3fMarket {
        as_of,
        zero_curve: &zero_curve,
        seasonality: Some(&seasonality),
        discount: &discount,
        discount_clock: &dc,
        dates,
    };

    let jy_params = Jy3fParams {
        reference_date: as_of,
        clock: dc.clone(),
        a_nom: 0.045,
        a_real: 0.060,
        sigma_nom: Jy3fFactorVol::piecewise(vec![d(2027, 4, 15)], vec![0.008, 0.0095]),
        sigma_real: Jy3fFactorVol::piecewise(vec![d(2028, 4, 15)], vec![0.0055, 0.0068]),
        sigma_cpi: Jy3fFactorVol::piecewise(
            vec![d(2026, 10, 15), d(2028, 10, 15)],
            vec![0.019, 0.025, 0.022],
        ),
        rho_nom_real: 0.55,
        rho_nom_cpi: -0.22,
        rho_real_cpi: 0.28,
    };
    let jy_model = DatedJy3fModel::new(jy_params.clone()).unwrap();
    let jy_engine = AnalyticJy3fEngine::new(&jy_model);

    // Test both exact xi_v = 0.0 AND removable singularity limit xi_v = 1e-8!
    let sv_exact = SvJyModel::new(
        SvJyParams::from_jy3f(&jy_params, 1.1, 1.0, 0.0, 1.0, -0.1, -0.05, -0.45).unwrap(),
    )
    .unwrap();
    let sv_tiny = SvJyModel::new(
        SvJyParams::from_jy3f(&jy_params, 1.1, 1.0, 1e-8, 1.0, -0.1, -0.05, -0.45).unwrap(),
    )
    .unwrap();
    let riccati = SvJyRiccatiConfig::default();
    let cos_cfg = SvJyFourierConfig::cos(256, 12.0);
    let lewis_cfg = SvJyFourierConfig::lewis(32);

    // 2a. YoY convexity & variance parity on continuous times.
    for &(t1, t2, t_pay) in &[(0.0, 3.0, 3.25), (1.0, 2.0, 2.0), (2.0, 3.5, 4.0)] {
        let jy_mom = jy_model
            .forward_ratio_moments(t1, t2, t_pay, 100.0, 104.5)
            .unwrap();
        let sv_adj_0 = sv_exact
            .adjusted_forward_ratio(t1, t2, t_pay, 1.045, riccati)
            .unwrap();
        let sv_adj_tiny = sv_tiny
            .adjusted_forward_ratio(t1, t2, t_pay, 1.045, riccati)
            .unwrap();
        near(
            sv_adj_0,
            jy_mom.adjusted_forward_ratio,
            1e-11,
            "YoY convexity xi=0",
        );
        near(
            sv_adj_tiny,
            jy_mom.adjusted_forward_ratio,
            1e-10,
            "YoY convexity xi=1e-8",
        );
    }

    // 2b. DatedZciis parity (with seasonality and payment lag).
    let zciis = DatedZciis::resolve(
        idx.clone(),
        DatedZciisTerms {
            side: ZciisSide::PayFixed,
            notional: 1_000_000.0,
            start: as_of,
            maturity: d(2030, 4, 15),
            fixed_payment: d(2030, 4, 15),
            inflation_payment: d(2030, 5, 15), // 1M extra payment lag
            day_counter: dc.clone(),
            observation_lag_months: 3,
            interpolation: CpiInterpolation::Flat,
        },
    )
    .unwrap();
    let jy_zciis = jy_engine
        .price_zciis(&zciis, d(2030, 5, 15), &history, &market, 0.025)
        .unwrap();
    let sv_zciis = sv_exact
        .price_dated_zciis(&zciis, &history, &market, 0.025, riccati)
        .unwrap();
    near(sv_zciis.npv, jy_zciis.npv, 1e-6, "DatedZciis NPV parity");

    // 2c. DatedYoyCapFloor parity (both COS and Lewis!).
    let cal = Arc::new(BitsetCalendar::weekends_only());
    let yoy_sched = build_sched(as_of, d(2029, 4, 15), Period::Years(1), &cal, Unadjusted);
    let yoy_index = YoySwapIndex::Ratio(idx.clone());
    let yoy_cap = DatedYoyCapFloor::from_schedule(
        &yoy_sched,
        DatedYoyCapFloorTerms {
            index: yoy_index,
            notional: 1_000_000.0,
            yoy_tenor: Period::Years(1),
            yoy_clock: dc.clone(),
            yoy_payment: SwapPayment {
                calendar: cal.as_ref(),
                convention: ModifiedFollowing,
                lag_business_days: 0,
            },
            observation_lag_months: 3,
            interpolation: CpiInterpolation::Flat,
            gearing: 1.0,
            spread: 0.0,
            strikes: DatedYoyStrike::Collar {
                cap: 0.04,
                floor: 0.005,
            },
        },
    )
    .unwrap();
    let jy_yoy = jy_engine
        .price_yoy_capfloor(&yoy_cap, YoyHistory::Ratio(&history), &market)
        .unwrap();
    let sv_yoy_cos = sv_exact
        .price_dated_yoy_capfloor(&yoy_cap, YoyHistory::Ratio(&history), &market, cos_cfg)
        .unwrap();
    let sv_yoy_lewis = sv_tiny
        .price_dated_yoy_capfloor(&yoy_cap, YoyHistory::Ratio(&history), &market, lewis_cfg)
        .unwrap();
    near(
        sv_yoy_cos.npv,
        jy_yoy.npv,
        1e-4,
        "DatedYoyCapFloor COS parity",
    );
    near(
        sv_yoy_lewis.npv,
        jy_yoy.npv,
        1e-4,
        "DatedYoyCapFloor Lewis xi=1e-8 parity",
    );

    // 2d. DatedFlooredInflationBond (TIPS / OATi) parity.
    let bond_sched = build_sched(as_of, d(2030, 4, 15), Period::Years(1), &cal, Unadjusted);
    let floored_bond = DatedFlooredInflationBond::from_schedule(
        &bond_sched,
        ql_inflation::DatedCpiLegTerms {
            index: idx.clone(),
            tenor: Period::Years(1),
            day_counter: dc.clone(),
            payment: SwapPayment {
                calendar: cal.as_ref(),
                convention: ModifiedFollowing,
                lag_business_days: 0,
            },
            ex_coupon: None,
            observation_lag_months: 3,
            interpolation: CpiInterpolation::Flat,
            base: CpiCouponBase::ContractBaseDate(as_of),
            notionals: vec![1_000_000.0],
            real_rates: vec![0.0125],
            gearings: vec![1.0],
            spreads: vec![0.0],
            caps: vec![None],
            floors: vec![None],
            strike_mode: ql_inflation::CpiCouponStrikeMode::IndexRatio,
            redemption: CpiLegRedemption::Full,
        },
        1.0,
    )
    .unwrap();
    let jy_bond = jy_engine
        .price_floored_inflation_bond(&floored_bond, &history, &market)
        .unwrap();
    let sv_bond = sv_exact
        .price_dated_floored_inflation_bond(&floored_bond, &history, &market, cos_cfg)
        .unwrap();
    near(
        sv_bond.vanilla_bond_npv,
        jy_bond.vanilla_bond_npv,
        1e-5,
        "Floored bond vanilla parity",
    );
    near(
        sv_bond.deflation_floor_npv,
        jy_bond.deflation_floor_npv,
        1e-4,
        "Floored bond deflation floor parity",
    );
    near(
        sv_bond.floored_bond_npv,
        jy_bond.floored_bond_npv,
        1e-4,
        "Floored bond total parity",
    );

    // 2e. DatedLpiSwap (ZeroCoupon & PeriodicCompounded) MC parity vs DatedJy3fModel MC.
    let lpi_sched = build_sched(as_of, d(2029, 4, 15), Period::Years(1), &cal, Unadjusted);
    for kind in [
        DatedLpiSwapKind::ZeroCoupon,
        DatedLpiSwapKind::PeriodicCompounded,
    ] {
        let lpi = DatedLpiSwap::from_schedule(
            &lpi_sched,
            DatedLpiSwapTerms {
                index: idx.clone(),
                side: InflationSwapSide::PayFixed,
                kind,
                notional: 1_000_000.0,
                tenor: Period::Years(1),
                day_counter: dc.clone(),
                lpi_payment: SwapPayment {
                    calendar: cal.as_ref(),
                    convention: ModifiedFollowing,
                    lag_business_days: 0,
                },
                fixed_payment: SwapPayment {
                    calendar: cal.as_ref(),
                    convention: ModifiedFollowing,
                    lag_business_days: 0,
                },
                observation_lag_months: 3,
                interpolation: CpiInterpolation::Flat,
                floor_rate: 0.0,
                cap_rate: 0.05,
            },
        )
        .unwrap();
        let jy_mc = jy_engine
            .price_lpi_swap_mc(
                &lpi,
                &history,
                &market,
                0.023,
                Jy3fMcConfig {
                    num_paths: 16_384,
                    seed: 777,
                    antithetic: true,
                },
            )
            .unwrap();
        let sv_mc = price_dated_lpi_swap_mc(
            &sv_exact,
            &lpi,
            &history,
            &market,
            0.023,
            SvJyMcConfig {
                num_paths: 16_384,
                steps_per_year: 24,
                seed: 888,
                antithetic: true,
            },
        )
        .unwrap();
        let comb_se = (jy_mc.npv_std_error.powi(2) + sv_mc.npv_std_error.powi(2)).sqrt();
        let diff = (sv_mc.value.npv - jy_mc.value.npv).abs();
        assert!(
            diff <= 3.0 * comb_se + 50.0,
            "DatedLpiSwap {kind:?} MC mismatch: sv={:.2} jy={:.2} diff={diff:.2} 3*SE={:.2}",
            sv_mc.value.npv,
            jy_mc.value.npv,
            3.0 * comb_se
        );
    }
}

// ============================================================================
// Put-Call Parity (< 1e-12), Negative rho_IV Deflation-Floor Skew,
// LPI Collar Monotonicity & (-inf, +inf) Uncollared Limit
// ============================================================================

#[test]
fn test_3_put_call_parity_deflation_skew_and_lpi_collar_properties() {
    let m_neg = sample_sv_jy(0.80_f64, -0.70_f64);
    let m_zero = sample_sv_jy(0.80_f64, 0.0_f64);
    let m_pos = sample_sv_jy(0.80_f64, 0.50_f64);
    let cos_cfg = SvJyFourierConfig::cos(256, 12.0);
    let lewis_cfg = SvJyFourierConfig::lewis(32);

    // 3a. Exact put-call parity (< 1e-12) across COS & Lewis for ZC CPI, YoY, and European ZCIIS swaption.
    let (df, fwd) = flat_curve_factors(0.035, 0.012, 5.0);
    for cfg in [cos_cfg, lewis_cfg] {
        for &k_ratio in &[0.95, 1.0, fwd, 1.25] {
            let call = m_neg
                .price_zc_cpi_option(1.0, df, 5.0, 5.25, fwd, k_ratio, true, cfg)
                .unwrap();
            let put = m_neg
                .price_zc_cpi_option(1.0, df, 5.0, 5.25, fwd, k_ratio, false, cfg)
                .unwrap();
            let parity = df * (call.adjusted_forward_ratio - k_ratio);
            near(call.npv - put.npv, parity, 1e-12, "ZC CPI put-call parity");
        }
        // YoY caplet/floorlet put-call parity.
        let yoy_call = m_neg
            .price_yoy_optionlet(1.0, 1.0, df, 3.0, 4.0, 4.25, 1.024, 0.02, true, cfg)
            .unwrap();
        let yoy_put = m_neg
            .price_yoy_optionlet(1.0, 1.0, df, 3.0, 4.0, 4.25, 1.024, 0.02, false, cfg)
            .unwrap();
        let yoy_parity = df * (yoy_call.adjusted_forward_ratio - 1.02);
        near(
            yoy_call.npv - yoy_put.npv,
            yoy_parity,
            1e-12,
            "YoY put-call parity",
        );

        // European ZCIIS swaption put-call parity (T_e = 2Y < T_m = 5Y).
        let sw_p = m_neg
            .price_european_zciis_swaption(1.0, df, 2.0, 5.0, fwd, 1.12, true, cfg)
            .unwrap();
        let sw_r = m_neg
            .price_european_zciis_swaption(1.0, df, 2.0, 5.0, fwd, 1.12, false, cfg)
            .unwrap();
        near(
            sw_p.npv - sw_r.npv,
            df * (fwd - 1.12),
            1e-12,
            "ZCIIS swaption put-call parity",
        );
    }

    // 3b. Negative rho_IV strictly steepens TIPS/OATi 0% deflation floor value (left-tail skew)!
    let fl_neg = m_neg
        .price_deflation_floor(100.0, df, 5.0, 5.0, fwd, 1.0, cos_cfg)
        .unwrap()
        .npv;
    let fl_zero = m_zero
        .price_deflation_floor(100.0, df, 5.0, 5.0, fwd, 1.0, cos_cfg)
        .unwrap()
        .npv;
    let fl_pos = m_pos
        .price_deflation_floor(100.0, df, 5.0, 5.0, fwd, 1.0, cos_cfg)
        .unwrap()
        .npv;
    assert!(
        fl_neg > fl_zero && fl_zero > fl_pos && fl_pos > 0.0,
        "Expected negative rho_IV deflation-floor skew: neg={fl_neg:.6} > zero={fl_zero:.6} > pos={fl_pos:.6}"
    );

    // 3c. LPI collar monotonicity + tight-collar deterministic limit + (-inf, +inf) uncollared ZCIIS limit.
    let periods = vec![1.0, 2.0, 3.0, 4.0, 5.0];
    let (dfs, fwds): (Vec<f64>, Vec<f64>) = periods
        .iter()
        .map(|&t| flat_curve_factors(0.036, 0.013, t))
        .unzip();
    let mc_cfg = SvJyMcConfig {
        num_paths: 16_384,
        steps_per_year: 24,
        seed: 2026_0303,
        antithetic: true,
    };
    let make_lpi = |kind, floor_rate, cap_rate| SvJyLpiSwapSpec {
        notional: 100.0,
        fixed_rate: 0.023,
        kind,
        pay_fixed: true,
        period_times: periods.clone(),
        nominal_discounts: dfs.clone(),
        forward_cpi_ratios: fwds.clone(),
        floor_rate,
        cap_rate,
    };

    for kind in [
        SvJyLpiSwapKind::ZeroCoupon,
        SvJyLpiSwapKind::PeriodicCompounded,
    ] {
        let low_floor =
            price_lpi_swap_mc(&m_neg, &make_lpi(kind, Some(0.0), Some(0.05)), mc_cfg).unwrap();
        let high_floor =
            price_lpi_swap_mc(&m_neg, &make_lpi(kind, Some(0.015), Some(0.05)), mc_cfg).unwrap();
        let low_cap =
            price_lpi_swap_mc(&m_neg, &make_lpi(kind, Some(0.0), Some(0.03)), mc_cfg).unwrap();
        assert!(
            high_floor.lpi_leg_npv > low_floor.lpi_leg_npv,
            "{kind:?}: higher floor must raise LPI leg ({:.4} vs {:.4})",
            high_floor.lpi_leg_npv,
            low_floor.lpi_leg_npv
        );
        assert!(
            low_cap.lpi_leg_npv < low_floor.lpi_leg_npv,
            "{kind:?}: lower cap must lower LPI leg ({:.4} vs {:.4})",
            low_cap.lpi_leg_npv,
            low_floor.lpi_leg_npv
        );
        // Tight collar f = c = 0.025 collapses deterministically to (1.025)^T.
        let tight =
            price_lpi_swap_mc(&m_neg, &make_lpi(kind, Some(0.025), Some(0.025)), mc_cfg).unwrap();
        near(
            tight.fair_fixed_rate.unwrap(),
            0.025,
            1e-12,
            "tight LPI collar fair rate",
        );
        assert!(
            tight.npv_std_error < 1e-12,
            "tight collar must have zero MC variance"
        );
    }

    // (-inf, +inf) uncollared ZeroCoupon LPI limit matches exact ZCIIS PV!
    let uncollared = price_lpi_swap_mc(
        &m_neg,
        &make_lpi(SvJyLpiSwapKind::ZeroCoupon, None, None),
        SvJyMcConfig {
            num_paths: 65_536,
            steps_per_year: 24,
            seed: 2026_0304,
            antithetic: true,
        },
    )
    .unwrap();
    let exact_zciis_lpi_leg = 100.0 * dfs[4] * (fwds[4] - 1.0);
    let err = (uncollared.lpi_leg_npv - exact_zciis_lpi_leg).abs();
    assert!(
        err <= 2.5 * uncollared.npv_std_error + 1e-3,
        "Uncollared LPI mismatch vs ZCIIS: got {:.5} exact {:.5} err={err:.5} SE={:.5}",
        uncollared.lpi_leg_npv,
        exact_zciis_lpi_leg,
        uncollared.npv_std_error
    );
}

// ============================================================================
// Cross-Solver Parity (COS == Lewis == 6-State QE-MC;
// Single-Date Bermudan ADI == European ZCIIS; Callable <= Bullet <= Putable;
// HV-ADI vs 2-Pass Out-of-Sample LSMC)
// ============================================================================

#[test]
fn test_4a_cross_solver_parity_fourier_adi_mc_lsmc_and_linker_bounds() {
    let model = sample_sv_jy(0.60_f64, -0.50_f64);
    let cos_cfg = SvJyFourierConfig::cos(256, 12.0);
    let lewis_cfg = SvJyFourierConfig::lewis(32);
    let mc_cfg = SvJyMcConfig {
        num_paths: 32_768,
        steps_per_year: 24,
        seed: 2026_0401,
        antithetic: true,
    };

    // 1. Riccati-COS == Riccati-Lewis (< 1e-10) == 6-state Smooth-QE MC (< 2.5 SE).
    let (df3, fwd3) = flat_curve_factors(0.035, 0.012, 3.0);
    let zc_cos = model
        .price_zc_cpi_option(100.0, df3, 3.0, 3.0, fwd3, 1.04, true, cos_cfg)
        .unwrap();
    let zc_lewis = model
        .price_zc_cpi_option(100.0, df3, 3.0, 3.0, fwd3, 1.04, true, lewis_cfg)
        .unwrap();
    let zc_mc =
        price_european_ratio_option_mc(&model, 100.0, 0.0, 3.0, 3.0, df3, fwd3, 1.04, true, mc_cfg)
            .unwrap();
    near(zc_cos.npv, zc_lewis.npv, 1e-10, "ZC CPI COS vs Lewis");
    assert!(
        (zc_mc.npv - zc_cos.npv).abs() <= 2.5 * zc_mc.std_error + 1e-3,
        "ZC CPI MC vs COS: mc={:.6} cos={:.6} se={:.6}",
        zc_mc.npv,
        zc_cos.npv,
        zc_mc.std_error
    );

    let yoy_cos = model
        .price_yoy_optionlet(100.0, 1.0, df3, 2.0, 3.0, 3.0, 1.023, 0.02, false, cos_cfg)
        .unwrap();
    let yoy_lewis = model
        .price_yoy_optionlet(
            100.0, 1.0, df3, 2.0, 3.0, 3.0, 1.023, 0.02, false, lewis_cfg,
        )
        .unwrap();
    let yoy_mc = price_european_ratio_option_mc(
        &model, 100.0, 2.0, 3.0, 3.0, df3, 1.023, 1.02, false, mc_cfg,
    )
    .unwrap();
    near(yoy_cos.npv, yoy_lewis.npv, 1e-10, "YoY COS vs Lewis");
    assert!(
        (yoy_mc.npv - yoy_cos.npv).abs() <= 2.5 * yoy_mc.std_error + 1e-3,
        "YoY MC vs COS: mc={:.6} cos={:.6} se={:.6}",
        yoy_mc.npv,
        yoy_cos.npv,
        yoy_mc.std_error
    );

    // 2. Single-date Bermudan ZCIIS 2D HV-ADI == exact Riccati-COS / Lewis European ZCIIS swaption.
    let (df5, fwd5) = flat_curve_factors(0.035, 0.012, 5.0);
    let strike_r = 1.12;
    let eur_cos = model
        .price_european_zciis_swaption(100.0, df5, 2.0, 5.0, fwd5, strike_r, true, cos_cfg)
        .unwrap()
        .npv;
    let eur_lewis = model
        .price_european_zciis_swaption(100.0, df5, 2.0, 5.0, fwd5, strike_r, true, lewis_cfg)
        .unwrap()
        .npv;
    near(eur_cos, eur_lewis, 1e-10, "European ZCIIS COS vs Lewis");

    let adi_2d = SvJyAdiConfig {
        n_y: 81,
        n_v: 31,
        steps_per_year: 24,
        ..SvJyAdiConfig::default_2d()
    };
    let single_berm = SvJyBermudanZciisSwaption {
        notional: 100.0,
        strike_ratio: strike_r,
        exercise_times: vec![2.0],
        maturity_time: 5.0,
        discount_factor_tm: df5,
        forward_cpi_ratio_tm: fwd5,
        is_payer: true,
    };
    let single_adi = price_bermudan_zciis_swaption_adi(&model, &single_berm, &adi_2d).unwrap();
    near(
        single_adi,
        eur_cos,
        1.5e-2,
        "Single-date Bermudan ZCIIS ADI vs European COS",
    );

    // Multi-date Bermudan ZCIIS: ADI >= European AND ADI == 2-pass LSMC!
    let multi_berm = SvJyBermudanZciisSwaption {
        exercise_times: vec![1.0, 2.0, 3.0, 4.0],
        ..single_berm
    };
    let multi_adi = price_bermudan_zciis_swaption_adi(&model, &multi_berm, &adi_2d).unwrap();
    let eur_4y = model
        .price_european_zciis_swaption(100.0, df5, 4.0, 5.0, fwd5, strike_r, true, cos_cfg)
        .unwrap()
        .npv;
    assert!(
        multi_adi >= eur_4y - 1e-2,
        "Bermudan ZCIIS ({multi_adi:.5}) must dominate 4Y European ({eur_4y:.5})"
    );
    let (dfs_ex, fwds_ex): (Vec<f64>, Vec<f64>) = multi_berm
        .exercise_times
        .iter()
        .map(|&t| flat_curve_factors(0.035, 0.012, t))
        .unzip();
    let multi_lsmc = price_bermudan_zciis_swaption_lsmc(
        &model,
        &multi_berm,
        &dfs_ex,
        &fwds_ex,
        SvJyLsmcConfig {
            train_paths: 8_192,
            eval_paths: 16_384,
            steps_per_year: 24,
            seed: 2026_0402,
            antithetic: true,
        },
    )
    .unwrap();
    assert!(
        (multi_lsmc.npv - multi_adi).abs() <= 3.0 * multi_lsmc.std_error + 0.05,
        "Bermudan ZCIIS ADI ({multi_adi:.4}) vs LSMC ({:.4} +/- {:.4})",
        multi_lsmc.npv,
        multi_lsmc.std_error
    );

    // 3. Bermudan YYIIS Swaption: 3D HV-ADI vs 2-pass out-of-sample LSMC.
    let yyiis_times = vec![0.0, 1.0, 2.0, 3.0, 4.0];
    let (yy_dfs, yy_fwds): (Vec<f64>, Vec<f64>) = yyiis_times
        .iter()
        .map(|&t| flat_curve_factors(0.035, 0.012, t))
        .unzip();
    let yyiis = SvJyBermudanYyiisSwaption {
        notional: 100.0,
        fixed_rate: 0.022,
        period_times: yyiis_times,
        exercise_period_indices: vec![1, 2, 3],
        nominal_discounts: yy_dfs,
        forward_cpi_ratios: yy_fwds,
        is_payer: true,
    };
    let adi_3d = SvJyAdiConfig {
        n_x: 15,
        n_y: 25,
        n_v: 13,
        steps_per_year: 12,
        ..SvJyAdiConfig::default()
    };
    let yy_adi = price_bermudan_yyiis_swaption_adi(&model, &yyiis, &adi_3d).unwrap();
    let yy_lsmc = price_bermudan_yyiis_swaption_lsmc(
        &model,
        &yyiis,
        SvJyLsmcConfig {
            train_paths: 6_144,
            eval_paths: 12_288,
            steps_per_year: 20,
            seed: 2026_0403,
            antithetic: true,
        },
    )
    .unwrap();
    assert!(
        yy_adi > 0.0 && (yy_lsmc.npv - yy_adi).abs() <= 3.5 * yy_lsmc.std_error + 0.06,
        "Bermudan YYIIS ADI ({yy_adi:.4}) vs LSMC ({:.4} +/- {:.4})",
        yy_lsmc.npv,
        yy_lsmc.std_error
    );

    // 4. Callable / Putable Floored Inflation-Linked Bond:
    //    exact bullet parity + strict `callable <= bullet <= putable` + LSMC cross-check!
    let (r_n, r_r) = (0.036, 0.012);
    let coupons: Vec<SvJyLinkerCoupon<f64>> = (1..=4)
        .map(|y| {
            let t = y as f64;
            let (df, fwd) = flat_curve_factors(r_n, r_r, t);
            SvJyLinkerCoupon {
                payment_time: t,
                accrual_fraction: 1.0,
                real_coupon_rate: 0.02,
                discount_factor: df,
                forward_cpi_ratio: fwd,
            }
        })
        .collect();
    let (df4, fwd4) = flat_curve_factors(r_n, r_r, 4.0);
    let bullet = SvJyCallableFlooredLinker {
        notional: 100.0,
        maturity_time: 4.0,
        maturity_discount_factor: df4,
        maturity_forward_cpi_ratio: fwd4,
        deflation_floor_ratio: 1.0,
        accrued_at_valuation: 0.0,
        coupons,
        events: Vec::new(),
    };
    let exact_bullet = bullet
        .coupons
        .iter()
        .map(|c| {
            100.0
                * c.discount_factor
                * c.real_coupon_rate
                * c.accrual_fraction
                * c.forward_cpi_ratio
        })
        .sum::<f64>()
        + 100.0 * df4 * fwd4
        + model
            .price_deflation_floor(100.0, df4, 4.0, 4.0, fwd4, 1.0, cos_cfg)
            .unwrap()
            .npv;

    let bullet_val = price_callable_floored_linker_adi(&model, &bullet, 0.0, &adi_3d).unwrap();
    near(
        bullet_val.dirty_npv,
        exact_bullet,
        0.04,
        "Bullet floored linker 3D ADI vs exact Fourier",
    );

    // Check BOTH Nominal and Real Bermudan call/put schedules satisfy callable <= bullet <= putable!
    for strike_type in [SvJyLinkerStrikeType::Nominal, SvJyLinkerStrikeType::Real] {
        let mut callable = bullet.clone();
        let mut putable = bullet.clone();
        for &te in &[1.0, 2.0, 3.0] {
            let (dfe, fwde) = flat_curve_factors(r_n, r_r, te);
            let call_k = match strike_type {
                SvJyLinkerStrikeType::Nominal => 106.0,
                SvJyLinkerStrikeType::Real => 101.0,
            };
            let put_k = match strike_type {
                SvJyLinkerStrikeType::Nominal => 103.0,
                SvJyLinkerStrikeType::Real => 99.5,
            };
            callable.events.push(SvJyLinkerExerciseEvent {
                time: te,
                is_call: true,
                strike_type,
                strike_price: call_k,
                accrued_interest: 0.0,
                discount_factor: dfe,
                forward_cpi_ratio: fwde,
            });
            putable.events.push(SvJyLinkerExerciseEvent {
                time: te,
                is_call: false,
                strike_type,
                strike_price: put_k,
                accrued_interest: 0.0,
                discount_factor: dfe,
                forward_cpi_ratio: fwde,
            });
        }
        let call_val = price_callable_floored_linker_adi(&model, &callable, 0.0, &adi_3d).unwrap();
        let put_val = price_callable_floored_linker_adi(&model, &putable, 0.0, &adi_3d).unwrap();
        assert!(
            call_val.dirty_npv < bullet_val.dirty_npv && bullet_val.dirty_npv < put_val.dirty_npv,
            "{strike_type:?}: expected callable ({:.4}) < bullet ({:.4}) < putable ({:.4})",
            call_val.dirty_npv,
            bullet_val.dirty_npv,
            put_val.dirty_npv
        );
        assert!(call_val.embedded_option_value < 0.0);
        assert!(put_val.embedded_option_value > 0.0);

        if strike_type == SvJyLinkerStrikeType::Nominal {
            let lsmc_call = price_callable_floored_linker_lsmc(
                &model,
                &callable,
                0.0,
                SvJyLsmcConfig {
                    train_paths: 6_144,
                    eval_paths: 12_288,
                    steps_per_year: 20,
                    seed: 2026_0404,
                    antithetic: true,
                },
            )
            .unwrap();
            assert!(
                (lsmc_call.npv - call_val.dirty_npv).abs() <= 4.0 * lsmc_call.std_error + 0.25,
                "Nominal callable linker ADI ({:.4}) vs LSMC ({:.4} +/- {:.4})",
                call_val.dirty_npv,
                lsmc_call.npv,
                lsmc_call.std_error
            );
        }
    }
}

// ============================================================================
// Equilibrated LM + SVD-Guarded IFT Smile Calibration & AD
// ============================================================================

#[test]
fn test_4b_equilibrated_lm_smile_calibration_and_ift_sensitivity_vs_fd() {
    let true_model = SvJyModel::new(SvJyParams::continuous(
        0.04,
        0.035,
        SvJyFactorVol::constant(0.007),
        SvJyFactorVol::constant(0.005),
        SvJyFactorVol::piecewise(vec![2.0], vec![0.020, 0.028]),
        1.15,
        1.0,
        0.65,
        1.0,
        SvJyCorrelation {
            rho_nr: 0.50,
            rho_ni: -0.15,
            rho_nv: -0.10,
            rho_ri: 0.20,
            rho_rv: -0.05,
            rho_iv: -0.55,
        },
    ))
    .unwrap();

    let fourier = SvJyFourierConfig::cos(192, 12.0);
    let mut quotes_f64 = Vec::new();
    // Multi-expiry ZC CPI strike smile (2Y & 5Y) + forward-starting YoY optionlets (3Y->4Y).
    for &(t, strikes) in &[(2.0, [0.99, 1.045, 1.10]), (5.0, [1.00, 1.12, 1.25])] {
        let (df, fwd) = flat_curve_factors(0.035, 0.012, t);
        for &k in &strikes {
            let is_call = k >= fwd;
            let inst = SvJyCalibrationInstrument::ZcCpiOption {
                notional: 100.0,
                discount_factor: df,
                t_obs: t,
                t_pay: t,
                forward_cpi_ratio: fwd,
                strike_ratio: k,
                is_call,
            };
            let px = true_model
                .price_zc_cpi_option(100.0, df, t, t, fwd, k, is_call, fourier)
                .unwrap()
                .npv;
            quotes_f64.push(SvJyCalibrationQuote {
                instrument: inst,
                market_price: px,
                weight: 1.0,
            });
        }
    }
    let (df4, _) = flat_curve_factors(0.035, 0.012, 4.0);
    for &(k_rate, is_cap) in &[(0.005, false), (0.04, true)] {
        let inst = SvJyCalibrationInstrument::YoyOptionlet {
            notional: 100.0,
            accrual_fraction: 1.0,
            discount_factor: df4,
            t1: 3.0,
            t2: 4.0,
            t_pay: 4.0,
            raw_forward_ratio: 1.023,
            strike_rate: k_rate,
            is_cap,
        };
        let px = true_model
            .price_yoy_optionlet(
                100.0, 1.0, df4, 3.0, 4.0, 4.0, 1.023, k_rate, is_cap, fourier,
            )
            .unwrap()
            .npv;
        quotes_f64.push(SvJyCalibrationQuote {
            instrument: inst,
            market_price: px,
            weight: 1.0,
        });
    }

    // Perturbed initial guess for [sigma_I0, sigma_I1, kappa_v, xi_v, rho_IV].
    let mut guess_p = true_model.params().clone();
    guess_p.sigma_i.sigmas = vec![0.026, 0.021];
    guess_p.kappa_v = 0.85;
    guess_p.xi_v = 0.45;
    guess_p.corr.rho_iv = -0.30;
    let init_model = SvJyModel::new(guess_p).unwrap();

    let cal_cfg = SvJyCalibrationConfig {
        fourier,
        tol: 1e-11,
        max_iter: 100,
        ..SvJyCalibrationConfig::default()
    };
    let cal = calibrate_sv_jy_smile(&init_model, &quotes_f64, &cal_cfg).unwrap();
    assert!(
        cal.rmse < 1e-8,
        "Calibration RMSE too large: {:.3e}",
        cal.rmse
    );
    near(
        cal.model.params().sigma_i.sigmas[0],
        0.020,
        1e-6,
        "recovered sigma_I0",
    );
    near(
        cal.model.params().sigma_i.sigmas[1],
        0.028,
        1e-6,
        "recovered sigma_I1",
    );
    near(cal.model.params().kappa_v, 1.15, 1e-5, "recovered kappa_v");
    near(cal.model.params().xi_v, 0.65, 1e-5, "recovered xi_v");
    near(
        cal.model.params().corr.rho_iv,
        -0.55,
        1e-5,
        "recovered rho_IV",
    );

    // Cross-check IftSystemSensitivity::jvp AND direct Dual<1> calibration lift vs central FD!
    let q_idx = 3usize; // 5Y 0% deflation floor quote
    let eps = 1e-5;
    let mut q_up = quotes_f64.clone();
    let mut q_dn = quotes_f64.clone();
    q_up[q_idx].market_price += eps;
    q_dn[q_idx].market_price -= eps;
    let c_up = calibrate_sv_jy_smile(&cal.model, &q_up, &cal_cfg).unwrap();
    let c_dn = calibrate_sv_jy_smile(&cal.model, &q_dn, &cal_cfg).unwrap();

    let mut tangent = vec![0.0; quotes_f64.len()];
    tangent[q_idx] = 1.0;
    let jvp = cal.sensitivity.jvp(&tangent);

    let init_d1 = init_model.map_scalars(Dual::<1>::from_value);
    let quotes_d1: Vec<SvJyCalibrationQuote<Dual<1>>> = quotes_f64
        .iter()
        .enumerate()
        .map(|(i, q)| SvJyCalibrationQuote {
            instrument: match q.instrument {
                SvJyCalibrationInstrument::ZcCpiOption {
                    notional,
                    discount_factor,
                    t_obs,
                    t_pay,
                    forward_cpi_ratio,
                    strike_ratio,
                    is_call,
                } => SvJyCalibrationInstrument::ZcCpiOption {
                    notional: Dual::from_value(notional),
                    discount_factor: Dual::from_value(discount_factor),
                    t_obs,
                    t_pay,
                    forward_cpi_ratio: Dual::from_value(forward_cpi_ratio),
                    strike_ratio: Dual::from_value(strike_ratio),
                    is_call,
                },
                SvJyCalibrationInstrument::YoyOptionlet {
                    notional,
                    accrual_fraction,
                    discount_factor,
                    t1,
                    t2,
                    t_pay,
                    raw_forward_ratio,
                    strike_rate,
                    is_cap,
                } => SvJyCalibrationInstrument::YoyOptionlet {
                    notional: Dual::from_value(notional),
                    accrual_fraction,
                    discount_factor: Dual::from_value(discount_factor),
                    t1,
                    t2,
                    t_pay,
                    raw_forward_ratio: Dual::from_value(raw_forward_ratio),
                    strike_rate: Dual::from_value(strike_rate),
                    is_cap,
                },
            },
            market_price: if i == q_idx {
                Dual::variable(q.market_price, 0)
            } else {
                Dual::from_value(q.market_price)
            },
            weight: q.weight,
        })
        .collect();
    let cal_d1 = calibrate_sv_jy_smile(&init_d1, &quotes_d1, &cal_cfg).unwrap();

    let fd_vec = [
        (c_up.model.params().sigma_i.sigmas[0] - c_dn.model.params().sigma_i.sigmas[0])
            / (2.0 * eps),
        (c_up.model.params().sigma_i.sigmas[1] - c_dn.model.params().sigma_i.sigmas[1])
            / (2.0 * eps),
        (c_up.model.params().kappa_v - c_dn.model.params().kappa_v) / (2.0 * eps),
        (c_up.model.params().xi_v - c_dn.model.params().xi_v) / (2.0 * eps),
        (c_up.model.params().corr.rho_iv - c_dn.model.params().corr.rho_iv) / (2.0 * eps),
    ];
    let dual_vec = [
        cal_d1.model.params().sigma_i.sigmas[0].d[0],
        cal_d1.model.params().sigma_i.sigmas[1].d[0],
        cal_d1.model.params().kappa_v.d[0],
        cal_d1.model.params().xi_v.d[0],
        cal_d1.model.params().corr.rho_iv.d[0],
    ];
    for i in 0..5 {
        let scale = fd_vec[i].abs().max(1.0);
        near(
            jvp[i],
            fd_vec[i],
            2e-4 * scale,
            &format!("IFT jvp[{i}] vs FD"),
        );
        near(
            dual_vec[i],
            jvp[i],
            1e-9 * scale,
            &format!("Dual<1> lift[{i}] vs IFT jvp"),
        );
    }
}

// ============================================================================
// Dual / Dual2 / TapeVar AD + 1D-IFT OAS/OAD/OAC + Error
// Contracts & Zero Tape Leaks
// ============================================================================

#[test]
fn test_4c_ad_dual_dual2_tapevar_oas_ift_and_zero_tape_leaks() {
    let fourier_cos = SvJyFourierConfig::cos(192, 12.0);
    let fourier_lewis = SvJyFourierConfig::lewis(32);
    let (df, fwd) = flat_curve_factors(0.035, 0.012, 4.0);

    // 1. Direct Dual<2>, Dual2<1>, and TapeVar AD through COS & Lewis (including near xi_v -> 0+).
    for xi0 in [0.55_f64, 0.0_f64] {
        let rho0 = -0.45_f64;
        let eval_f64 = |xi: f64, rho: f64, cfg: SvJyFourierConfig| {
            sample_sv_jy(xi, rho)
                .price_deflation_floor(100.0, df, 4.0, 4.0, fwd, 1.0, cfg)
                .unwrap()
                .npv
        };
        let eps = 1e-5;
        for cfg in [fourier_cos, fourier_lewis] {
            let m_d2 = sample_sv_jy(Dual::<2>::variable(xi0, 0), Dual::<2>::variable(rho0, 1));
            let v_d = m_d2
                .price_deflation_floor(
                    Dual::from_value(100.0),
                    Dual::from_value(df),
                    4.0,
                    4.0,
                    Dual::from_value(fwd),
                    Dual::from_value(1.0),
                    cfg,
                )
                .unwrap()
                .npv;

            // Check TapeVar reverse-mode gradient matches Dual<2>.
            let (tv_val, tv_grad) = TapeScope::value_and_gradient(&[xi0, rho0], |vars| {
                let m_tv = sample_sv_jy(vars[0], vars[1]);
                m_tv.price_deflation_floor(
                    TapeVar::from_f64(100.0),
                    TapeVar::from_f64(df),
                    4.0,
                    4.0,
                    TapeVar::from_f64(fwd),
                    TapeVar::from_f64(1.0),
                    cfg,
                )
                .unwrap()
                .npv
            });
            near(tv_val, v_d.val, 1e-12, "TapeVar vs Dual primal");
            near(tv_grad[0], v_d.d[0], 1e-9, "TapeVar vs Dual d/dxi");
            near(tv_grad[1], v_d.d[1], 1e-9, "TapeVar vs Dual d/drho");

            if xi0 > 0.0 {
                let eps2 = 1e-3;
                let fd_xi =
                    (eval_f64(xi0 + eps, rho0, cfg) - eval_f64(xi0 - eps, rho0, cfg)) / (2.0 * eps);
                let fd_rho =
                    (eval_f64(xi0, rho0 + eps, cfg) - eval_f64(xi0, rho0 - eps, cfg)) / (2.0 * eps);
                let fd_xi2 = (eval_f64(xi0 + eps2, rho0, cfg) - 2.0 * eval_f64(xi0, rho0, cfg)
                    + eval_f64(xi0 - eps2, rho0, cfg))
                    / (eps2 * eps2);
                near(v_d.d[0], fd_xi, 1e-6, "Dual d/dxi vs FD");
                near(v_d.d[1], fd_rho, 1e-6, "Dual d/drho vs FD");

                // Dual2<1> 2nd derivative wrt xi_v.
                let m_hess = sample_sv_jy(Dual2::<1>::variable(xi0, 0), Dual2::from_value(rho0));
                let v_h = m_hess
                    .price_deflation_floor(
                        Dual2::from_value(100.0),
                        Dual2::from_value(df),
                        4.0,
                        4.0,
                        Dual2::from_value(fwd),
                        Dual2::from_value(1.0),
                        cfg,
                    )
                    .unwrap()
                    .npv;
                near(v_h.d1[0], fd_xi, 1e-6, "Dual2 d1 vs FD");
                near(v_h.d2[0][0], fd_xi2, 1e-5, "Dual2 d2 vs FD");
            } else {
                // At xi_v = 0 with rho_IV != 0: dP/drho_IV == 0, while right-hand dP/dxi_v matches
                // one-sided FD (first-order skew sensitivity through B = -kappa_v + xi_v * rho * ...).
                let fd_xi_right = (eval_f64(eps, rho0, cfg) - eval_f64(0.0, rho0, cfg)) / eps;
                near(
                    v_d.d[0],
                    fd_xi_right,
                    2e-5,
                    "smooth right-hand d/dxi at xi_v = 0",
                );
                near(v_d.d[1], 0.0, 1e-12, "smooth zero rho_IV slope at xi_v = 0");
            }
        }
    }

    // 2. 1D-IFT OAS / OAD / OAC via try_ift_lift_1d on a callable floored inflation-linked bond!
    let model = sample_sv_jy(0.50_f64, -0.45_f64);
    let (r_n, r_r) = (0.036, 0.012);
    let coupons: Vec<SvJyLinkerCoupon<f64>> = (1..=3)
        .map(|y| {
            let t = y as f64;
            let (dfc, fwdc) = flat_curve_factors(r_n, r_r, t);
            SvJyLinkerCoupon {
                payment_time: t,
                accrual_fraction: 1.0,
                real_coupon_rate: 0.02,
                discount_factor: dfc,
                forward_cpi_ratio: fwdc,
            }
        })
        .collect();
    let (df3, fwd3) = flat_curve_factors(r_n, r_r, 3.0);
    let (df2, fwd2) = flat_curve_factors(r_n, r_r, 2.0);
    let callable_linker = SvJyCallableFlooredLinker {
        notional: 100.0,
        maturity_time: 3.0,
        maturity_discount_factor: df3,
        maturity_forward_cpi_ratio: fwd3,
        deflation_floor_ratio: 1.0,
        accrued_at_valuation: 0.0,
        coupons,
        events: vec![SvJyLinkerExerciseEvent {
            time: 2.0,
            is_call: true,
            strike_type: SvJyLinkerStrikeType::Nominal,
            strike_price: 104.5,
            accrued_interest: 0.0,
            discount_factor: df2,
            forward_cpi_ratio: fwd2,
        }],
    };
    let adi_smooth = SvJyAdiConfig {
        n_x: 11,
        n_y: 21,
        n_v: 11,
        steps_per_year: 10,
        smooth_exercise_eps: 0.05,
        fixed_domain: Some((0.12, 0.40, 5.0)),
        ..SvJyAdiConfig::default()
    };
    let true_oas = 0.0085_f64;
    let target_px =
        price_callable_floored_linker_adi(&model, &callable_linker, true_oas, &adi_smooth)
            .unwrap()
            .dirty_npv;
    let oas_rep =
        solve_callable_floored_linker_oas(&model, &callable_linker, target_px, &adi_smooth)
            .unwrap();
    near(oas_rep.oas, true_oas, 1e-10, "OAS inversion recovery");

    // Verify OAD & OAC against central FD in OAS (hs = 1e-5 keeps d(u-K) << smooth_exercise_eps = 0.05).
    let hs = 1e-5;
    let p_up =
        price_callable_floored_linker_adi(&model, &callable_linker, true_oas + hs, &adi_smooth)
            .unwrap()
            .dirty_npv;
    let p_dn =
        price_callable_floored_linker_adi(&model, &callable_linker, true_oas - hs, &adi_smooth)
            .unwrap()
            .dirty_npv;
    let oad_fd = -(p_up - p_dn) / (2.0 * hs * target_px);
    let oac_fd = (p_up - 2.0 * target_px + p_dn) / (hs * hs * target_px);
    near(oas_rep.oad, oad_fd, 1e-5, "OAD vs central FD");
    near(oas_rep.oac, oac_fd, 2e-3, "OAC vs central FD");

    // Verify Dual2<1> & TapeVar 1D-IFT lift wrt target_dirty_price:
    // Exact identity: d(OAS)/dP = -1 / (P * OAD) and d^2(OAS)/dP^2 = -(f_xx)/(f_x)^3!
    let m_d2 = model.map_scalars(Dual2::<1>::from_value);
    let l_d2 = callable_linker.map_scalars(Dual2::<1>::from_value);
    let rep_d2 = solve_callable_floored_linker_oas(
        &m_d2,
        &l_d2,
        Dual2::<1>::variable(target_px, 0),
        &adi_smooth,
    )
    .unwrap();
    let hp = 1e-3;
    let s_up =
        solve_callable_floored_linker_oas(&model, &callable_linker, target_px + hp, &adi_smooth)
            .unwrap()
            .oas;
    let s_dn =
        solve_callable_floored_linker_oas(&model, &callable_linker, target_px - hp, &adi_smooth)
            .unwrap()
            .oas;
    let fd_ds_dp = (s_up - s_dn) / (2.0 * hp);
    let fd_d2s_dp2 = (s_up - 2.0 * true_oas + s_dn) / (hp * hp);
    near(
        rep_d2.oas.d1[0],
        fd_ds_dp,
        1e-6,
        "1D-IFT Dual2 d(OAS)/dP vs FD",
    );
    near(
        rep_d2.oas.d2[0][0],
        fd_d2s_dp2,
        1e-5,
        "1D-IFT Dual2 d2(OAS)/dP2 vs FD",
    );

    let (tv_oas, tv_g) = TapeScope::value_and_gradient(&[target_px], |vars| {
        let m_tv = model.map_scalars(TapeVar::from_f64);
        let l_tv = callable_linker.map_scalars(TapeVar::from_f64);
        solve_callable_floored_linker_oas(&m_tv, &l_tv, vars[0], &adi_smooth)
            .unwrap()
            .oas
    });
    near(tv_oas, true_oas, 1e-10, "TapeVar OAS primal");
    near(tv_g[0], fd_ds_dp, 1e-6, "TapeVar d(OAS)/dP vs FD");

    // 2b. Verify live model-parameter AD through 1D-IFT OAS (d(OAS)/d(xi_v)),
    //     2D HV-ADI Bermudan ZCIIS (dP/d(v0)), and 6-state Smooth-QE LPI MC (dNPV/d(fixed_rate)).
    let m_xi_d1 = sample_sv_jy(Dual::<1>::variable(0.50, 0), Dual::from_value(-0.45));
    let l_d1 = callable_linker.map_scalars(Dual::<1>::from_value);
    let oas_xi_d1 = solve_callable_floored_linker_oas(
        &m_xi_d1,
        &l_d1,
        Dual::from_value(target_px),
        &adi_smooth,
    )
    .unwrap()
    .oas;
    let hx = 1e-4;
    let s_xi_up = solve_callable_floored_linker_oas(
        &sample_sv_jy(0.50 + hx, -0.45),
        &callable_linker,
        target_px,
        &adi_smooth,
    )
    .unwrap()
    .oas;
    let s_xi_dn = solve_callable_floored_linker_oas(
        &sample_sv_jy(0.50 - hx, -0.45),
        &callable_linker,
        target_px,
        &adi_smooth,
    )
    .unwrap()
    .oas;
    near(
        oas_xi_d1.d[0],
        (s_xi_up - s_xi_dn) / (2.0 * hx),
        1e-5,
        "1D-IFT Dual d(OAS)/d(xi_v) vs FD",
    );

    // 2D HV-ADI Bermudan ZCIIS live v0 sensitivity (Dual<1> vs central FD).
    let (df5, fwd5) = flat_curve_factors(0.035, 0.012, 5.0);
    let adi_2d_ad = SvJyAdiConfig {
        n_y: 41,
        n_v: 21,
        steps_per_year: 12,
        smooth_exercise_eps: 0.05,
        fixed_domain: Some((0.0, 0.55, 5.0)),
        ..SvJyAdiConfig::default_2d()
    };
    let berm_ad_f64 = SvJyBermudanZciisSwaption {
        notional: 100.0,
        strike_ratio: 1.12,
        exercise_times: vec![1.5, 3.0],
        maturity_time: 5.0,
        discount_factor_tm: df5,
        forward_cpi_ratio_tm: fwd5,
        is_payer: true,
    };
    let mut p_v0_d1 = model.params().map_scalars(Dual::<1>::from_value);
    p_v0_d1.v0 = Dual::<1>::variable(1.0, 0);
    let berm_ad_d1 = SvJyBermudanZciisSwaption {
        notional: Dual::from_value(100.0),
        strike_ratio: Dual::from_value(1.12),
        exercise_times: vec![1.5, 3.0],
        maturity_time: 5.0,
        discount_factor_tm: Dual::from_value(df5),
        forward_cpi_ratio_tm: Dual::from_value(fwd5),
        is_payer: true,
    };
    let berm_d1_val = price_bermudan_zciis_swaption_adi(
        &SvJyModel::new(p_v0_d1).unwrap(),
        &berm_ad_d1,
        &adi_2d_ad,
    )
    .unwrap();
    let hv = 1e-4;
    let mut p_up = model.params().clone();
    p_up.v0 += hv;
    let mut p_dn = model.params().clone();
    p_dn.v0 -= hv;
    let b_up =
        price_bermudan_zciis_swaption_adi(&SvJyModel::new(p_up).unwrap(), &berm_ad_f64, &adi_2d_ad)
            .unwrap();
    let b_dn =
        price_bermudan_zciis_swaption_adi(&SvJyModel::new(p_dn).unwrap(), &berm_ad_f64, &adi_2d_ad)
            .unwrap();
    near(
        berm_d1_val.d[0],
        (b_up - b_dn) / (2.0 * hv),
        5e-4,
        "2D HV-ADI Dual d(Bermudan)/d(v0) vs FD",
    );

    // 6-state Smooth-QE LPI MC pathwise AD (Dual<1> wrt fixed_rate & sigma_I vs central FD).
    let lpi_mc_cfg = SvJyMcConfig {
        num_paths: 2_048,
        steps_per_year: 12,
        seed: 2026_0999,
        antithetic: true,
    };
    let periods = vec![1.0, 2.0, 3.0];
    let (dfs_lpi, fwds_lpi): (Vec<f64>, Vec<f64>) = periods
        .iter()
        .map(|&t| flat_curve_factors(0.036, 0.013, t))
        .unzip();
    let lpi_d1_spec = SvJyLpiSwapSpec {
        notional: Dual::from_value(100.0),
        fixed_rate: Dual::<1>::variable(0.023, 0),
        kind: SvJyLpiSwapKind::ZeroCoupon,
        pay_fixed: true,
        period_times: periods.clone(),
        nominal_discounts: dfs_lpi.iter().copied().map(Dual::from_value).collect(),
        forward_cpi_ratios: fwds_lpi.iter().copied().map(Dual::from_value).collect(),
        floor_rate: Some(Dual::from_value(0.0)),
        cap_rate: Some(Dual::from_value(0.05)),
    };
    let lpi_d1_val = price_lpi_swap_mc(
        &model.map_scalars(Dual::<1>::from_value),
        &lpi_d1_spec,
        lpi_mc_cfg,
    )
    .unwrap();
    let exact_d_fixed = -100.0 * dfs_lpi[2] * 3.0 * (1.023_f64).powf(2.0);
    near(
        lpi_d1_val.npv.d[0],
        exact_d_fixed,
        1e-10,
        "LPI MC pathwise Dual dNPV/d(fixed_rate)",
    );

    // 3. Error Contracts & Zero Tape Leaks (TapeScope::rollback_on_err).
    // 3a. Non-PSD 4x4 correlation matrix.
    let mut bad_p = model.params().clone();
    bad_p.corr = SvJyCorrelation {
        rho_nr: 0.9,
        rho_ni: 0.9,
        rho_nv: 0.9,
        rho_ri: -0.9,
        rho_rv: 0.0,
        rho_iv: 0.0,
    };
    assert!(matches!(
        SvJyModel::new(bad_p),
        Err(SvJyInflationError::NonPsdCorrelation)
    ));

    // 3b. Grid safety cap rejection.
    let huge_grid = SvJyAdiConfig {
        n_x: 100,
        n_y: 100,
        n_v: 100,
        ..SvJyAdiConfig::default()
    };
    assert!(matches!(
        price_callable_floored_linker_adi(&model, &callable_linker, 0.0, &huge_grid),
        Err(SvJyInflationError::InvalidGridConfig(_))
    ));

    // 3c. Zero tape leaks on failed TapeVar evaluations.
    let (_, grad_check) = TapeScope::value_and_gradient(&[0.55_f64], |vars| {
        let x = vars[0];
        // Trigger a non-PSD error inside an active TapeScope; must roll back cleanly!
        let mut bad_tv = sample_sv_jy(x, TapeVar::from_f64(-0.4)).params().clone();
        bad_tv.corr.rho_nr = TapeVar::from_f64(0.95);
        bad_tv.corr.rho_ni = TapeVar::from_f64(0.95);
        bad_tv.corr.rho_ri = TapeVar::from_f64(-0.95);
        assert!(SvJyModel::new(bad_tv).is_err());

        // Trigger an invalid grid error inside active TapeScope; must roll back cleanly!
        let ok_tv = sample_sv_jy(x, TapeVar::from_f64(-0.4));
        let l_tv = callable_linker.map_scalars(TapeVar::from_f64);
        assert!(
            price_callable_floored_linker_adi(&ok_tv, &l_tv, TapeVar::zero(), &huge_grid).is_err()
        );

        // Trigger an unbracketed OAS solve error inside active TapeScope.
        assert!(
            solve_callable_floored_linker_oas(&ok_tv, &l_tv, TapeVar::from_f64(1e6), &adi_smooth)
                .is_err()
        );

        // Active variable must remain intact with exact derivative 2*x.
        x * x
    });
    near(
        grad_check[0],
        1.10,
        1e-14,
        "TapeScope integrity after rolled-back errors",
    );
}

// ============================================================================
// Regression Test 5: Bermudan YYIIS Convexity No-Arbitrage Identity
// (sigma_r = sigma_I = 0, sigma_n > 0 => conv == 1 identically) & Tower Law
// ============================================================================

#[test]
fn test_5_bermudan_yyiis_convexity_no_arbitrage_and_tower_law() {
    // 5a. Pure nominal-rate volatility (sigma_r = sigma_I = 0, sigma_n > 0):
    // I(t) = I_0 P_r(0, t) B_n(t), so PV_{T_k}(I(T_{j+1})/I(T_j) at T_{j+1})
    // = P_n(T_k, T_j) * P_r(0, T_{j+1}) / P_r(0, T_j) with conv == 1 identically!
    // (Under the old t_pay = T_j bug, spurious nominal variance inflated PV by ~+0.16 per 100.)
    let make_nom_only = |xi_v: f64, rho_nv: f64| {
        SvJyModel::new(SvJyParams::continuous(
            0.03,
            0.04,
            SvJyFactorVol::constant(0.025),
            SvJyFactorVol::constant(0.0),
            SvJyFactorVol::constant(0.0),
            1.1,
            1.0,
            xi_v,
            1.0,
            SvJyCorrelation {
                rho_nr: 0.0,
                rho_ni: 0.0,
                rho_nv,
                rho_ri: 0.0,
                rho_rv: 0.0,
                rho_iv: 0.0,
            },
        ))
        .unwrap()
    };
    let nom_det_v = make_nom_only(0.0, 0.0);
    let nom_sv = make_nom_only(0.60, -0.35);

    let period_times = vec![0.0, 1.0, 2.0, 3.0, 4.0];
    let (dfs, fwds): (Vec<f64>, Vec<f64>) = period_times
        .iter()
        .map(|&t| flat_curve_factors(0.035, 0.012, t))
        .unzip();
    let fixed_rate = 0.022;
    let notional = 100.0;

    // Exact no-arbitrage forward-starting YYIIS PV on [T_1, T_4] with conv == 1 identically.
    let mut exact_fwd_swap_pv = 0.0;
    for j in 1..4 {
        let tau = period_times[j + 1] - period_times[j];
        let pr0_j = dfs[j] * fwds[j];
        let pr0_j1 = dfs[j + 1] * fwds[j + 1];
        exact_fwd_swap_pv +=
            notional * tau * (dfs[j] * (pr0_j1 / pr0_j) - (1.0 + fixed_rate) * dfs[j + 1]);
    }

    let payer = SvJyBermudanYyiisSwaption {
        notional,
        fixed_rate,
        period_times: period_times.clone(),
        exercise_period_indices: vec![1],
        nominal_discounts: dfs.clone(),
        forward_cpi_ratios: fwds.clone(),
        is_payer: true,
    };
    let receiver = SvJyBermudanYyiisSwaption {
        is_payer: false,
        ..payer.clone()
    };

    // With xi_v = 0, Cheyette y_n(t) is deterministic so 3D ADI has zero projection error.
    let adi_det_cfg = SvJyAdiConfig {
        n_x: 31,
        n_y: 7,
        n_v: 7,
        steps_per_year: 24,
        ..SvJyAdiConfig::default()
    };
    let p_det_adi = price_bermudan_yyiis_swaption_adi(&nom_det_v, &payer, &adi_det_cfg).unwrap();
    let r_det_adi = price_bermudan_yyiis_swaption_adi(&nom_det_v, &receiver, &adi_det_cfg).unwrap();
    near(
        p_det_adi - r_det_adi,
        exact_fwd_swap_pv,
        5e-4,
        "sigma_r=sigma_I=0, xi_v=0 YYIIS ADI Payer-Receiver == exact conv=1 PV",
    );

    // With full stochastic variance (xi_v = 0.60, rho_nV = -0.35), 6-state LSMC evolves exact
    // stochastic y_n and matches conv == 1 within MC SE, and 3D ADI stays tightly aligned.
    let adi_sv_cfg = SvJyAdiConfig {
        n_x: 21,
        n_y: 11,
        n_v: 13,
        steps_per_year: 16,
        ..SvJyAdiConfig::default()
    };
    let p_adi = price_bermudan_yyiis_swaption_adi(&nom_sv, &payer, &adi_sv_cfg).unwrap();
    let r_adi = price_bermudan_yyiis_swaption_adi(&nom_sv, &receiver, &adi_sv_cfg).unwrap();
    near(
        p_adi - r_adi,
        exact_fwd_swap_pv,
        5e-3,
        "sigma_r=sigma_I=0, xi_v>0 YYIIS ADI Payer-Receiver vs exact conv=1 PV",
    );

    let lsmc_cfg = SvJyLsmcConfig {
        train_paths: 4_096,
        eval_paths: 16_384,
        steps_per_year: 24,
        seed: 2026_0505,
        antithetic: true,
    };
    let p_mc = price_bermudan_yyiis_swaption_lsmc(&nom_sv, &payer, lsmc_cfg).unwrap();
    let r_mc = price_bermudan_yyiis_swaption_lsmc(&nom_sv, &receiver, lsmc_cfg).unwrap();
    let se_comb = (p_mc.std_error.powi(2) + r_mc.std_error.powi(2)).sqrt();
    assert!(
        ((p_mc.npv - r_mc.npv) - exact_fwd_swap_pv).abs() <= 3.0 * se_comb + 1e-3,
        "sigma_r=sigma_I=0 YYIIS LSMC Payer-Receiver ({:.6}) vs exact conv=1 ({:.6}), SE={:.6}",
        p_mc.npv - r_mc.npv,
        exact_fwd_swap_pv,
        se_comb
    );

    // 5b. Full 4-factor SV-JY tower-law identity:
    // Single-date Payer(T_1) - Receiver(T_1) == sum_{j=1}^{3} N*tau_j*P_n(0, T_{j+1})*(adj_fwd_j - (1+K)).
    let full = sample_sv_jy(0.60_f64, -0.50_f64);
    let riccati = SvJyRiccatiConfig::default();
    let mut exact_full_pv = 0.0;
    for j in 1..4 {
        let tau = period_times[j + 1] - period_times[j];
        let raw_r = fwds[j + 1] / fwds[j];
        let adj_r = full
            .adjusted_forward_ratio(
                period_times[j],
                period_times[j + 1],
                period_times[j + 1],
                raw_r,
                riccati,
            )
            .unwrap();
        exact_full_pv += notional * tau * dfs[j + 1] * (adj_r - (1.0 + fixed_rate));
    }
    let adi_full = SvJyAdiConfig {
        n_x: 15,
        n_y: 25,
        n_v: 13,
        steps_per_year: 16,
        ..SvJyAdiConfig::default()
    };
    let pf_adi = price_bermudan_yyiis_swaption_adi(&full, &payer, &adi_full).unwrap();
    let rf_adi = price_bermudan_yyiis_swaption_adi(&full, &receiver, &adi_full).unwrap();
    near(
        pf_adi - rf_adi,
        exact_full_pv,
        5e-3,
        "Full SV-JY YYIIS ADI tower-law Payer-Receiver parity",
    );
}

// ============================================================================
// Regression Test 6: CpiInterpolation::Linear, Seasoned/Unentitled & Straddle
// Parity vs DatedJy3fModel (ZCIIS, YoY Cap/Floor, Floored Inflation Bond)
// ============================================================================

#[test]
fn test_6_dated_linear_interpolation_seasoned_unentitled_and_straddle_parity() {
    let as_of = d(2025, 4, 15);
    let (idx, _, zero_curve, seasonality, discount, dc, dates) = build_dated_fixture(as_of);

    // Build non-uniform CPI history so linear level interpolation (a - b) / b differs strictly
    // from ratio interpolation (1 - w) * r1 + w * r2 on historical dates.
    let avail_m = idx.availability_month(as_of).unwrap(); // 2025-03-01
    let mut rows = Vec::new();
    for k in -36..=0 {
        let m = cpi_month_offset(avail_m, k).unwrap();
        let jump = if k == -2 || k == -14 {
            1.025
        } else if k == -1 {
            0.992
        } else {
            1.0
        };
        let lvl = 100.0 * (1.023_f64).powf((k + 36) as f64 / 12.0) * jump;
        rows.push((m, lvl));
    }
    let history = MonthlyCpiHistory::try_new(&idx, rows).unwrap();

    let market = Jy3fMarket {
        as_of,
        zero_curve: &zero_curve,
        seasonality: Some(&seasonality),
        discount: &discount,
        discount_clock: &dc,
        dates,
    };

    let jy_params = Jy3fParams {
        reference_date: as_of,
        clock: dc.clone(),
        a_nom: 0.045,
        a_real: 0.060,
        sigma_nom: Jy3fFactorVol::constant(0.0085),
        sigma_real: Jy3fFactorVol::constant(0.0060),
        sigma_cpi: Jy3fFactorVol::constant(0.022),
        rho_nom_real: 0.55,
        rho_nom_cpi: -0.22,
        rho_real_cpi: 0.28,
    };
    let jy_model = DatedJy3fModel::new(jy_params.clone()).unwrap();
    let jy_engine = AnalyticJy3fEngine::new(&jy_model);
    let sv_gauss = SvJyModel::new(
        SvJyParams::from_jy3f(&jy_params, 1.1, 1.0, 0.0, 1.0, -0.1, -0.05, -0.45).unwrap(),
    )
    .unwrap();
    let sv_skew = SvJyModel::new(
        SvJyParams::from_jy3f(&jy_params, 1.1, 1.0, 0.55, 1.0, -0.1, -0.05, -0.45).unwrap(),
    )
    .unwrap();
    let riccati = SvJyRiccatiConfig::default();
    let cos_cfg = SvJyFourierConfig::cos(256, 12.0);
    let cal = Arc::new(BitsetCalendar::weekends_only());

    // 6a. Expired/unentitled DatedZciis returns zero NPV cleanly (not Err(InvalidDates)).
    let expired_zciis = DatedZciis::resolve(
        idx.clone(),
        DatedZciisTerms {
            side: ZciisSide::PayFixed,
            notional: 1_000_000.0,
            start: d(2020, 4, 15),
            maturity: d(2024, 4, 15),
            fixed_payment: d(2024, 4, 15),
            inflation_payment: d(2024, 4, 15),
            day_counter: dc.clone(),
            observation_lag_months: 3,
            interpolation: CpiInterpolation::Linear,
        },
    )
    .unwrap();
    let sv_exp = sv_gauss
        .price_dated_zciis(&expired_zciis, &history, &market, 0.025, riccati)
        .unwrap();
    near(sv_exp.npv, 0.0, 1e-14, "Expired DatedZciis zero NPV");

    // Active Linear DatedZciis matches DatedJy3fModel.
    let lin_zciis = DatedZciis::resolve(
        idx.clone(),
        DatedZciisTerms {
            side: ZciisSide::PayFixed,
            notional: 1_000_000.0,
            start: as_of,
            maturity: d(2030, 4, 15),
            fixed_payment: d(2030, 4, 15),
            inflation_payment: d(2030, 5, 15),
            day_counter: dc.clone(),
            observation_lag_months: 3,
            interpolation: CpiInterpolation::Linear,
        },
    )
    .unwrap();
    let jy_lz = jy_engine
        .price_zciis(&lin_zciis, d(2030, 5, 15), &history, &market, 0.025)
        .unwrap();
    let sv_lz = sv_gauss
        .price_dated_zciis(&lin_zciis, &history, &market, 0.025, riccati)
        .unwrap();
    near(sv_lz.npv, jy_lz.npv, 1e-5, "Linear DatedZciis parity");

    // 6b. DatedYoyCapFloor with CpiInterpolation::Linear:
    //     unentitled (is_fixed == false), historical level-interp, future ATM collar == 0,
    //     straddle fix1 ^ fix2 put-call parity, and Quoted MissingCpiProjection.
    let yoy_sched = build_sched(
        d(2023, 3, 15),
        d(2027, 3, 15),
        Period::Years(1),
        &cal,
        Unadjusted,
    );
    let yoy_cf = DatedYoyCapFloor::from_schedule(
        &yoy_sched,
        DatedYoyCapFloorTerms {
            index: YoySwapIndex::Ratio(idx.clone()),
            notional: 1_000_000.0,
            yoy_tenor: Period::Years(1),
            yoy_clock: dc.clone(),
            yoy_payment: SwapPayment {
                calendar: cal.as_ref(),
                convention: ModifiedFollowing,
                lag_business_days: 25,
            },
            observation_lag_months: 3,
            interpolation: CpiInterpolation::Linear,
            gearing: 1.0,
            spread: 0.0,
            strikes: DatedYoyStrike::Cap(0.02),
        },
    )
    .unwrap();
    let jy_yoy = jy_engine
        .price_yoy_capfloor(&yoy_cf, YoyHistory::Ratio(&history), &market)
        .unwrap();
    let sv_yoy = sv_gauss
        .price_dated_yoy_capfloor(&yoy_cf, YoyHistory::Ratio(&history), &market, cos_cfg)
        .unwrap();

    // Optionlet 0: unentitled => is_fixed == false, forward == None, npv == 0.
    assert!(!sv_yoy.optionlets[0].is_fixed);
    assert!(sv_yoy.optionlets[0].forward.is_none());
    near(sv_yoy.optionlets[0].npv, 0.0, 1e-14, "Unentitled YoY NPV");

    // Optionlet 1: historical contract month (2025-03-15 == avail_m) => exact CPI level ratio!
    assert!(sv_yoy.optionlets[1].is_fixed);
    near(
        sv_yoy.optionlets[1].forward.unwrap(),
        jy_yoy.optionlets[1].forward.unwrap(),
        1e-12,
        "Historical Linear YoY CPI-level forward parity",
    );
    near(
        sv_yoy.optionlets[1].npv,
        jy_yoy.optionlets[1].npv,
        1e-9,
        "Historical Linear YoY NPV parity",
    );

    // Future Linear ATM swap rate parity & exact zero-cost Collar { cap: atm, floor: atm }!
    let fut_sched = build_sched(
        d(2025, 6, 15),
        d(2028, 6, 15),
        Period::Years(1),
        &cal,
        Unadjusted,
    );
    let fut_probe = DatedYoyCapFloor::from_schedule(
        &fut_sched,
        DatedYoyCapFloorTerms {
            index: YoySwapIndex::Ratio(idx.clone()),
            notional: 1_000_000.0,
            yoy_tenor: Period::Years(1),
            yoy_clock: dc.clone(),
            yoy_payment: SwapPayment {
                calendar: cal.as_ref(),
                convention: ModifiedFollowing,
                lag_business_days: 0,
            },
            observation_lag_months: 3,
            interpolation: CpiInterpolation::Linear,
            gearing: 1.0,
            spread: 0.0,
            strikes: DatedYoyStrike::Cap(0.025),
        },
    )
    .unwrap();
    let jy_fut = jy_engine
        .price_yoy_capfloor(&fut_probe, YoyHistory::Ratio(&history), &market)
        .unwrap();
    let sv_fut = sv_gauss
        .price_dated_yoy_capfloor(&fut_probe, YoyHistory::Ratio(&history), &market, cos_cfg)
        .unwrap();
    let atm = sv_fut.atm_yoy_swap_rate.unwrap();
    near(
        atm,
        jy_fut.atm_yoy_swap_rate.unwrap(),
        1e-10,
        "Future Linear ATM YoY swap rate parity",
    );
    let oversized = DatedYoyCapFloor::from_optionlets(
        fut_probe.index().clone(),
        fut_probe.interpolation(),
        fut_probe
            .optionlets()
            .iter()
            .map(|r| ql_inflation::DatedYoyOptionlet {
                notional: f64::MAX,
                ..*r
            })
            .collect(),
    )
    .unwrap();
    assert!(matches!(
        sv_gauss.price_dated_yoy_capfloor(
            &oversized,
            YoyHistory::Ratio(&history),
            &market,
            cos_cfg
        ),
        Err(SvJyInflationError::NumericalFailure(_))
    ));
    let atm_collar = DatedYoyCapFloor::from_schedule(
        &fut_sched,
        DatedYoyCapFloorTerms {
            index: YoySwapIndex::Ratio(idx.clone()),
            notional: 1_000_000.0,
            yoy_tenor: Period::Years(1),
            yoy_clock: dc.clone(),
            yoy_payment: SwapPayment {
                calendar: cal.as_ref(),
                convention: ModifiedFollowing,
                lag_business_days: 0,
            },
            observation_lag_months: 3,
            interpolation: CpiInterpolation::Linear,
            gearing: 1.0,
            spread: 0.0,
            strikes: DatedYoyStrike::Collar {
                cap: atm,
                floor: atm,
            },
        },
    )
    .unwrap();
    let sv_collar = sv_gauss
        .price_dated_yoy_capfloor(&atm_collar, YoyHistory::Ratio(&history), &market, cos_cfg)
        .unwrap();
    near(
        sv_collar.npv,
        0.0,
        1e-7,
        "Future Linear YoY ATM Collar put-call-swap parity",
    );

    // Straddling Linear YoY optionlet (contract 2025-06-15 => m1=2025-03 fixed, m2=2025-04 future):
    let straddle_sched = build_sched(
        d(2024, 6, 15),
        d(2025, 6, 15),
        Period::Years(1),
        &cal,
        Unadjusted,
    );
    let straddle_cap = DatedYoyCapFloor::from_schedule(
        &straddle_sched,
        DatedYoyCapFloorTerms {
            index: YoySwapIndex::Ratio(idx.clone()),
            notional: 1_000_000.0,
            yoy_tenor: Period::Years(1),
            yoy_clock: dc.clone(),
            yoy_payment: SwapPayment {
                calendar: cal.as_ref(),
                convention: ModifiedFollowing,
                lag_business_days: 0,
            },
            observation_lag_months: 3,
            interpolation: CpiInterpolation::Linear,
            gearing: 1.0,
            spread: 0.0,
            strikes: DatedYoyStrike::Cap(0.025),
        },
    )
    .unwrap();
    let straddle_flr = DatedYoyCapFloor::from_schedule(
        &straddle_sched,
        DatedYoyCapFloorTerms {
            index: YoySwapIndex::Ratio(idx.clone()),
            notional: 1_000_000.0,
            yoy_tenor: Period::Years(1),
            yoy_clock: dc.clone(),
            yoy_payment: SwapPayment {
                calendar: cal.as_ref(),
                convention: ModifiedFollowing,
                lag_business_days: 0,
            },
            observation_lag_months: 3,
            interpolation: CpiInterpolation::Linear,
            gearing: 1.0,
            spread: 0.0,
            strikes: DatedYoyStrike::Floor(0.025),
        },
    )
    .unwrap();
    let sc = sv_skew
        .price_dated_yoy_capfloor(&straddle_cap, YoyHistory::Ratio(&history), &market, cos_cfg)
        .unwrap();
    let sf = sv_skew
        .price_dated_yoy_capfloor(&straddle_flr, YoyHistory::Ratio(&history), &market, cos_cfg)
        .unwrap();
    let straddle_fwd = sc.optionlets[0].forward.unwrap();
    near(
        sc.npv - sf.npv,
        sc.yoy_annuity * (straddle_fwd - 0.025),
        1e-7,
        "Straddling Linear YoY fix1^fix2 exact put-call parity",
    );

    // YoyHistory::Quoted with m_prev < zero_curve.base_month returns MissingCpiProjection.
    let quoted_cf = DatedYoyCapFloor::from_schedule(
        &straddle_sched,
        DatedYoyCapFloorTerms {
            index: YoySwapIndex::Quoted(idx.clone()),
            notional: 1_000_000.0,
            yoy_tenor: Period::Years(1),
            yoy_clock: dc.clone(),
            yoy_payment: SwapPayment {
                calendar: cal.as_ref(),
                convention: ModifiedFollowing,
                lag_business_days: 0,
            },
            observation_lag_months: 3,
            interpolation: CpiInterpolation::Flat,
            gearing: 1.0,
            spread: 0.0,
            strikes: DatedYoyStrike::Cap(0.025),
        },
    )
    .unwrap();
    let empty_q = MonthlyYoyHistory::empty(&idx);
    let quoted_err = sv_gauss.price_dated_yoy_capfloor(
        &quoted_cf,
        YoyHistory::Quoted(&empty_q),
        &market,
        cos_cfg,
    );
    assert!(
        matches!(
            quoted_err,
            Err(SvJyInflationError::YoyObs(
                DatedYoyError::MissingCpiProjection(_)
            ))
        ),
        "Expected MissingCpiProjection for Quoted history before base_month, got {quoted_err:?}"
    );

    // 6c. DatedFlooredInflationBond with CpiInterpolation::Linear:
    //     future month-by-month vanilla parity + straddling fix1 ^ fix2 floor & coupon parity!
    let lin_bond_sched = build_sched(as_of, d(2030, 4, 15), Period::Years(1), &cal, Unadjusted);
    let lin_bond = DatedFlooredInflationBond::from_schedule(
        &lin_bond_sched,
        ql_inflation::DatedCpiLegTerms {
            index: idx.clone(),
            tenor: Period::Years(1),
            day_counter: dc.clone(),
            payment: SwapPayment {
                calendar: cal.as_ref(),
                convention: ModifiedFollowing,
                lag_business_days: 0,
            },
            ex_coupon: None,
            observation_lag_months: 3,
            interpolation: CpiInterpolation::Linear,
            base: CpiCouponBase::ContractBaseDate(as_of),
            notionals: vec![1_000_000.0],
            real_rates: vec![0.0125],
            gearings: vec![1.0],
            spreads: vec![0.0],
            caps: vec![None],
            floors: vec![None],
            strike_mode: ql_inflation::CpiCouponStrikeMode::IndexRatio,
            redemption: CpiLegRedemption::Full,
        },
        1.0,
    )
    .unwrap();
    let jy_lb = jy_engine
        .price_floored_inflation_bond(&lin_bond, &history, &market)
        .unwrap();
    let sv_lb = sv_gauss
        .price_dated_floored_inflation_bond(&lin_bond, &history, &market, cos_cfg)
        .unwrap();
    near(
        sv_lb.vanilla_bond_npv,
        jy_lb.vanilla_bond_npv,
        1e-5,
        "Linear floored bond month-by-month vanilla parity",
    );
    near(
        sv_lb.floored_bond_npv,
        sv_lb.vanilla_bond_npv + sv_lb.deflation_floor_npv,
        1e-10,
        "Linear floored bond decomposition",
    );

    // Straddling spot-base Linear bond (maturity 2025-06-15 => m1=2025-03 fixed, m2=2025-04 future)
    // with BOTH a floored coupon and a principal deflation floor near ATM!
    let straddle_bond = DatedFlooredInflationBond::from_schedule(
        &straddle_sched,
        ql_inflation::DatedCpiLegTerms {
            index: idx.clone(),
            tenor: Period::Years(1),
            day_counter: dc.clone(),
            payment: SwapPayment {
                calendar: cal.as_ref(),
                convention: ModifiedFollowing,
                lag_business_days: 0,
            },
            ex_coupon: None,
            observation_lag_months: 3,
            interpolation: CpiInterpolation::Linear,
            base: CpiCouponBase::ContractBaseDate(d(2024, 6, 15)),
            notionals: vec![1_000_000.0],
            real_rates: vec![0.02],
            gearings: vec![1.0],
            spreads: vec![0.0],
            caps: vec![None],
            floors: vec![Some(1.02)],
            strike_mode: ql_inflation::CpiCouponStrikeMode::IndexRatio,
            redemption: CpiLegRedemption::Full,
        },
        1.02,
    )
    .unwrap();
    let jy_sb = jy_engine
        .price_floored_inflation_bond(&straddle_bond, &history, &market)
        .unwrap();
    let sv_sb = sv_gauss
        .price_dated_floored_inflation_bond(&straddle_bond, &history, &market, cos_cfg)
        .unwrap();
    near(
        sv_sb.vanilla_bond_npv,
        jy_sb.vanilla_bond_npv,
        1e-4,
        "Straddling Linear spot-base bond vanilla+floored-coupon parity",
    );
    near(
        sv_sb.deflation_floor_npv,
        jy_sb.deflation_floor_npv,
        1e-4,
        "Straddling Linear spot-base deflation floor shifted-strike parity",
    );
    near(
        sv_sb.floored_bond_npv,
        jy_sb.floored_bond_npv,
        2e-4,
        "Straddling Linear spot-base total bond parity",
    );
}

// ============================================================================
// Regression Test 7: D -> 0 Conical Singularity Dual2 Continuity &
// SvJyComplex::log1p_ratio Splice Smoothness
// ============================================================================

#[test]
fn test_7_riccati_conical_d_zero_dual2_and_log1p_ratio_splice_continuity() {
    // Pure CPI vol with w = 2 (u = -2i), sigma_I = 0.5, xi_v = 1.0, rho_IV = 0.0, h = 2.0:
    // A = 0.5 * 2 * 1 * 0.25 = 0.25, C = 0.5 => 4 A C = 0.5.
    // At kappa_v* = sqrt(0.5): B = -sqrt(0.5) => D^2 = B^2 - 4 A C == 0 identically,
    // while |B| * h = sqrt(2) ~ 1.414 > 0.16!
    let zero_corr = || SvJyCorrelation {
        rho_nr: 0.0,
        rho_ni: 0.0,
        rho_nv: 0.0,
        rho_ri: 0.0,
        rho_rv: 0.0,
        rho_iv: 0.0,
    };
    let make_model = |kv: f64| {
        SvJyModel::new(SvJyParams::continuous(
            0.0,
            0.0,
            SvJyFactorVol::constant(0.0),
            SvJyFactorVol::constant(0.0),
            SvJyFactorVol::constant(0.5),
            kv,
            1.0,
            1.0,
            1.0,
            zero_corr(),
        ))
        .unwrap()
    };
    let make_model_d2 = |kv: Dual2<1>| {
        SvJyModel::new(SvJyParams::continuous(
            Dual2::from_value(0.0),
            Dual2::from_value(0.0),
            SvJyFactorVol::constant(Dual2::from_value(0.0)),
            SvJyFactorVol::constant(Dual2::from_value(0.0)),
            SvJyFactorVol::constant(Dual2::from_value(0.5)),
            kv,
            Dual2::from_value(1.0),
            Dual2::from_value(1.0),
            Dual2::from_value(1.0),
            SvJyCorrelation {
                rho_nr: Dual2::from_value(0.0),
                rho_ni: Dual2::from_value(0.0),
                rho_nv: Dual2::from_value(0.0),
                rho_ri: Dual2::from_value(0.0),
                rho_rv: Dual2::from_value(0.0),
                rho_iv: Dual2::from_value(0.0),
            },
        ))
        .unwrap()
    };

    let kv_star = 0.5_f64.sqrt();
    let riccati = SvJyRiccatiConfig::default();
    let eval_f64 = |kv: f64| {
        make_model(kv)
            .normalized_characteristic_function(
                0.0,
                2.0,
                2.0,
                SvJyComplex::from_f64(0.0, -2.0),
                riccati,
            )
            .unwrap()
            .log_transform
            .re
    };

    // Check exact D^2 = 0 (kv_star), near-zero D^2 < 0 / > 0, and splice boundary d*h ~ 0.08.
    let eps1 = 1e-5;
    let eps2 = 1e-4;
    for &kv in &[
        kv_star,
        kv_star - 1e-7,
        kv_star + 1e-7,
        (0.5 + 0.039_9_f64.powi(2)).sqrt(), // d*h = 0.0798 (even-series branch)
        (0.5 + 0.040_1_f64.powi(2)).sqrt(), // d*h = 0.0802 (AMS sqrt_rhp branch)
    ] {
        let res = make_model_d2(Dual2::<1>::variable(kv, 0))
            .normalized_characteristic_function(
                0.0,
                2.0,
                2.0,
                SvJyComplex::from_f64(0.0, -2.0),
                riccati,
            )
            .unwrap()
            .log_transform
            .re;
        let f0 = eval_f64(kv);
        let fd1 = (eval_f64(kv + eps1) - eval_f64(kv - eps1)) / (2.0 * eps1);
        let fd2 = (eval_f64(kv + eps2) - 2.0 * f0 + eval_f64(kv - eps2)) / (eps2 * eps2);
        near(res.val, f0, 1e-13, "D->0 primal");
        near(res.d1[0], fd1, 1e-8, "D->0 Dual2 d1 vs FD");
        near(res.d2[0][0], fd2, 1e-6, "D->0 Dual2 d2 vs FD");
    }

    // Verify TapeVar reverse-mode matches Dual2 d1 right at exact D^2 = 0.
    let (tv_v, tv_g) = TapeScope::value_and_gradient(&[kv_star], |vars| {
        let m = SvJyModel::new(SvJyParams::continuous(
            TapeVar::from_f64(0.0),
            TapeVar::from_f64(0.0),
            SvJyFactorVol::constant(TapeVar::from_f64(0.0)),
            SvJyFactorVol::constant(TapeVar::from_f64(0.0)),
            SvJyFactorVol::constant(TapeVar::from_f64(0.5)),
            vars[0],
            TapeVar::from_f64(1.0),
            TapeVar::from_f64(1.0),
            TapeVar::from_f64(1.0),
            SvJyCorrelation {
                rho_nr: TapeVar::from_f64(0.0),
                rho_ni: TapeVar::from_f64(0.0),
                rho_nv: TapeVar::from_f64(0.0),
                rho_ri: TapeVar::from_f64(0.0),
                rho_rv: TapeVar::from_f64(0.0),
                rho_iv: TapeVar::from_f64(0.0),
            },
        ))
        .unwrap();
        m.normalized_characteristic_function(
            0.0,
            2.0,
            2.0,
            SvJyComplex::from_f64(0.0, -2.0),
            riccati,
        )
        .unwrap()
        .log_transform
        .re
    });
    let fd1_star = (eval_f64(kv_star + eps1) - eval_f64(kv_star - eps1)) / (2.0 * eps1);
    near(tv_v, eval_f64(kv_star), 1e-13, "D=0 TapeVar primal");
    near(tv_g[0], fd1_star, 1e-8, "D=0 TapeVar d1 vs FD");

    // Verify SvJyComplex::log1p_ratio Dual2 continuity right across the 0.15 splice.
    let z_lo = SvJyComplex::new(Dual2::<1>::variable(0.149_999, 0), Dual2::from_value(0.0));
    let z_hi = SvJyComplex::new(Dual2::<1>::variable(0.150_001, 0), Dual2::from_value(0.0));
    let f_lo = z_lo.log1p_ratio().re;
    let f_hi = z_hi.log1p_ratio().re;
    // Compare extrapolated d2 across the 2e-6 gap (exact d3 of ln(1+z)/z at 0.15 is ~O(1)).
    near(f_lo.d1[0], f_hi.d1[0], 1e-5, "log1p_ratio d1 splice");
    near(f_lo.d2[0][0], f_hi.d2[0][0], 5e-5, "log1p_ratio d2 splice");
    // Exact check against analytic d2/dz2 (ln(1+z)/z) at z = 0.149999 and 0.150001:
    for (z, f) in [(0.149_999_f64, f_lo), (0.150_001_f64, f_hi)] {
        let opz = 1.0 + z;
        let ln1pz = z.ln_1p();
        let exact_d1 = (z / opz - ln1pz) / (z * z);
        let exact_d2 = (-z * (2.0 + 3.0 * z) / (opz * opz) + 2.0 * ln1pz) / (z * z * z);
        near(f.d1[0], exact_d1, 1e-12, "log1p_ratio exact d1");
        near(f.d2[0][0], exact_d2, 1e-11, "log1p_ratio exact d2");
    }
}

// ============================================================================
// Regression Test 8: Outward-Drift Boundary M-Matrix Stability in HV-ADI
// ============================================================================

#[test]
fn test_8_adi_outward_boundary_drift_m_matrix_stability() {
    // High sigma_I + high V_max + uniform grid (stretch_xy = 0) + coarse steps_per_year = 2
    // forces th_dt * |drift| / h >> 1 on outward boundaries (z = -z_max and y = +/- y_max).
    // Clamping outward boundary drift to homogeneous Neumann outflow keeps (I - th_dt A)
    // unconditionally an M-matrix (zero NaN / pivot breakdown / blowup).
    let stress_model = SvJyModel::new(SvJyParams::continuous(
        0.04,
        0.03,
        SvJyFactorVol::constant(0.015),
        SvJyFactorVol::constant(0.010),
        SvJyFactorVol::constant(0.12),
        0.8,
        1.0,
        1.2,
        1.0,
        SvJyCorrelation {
            rho_nr: 0.4,
            rho_ni: -0.2,
            rho_nv: -0.1,
            rho_ri: 0.2,
            rho_rv: -0.1,
            rho_iv: -0.4,
        },
    ))
    .unwrap();
    let (df5, fwd5) = flat_curve_factors(0.035, 0.012, 5.0);

    // 8a. 2D ZCIIS ADI on uniform fine grid with coarse time steps (drift_z = -0.5 * var_f * V < 0).
    let stress_2d = SvJyAdiConfig {
        n_y: 81,
        n_v: 25,
        steps_per_year: 2,
        rannacher_steps: 2,
        stretch_xy: 0.0,
        stretch_v: 0.0,
        fixed_domain: Some((0.0, 1.2, 20.0)),
        ..SvJyAdiConfig::default_2d()
    };
    let berm = SvJyBermudanZciisSwaption {
        notional: 100.0,
        strike_ratio: 1.10,
        exercise_times: vec![2.0],
        maturity_time: 5.0,
        discount_factor_tm: df5,
        forward_cpi_ratio_tm: fwd5,
        is_payer: true,
    };
    let eur_ref = stress_model
        .price_european_zciis_swaption(
            100.0,
            df5,
            2.0,
            5.0,
            fwd5,
            1.10,
            true,
            SvJyFourierConfig::cos(256, 12.0),
        )
        .unwrap()
        .npv;
    let adi_2d_px = price_bermudan_zciis_swaption_adi(&stress_model, &berm, &stress_2d).unwrap();
    assert!(
        adi_2d_px.is_finite() && adi_2d_px > 0.0 && (adi_2d_px - eur_ref).abs() < 1.0,
        "2D ADI outward-drift stress failed: adi={adi_2d_px:.6}, ref={eur_ref:.6}"
    );

    // 8b. 3D Linker ADI on uniform grid with coarse time steps (outward drift on y = +/- y_max).
    let (df3, fwd3) = flat_curve_factors(0.035, 0.012, 3.0);
    let linker = SvJyCallableFlooredLinker {
        notional: 100.0,
        maturity_time: 3.0,
        maturity_discount_factor: df3,
        maturity_forward_cpi_ratio: fwd3,
        deflation_floor_ratio: 1.0,
        accrued_at_valuation: 0.0,
        coupons: Vec::new(),
        events: Vec::new(),
    };
    let stress_3d = SvJyAdiConfig {
        n_x: 13,
        n_y: 41,
        n_v: 13,
        steps_per_year: 2,
        rannacher_steps: 2,
        stretch_xy: 0.0,
        stretch_v: 0.0,
        fixed_domain: Some((0.25, 1.0, 20.0)),
        ..SvJyAdiConfig::default()
    };
    let linker_px = price_callable_floored_linker_adi(&stress_model, &linker, 0.0, &stress_3d)
        .unwrap()
        .dirty_npv;
    let exact_bullet = 100.0 * df3 * fwd3
        + stress_model
            .price_deflation_floor(
                100.0,
                df3,
                3.0,
                3.0,
                fwd3,
                1.0,
                SvJyFourierConfig::cos(256, 12.0),
            )
            .unwrap()
            .npv;
    assert!(
        linker_px.is_finite() && linker_px > 0.0 && (linker_px - exact_bullet).abs() < 1.5,
        "3D ADI outward-drift stress failed: adi={linker_px:.6}, exact={exact_bullet:.6}"
    );
}

// ============================================================================
// Regression Test 9: Smooth MC d/d(xi_v) at xi_v = 0+, Linker Event Validation
// & MC Output Finiteness / TapeScope Rollback Guards
// ============================================================================

#[test]
fn test_9_mc_smooth_xi_v_zero_ad_linker_event_validation_and_finiteness_guards() {
    // 9a. Smooth MC d/d(xi_v) at xi_v = 0+ matches CRN right-hand FD, TapeVar, and Fourier COS!
    let (df4, fwd4) = flat_curve_factors(0.035, 0.012, 4.0);
    let rho0 = -0.60_f64;
    let mc_cfg = SvJyMcConfig {
        num_paths: 16_384,
        steps_per_year: 24,
        seed: 2026_0909,
        antithetic: true,
    };

    let m_d1 = sample_sv_jy(Dual::<1>::variable(0.0, 0), Dual::from_value(rho0));
    let mc_d1 = price_european_ratio_option_mc(
        &m_d1,
        Dual::from_value(100.0),
        0.0,
        4.0,
        4.0,
        Dual::from_value(df4),
        Dual::from_value(fwd4),
        Dual::from_value(1.0),
        false,
        mc_cfg,
    )
    .unwrap();

    // Right-hand CRN MC finite difference at xi_v = 0 -> eps (exact same RNG stream).
    let eps = 1e-4;
    let mc_0 = price_european_ratio_option_mc(
        &sample_sv_jy(0.0, rho0),
        100.0,
        0.0,
        4.0,
        4.0,
        df4,
        fwd4,
        1.0,
        false,
        mc_cfg,
    )
    .unwrap()
    .npv;
    let mc_eps = price_european_ratio_option_mc(
        &sample_sv_jy(eps, rho0),
        100.0,
        0.0,
        4.0,
        4.0,
        df4,
        fwd4,
        1.0,
        false,
        mc_cfg,
    )
    .unwrap()
    .npv;
    let mc_fd_right = (mc_eps - mc_0) / eps;

    // Exact Fourier COS d/d(xi_v) at xi_v = 0+.
    let cos_d1 = m_d1
        .price_deflation_floor(
            Dual::from_value(100.0),
            Dual::from_value(df4),
            4.0,
            4.0,
            Dual::from_value(fwd4),
            Dual::from_value(1.0),
            SvJyFourierConfig::cos(256, 12.0),
        )
        .unwrap()
        .npv;

    // Non-zero negative-rho skew sensitivity must NOT collapse to 0!
    assert!(
        cos_d1.d[0] > 0.05 && mc_d1.npv.d[0] > 0.05,
        "Expected strictly positive deflation-floor d/d(xi_v) at xi_v=0+: mc={:.6}, cos={:.6}",
        mc_d1.npv.d[0],
        cos_d1.d[0]
    );
    near(
        mc_d1.npv.d[0],
        mc_fd_right,
        2e-3,
        "MC pathwise Dual d/d(xi_v) at xi_v=0+ vs CRN FD",
    );
    near(
        mc_d1.npv.d[0],
        cos_d1.d[0],
        0.04,
        "MC pathwise Dual d/d(xi_v) at xi_v=0+ vs exact Fourier COS",
    );

    // TapeVar reverse-mode gradient at xi_v = 0+ matches Dual<1> to machine precision.
    let (tv_px, tv_grad) = TapeScope::value_and_gradient(&[0.0_f64], |vars| {
        let m_tv = sample_sv_jy(vars[0], TapeVar::from_f64(rho0));
        price_european_ratio_option_mc(
            &m_tv,
            TapeVar::from_f64(100.0),
            0.0,
            4.0,
            4.0,
            TapeVar::from_f64(df4),
            TapeVar::from_f64(fwd4),
            TapeVar::from_f64(1.0),
            false,
            mc_cfg,
        )
        .unwrap()
        .npv
    });
    near(tv_px, mc_d1.npv.val, 1e-12, "MC TapeVar primal at xi_v=0");
    near(
        tv_grad[0],
        mc_d1.npv.d[0],
        1e-10,
        "MC TapeVar d/d(xi_v) at xi_v=0+ vs Dual",
    );

    // 9b. SvJyCallableFlooredLinker::validate rejects duplicate (time, is_call) & put > call strike.
    let (df2, fwd2) = flat_curve_factors(0.035, 0.012, 2.0);
    let base_linker = SvJyCallableFlooredLinker {
        notional: 100.0,
        maturity_time: 4.0,
        maturity_discount_factor: df4,
        maturity_forward_cpi_ratio: fwd4,
        deflation_floor_ratio: 1.0,
        accrued_at_valuation: 0.0,
        coupons: Vec::new(),
        events: Vec::new(),
    };
    let make_ev = |time, is_call, strike| SvJyLinkerExerciseEvent {
        time,
        is_call,
        strike_type: SvJyLinkerStrikeType::Nominal,
        strike_price: strike,
        accrued_interest: 0.0,
        discount_factor: df2,
        forward_cpi_ratio: fwd2,
    };
    let mut dup_call = base_linker.clone();
    dup_call.events = vec![make_ev(2.0, true, 105.0), make_ev(2.0, true, 106.0)];
    assert!(matches!(
        dup_call.validate(),
        Err(SvJyInflationError::InvalidParameters(_))
    ));
    let mut dup_put = base_linker.clone();
    dup_put.events = vec![make_ev(2.0, false, 98.0), make_ev(2.0, false, 99.0)];
    assert!(matches!(
        dup_put.validate(),
        Err(SvJyInflationError::InvalidParameters(_))
    ));
    let mut inverted = base_linker.clone();
    inverted.events = vec![make_ev(2.0, true, 102.0), make_ev(2.0, false, 105.0)];
    assert!(matches!(
        inverted.validate(),
        Err(SvJyInflationError::InvalidParameters(_))
    ));
    let mut valid_collar = base_linker;
    valid_collar.events = vec![make_ev(2.0, true, 105.0), make_ev(2.0, false, 100.0)];
    assert!(valid_collar.validate().is_ok());

    // 9c. MC finiteness guard returns Err(NumericalFailure) and rolls back TapeScope cleanly.
    let (_, tape_ok) = TapeScope::value_and_gradient(&[0.5_f64], |vars| {
        let x = vars[0];
        let m_tv = sample_sv_jy(x, TapeVar::from_f64(-0.4));
        let ovf = price_european_ratio_option_mc(
            &m_tv,
            TapeVar::from_f64(1e300),
            0.0,
            4.0,
            4.0,
            TapeVar::from_f64(df4),
            TapeVar::from_f64(1e300),
            TapeVar::from_f64(1.0),
            true,
            SvJyMcConfig {
                num_paths: 16,
                steps_per_year: 4,
                seed: 42,
                antithetic: true,
            },
        );
        assert!(matches!(ovf, Err(SvJyInflationError::NumericalFailure(_))));
        x * x
    });
    near(
        tape_ok[0],
        1.0,
        1e-14,
        "TapeScope rollback after MC NumericalFailure",
    );
}

// ============================================================================
// Regression Test 10: Real-Strike Callable/Putable Linker 3D ADI vs Exact
// Closed-Form Real-Bond Option Limit, LSMC Parity, AD/OAS & LSMC Error Guards
// ============================================================================

#[test]
fn test_10_real_strike_linker_adi_closed_form_lsmc_ad_and_error_guards() {
    // 10a. Exact closed-form Gaussian real-bond call/put/collar option limit:
    //      sigma_n = sigma_I = xi_v = 0, sigma_r = 0.02, kappa_r = 0.03,
    //      zero-coupon unfloored real linker T_M = 5, exercise t_ex = 2, ATM real-par strike.
    let (r_n, r_r) = (0.035_f64, 0.012_f64);
    let t_ex = 2.0_f64;
    let t_mat = 5.0_f64;
    let sigma_r = 0.02_f64;
    let kappa_r = 0.03_f64;
    let notional = 100.0_f64;

    let zero_corr = SvJyCorrelation {
        rho_nr: 0.0,
        rho_ni: 0.0,
        rho_nv: 0.0,
        rho_ri: 0.0,
        rho_rv: 0.0,
        rho_iv: 0.0,
    };
    let pure_real_model = SvJyModel::new(SvJyParams::continuous(
        0.04,
        kappa_r,
        SvJyFactorVol::constant(0.0),
        SvJyFactorVol::constant(sigma_r),
        SvJyFactorVol::constant(0.0),
        1.0,
        1.0,
        0.0,
        1.0,
        zero_corr,
    ))
    .unwrap();

    let (df_ex, fwd_ex) = flat_curve_factors(r_n, r_r, t_ex);
    let (df_m, fwd_m) = flat_curve_factors(r_n, r_r, t_mat);
    let pr0_ex = df_ex * fwd_ex;
    let pr0_m = df_m * fwd_m;
    let fwd_real_bond = notional * (pr0_m / pr0_ex);

    // Exact Black formula for a real zero-coupon bond option with lognormal vol G_r(t_ex, T_M)*sqrt(y_r(t_ex)).
    let gr = (1.0 - (-kappa_r * (t_mat - t_ex)).exp()) / kappa_r;
    let yr = sigma_r * sigma_r * (1.0 - (-2.0 * kappa_r * t_ex).exp()) / (2.0 * kappa_r);
    let sig_p = gr * yr.sqrt();
    let exact_black_real_bond_opt = |k_real: f64, is_call: bool| -> f64 {
        let d1 = ((fwd_real_bond / k_real).ln() + 0.5 * sig_p * sig_p) / sig_p;
        let d2 = d1 - sig_p;
        if is_call {
            pr0_ex * (fwd_real_bond * d1.norm_cdf() - k_real * d2.norm_cdf())
        } else {
            pr0_ex * (k_real * (-d2).norm_cdf() - fwd_real_bond * (-d1).norm_cdf())
        }
    };

    let adi_cfg_real = SvJyAdiConfig {
        n_x: 5,
        n_y: 81,
        n_v: 5,
        steps_per_year: 24,
        rannacher_steps: 2,
        ..SvJyAdiConfig::default()
    };
    let lsmc_cfg_real = SvJyLsmcConfig {
        train_paths: 8_192,
        eval_paths: 24_576,
        steps_per_year: 24,
        seed: 2026_1001,
        antithetic: true,
    };

    let exact_bullet = notional * pr0_m;
    for &(strike_mult, label) in &[(1.0_f64, "ATM"), (0.96, "ITM-call"), (1.04, "OTM-call")] {
        let k_real = fwd_real_bond * strike_mult;
        let exact_call_embed = exact_black_real_bond_opt(k_real, true);
        let exact_put_embed = exact_black_real_bond_opt(k_real, false);
        let exact_callable = exact_bullet - exact_call_embed;
        let exact_putable = exact_bullet + exact_put_embed;

        let make_zc_linker = |is_call: bool| SvJyCallableFlooredLinker {
            notional,
            maturity_time: t_mat,
            maturity_discount_factor: df_m,
            maturity_forward_cpi_ratio: fwd_m,
            deflation_floor_ratio: 0.0,
            accrued_at_valuation: 0.0,
            coupons: Vec::new(),
            events: vec![SvJyLinkerExerciseEvent {
                time: t_ex,
                is_call,
                strike_type: SvJyLinkerStrikeType::Real,
                strike_price: k_real,
                accrued_interest: 0.0,
                discount_factor: df_ex,
                forward_cpi_ratio: fwd_ex,
            }],
        };

        let call_linker = make_zc_linker(true);
        let put_linker = make_zc_linker(false);
        let call_adi =
            price_callable_floored_linker_adi(&pure_real_model, &call_linker, 0.0, &adi_cfg_real)
                .unwrap();
        let put_adi =
            price_callable_floored_linker_adi(&pure_real_model, &put_linker, 0.0, &adi_cfg_real)
                .unwrap();

        near(
            call_adi.dirty_npv,
            exact_callable,
            0.015,
            &format!("Pure-real {label} callable ADI vs exact Black"),
        );
        near(
            -call_adi.embedded_option_value,
            exact_call_embed,
            0.015,
            &format!("Pure-real {label} embedded call ADI vs exact Black"),
        );
        near(
            put_adi.dirty_npv,
            exact_putable,
            0.015,
            &format!("Pure-real {label} putable ADI vs exact Black"),
        );
        near(
            put_adi.embedded_option_value,
            exact_put_embed,
            0.015,
            &format!("Pure-real {label} embedded put ADI vs exact Black"),
        );

        if (strike_mult - 1.0).abs() < 1e-12 {
            let call_lsmc = price_callable_floored_linker_lsmc(
                &pure_real_model,
                &call_linker,
                0.0,
                lsmc_cfg_real,
            )
            .unwrap();
            let put_lsmc = price_callable_floored_linker_lsmc(
                &pure_real_model,
                &put_linker,
                0.0,
                lsmc_cfg_real,
            )
            .unwrap();
            assert!(
                (call_lsmc.npv - call_adi.dirty_npv).abs() <= 3.5 * call_lsmc.std_error + 0.05,
                "Pure-real ATM callable ADI ({:.5}) vs LSMC ({:.5} +/- {:.5}) vs exact ({exact_callable:.5})",
                call_adi.dirty_npv,
                call_lsmc.npv,
                call_lsmc.std_error
            );
            assert!(
                (put_lsmc.npv - put_adi.dirty_npv).abs() <= 3.5 * put_lsmc.std_error + 0.05,
                "Pure-real ATM putable ADI ({:.5}) vs LSMC ({:.5} +/- {:.5}) vs exact ({exact_putable:.5})",
                put_adi.dirty_npv,
                put_lsmc.npv,
                put_lsmc.std_error
            );
        }
    }

    // Simultaneous Real collar (call at 1.03*F, put at 0.97*F) matches exact Black collar.
    let k_c = fwd_real_bond * 1.03;
    let k_p = fwd_real_bond * 0.97;
    let exact_collar =
        exact_bullet - exact_black_real_bond_opt(k_c, true) + exact_black_real_bond_opt(k_p, false);
    let collar_linker = SvJyCallableFlooredLinker {
        notional,
        maturity_time: t_mat,
        maturity_discount_factor: df_m,
        maturity_forward_cpi_ratio: fwd_m,
        deflation_floor_ratio: 0.0,
        accrued_at_valuation: 0.0,
        coupons: Vec::new(),
        events: vec![
            SvJyLinkerExerciseEvent {
                time: t_ex,
                is_call: true,
                strike_type: SvJyLinkerStrikeType::Real,
                strike_price: k_c,
                accrued_interest: 0.0,
                discount_factor: df_ex,
                forward_cpi_ratio: fwd_ex,
            },
            SvJyLinkerExerciseEvent {
                time: t_ex,
                is_call: false,
                strike_type: SvJyLinkerStrikeType::Real,
                strike_price: k_p,
                accrued_interest: 0.0,
                discount_factor: df_ex,
                forward_cpi_ratio: fwd_ex,
            },
        ],
    };
    let collar_adi =
        price_callable_floored_linker_adi(&pure_real_model, &collar_linker, 0.0, &adi_cfg_real)
            .unwrap();
    near(
        collar_adi.dirty_npv,
        exact_collar,
        0.015,
        "Pure-real simultaneous collar ADI vs exact Black",
    );

    // 10b. Full 4-factor SV-JY model (sigma_r = 0.015 > 0, sigma_n, sigma_I, xi_v > 0, full corr)
    //      coupon-bearing floored Bermudan Real callable & putable linker: ADI vs LSMC parity!
    let full_sv_model = SvJyModel::new(SvJyParams::continuous(
        0.05,
        0.035,
        SvJyFactorVol::constant(0.008),
        SvJyFactorVol::constant(0.015),
        SvJyFactorVol::constant(0.024),
        1.15,
        1.0,
        0.55,
        1.0,
        SvJyCorrelation {
            rho_nr: 0.50,
            rho_ni: -0.18,
            rho_nv: -0.12,
            rho_ri: 0.22,
            rho_rv: -0.10,
            rho_iv: -0.45,
        },
    ))
    .unwrap();
    let coupons_4y: Vec<SvJyLinkerCoupon<f64>> = (1..=4)
        .map(|y| {
            let t = y as f64;
            let (df, fwd) = flat_curve_factors(0.036, 0.012, t);
            SvJyLinkerCoupon {
                payment_time: t,
                accrual_fraction: 1.0,
                real_coupon_rate: 0.02,
                discount_factor: df,
                forward_cpi_ratio: fwd,
            }
        })
        .collect();
    let (df4, fwd4) = flat_curve_factors(0.036, 0.012, 4.0);
    let mut sv_real_call = SvJyCallableFlooredLinker {
        notional: 100.0,
        maturity_time: 4.0,
        maturity_discount_factor: df4,
        maturity_forward_cpi_ratio: fwd4,
        deflation_floor_ratio: 1.0,
        accrued_at_valuation: 0.0,
        coupons: coupons_4y,
        events: Vec::new(),
    };
    let mut sv_real_put = sv_real_call.clone();
    for &te in &[1.0, 2.0, 3.0] {
        let (dfe, fwde) = flat_curve_factors(0.036, 0.012, te);
        sv_real_call.events.push(SvJyLinkerExerciseEvent {
            time: te,
            is_call: true,
            strike_type: SvJyLinkerStrikeType::Real,
            strike_price: 101.0,
            accrued_interest: 0.0,
            discount_factor: dfe,
            forward_cpi_ratio: fwde,
        });
        sv_real_put.events.push(SvJyLinkerExerciseEvent {
            time: te,
            is_call: false,
            strike_type: SvJyLinkerStrikeType::Real,
            strike_price: 100.5,
            accrued_interest: 0.0,
            discount_factor: dfe,
            forward_cpi_ratio: fwde,
        });
    }
    let adi_3d_sv = SvJyAdiConfig {
        n_x: 15,
        n_y: 35,
        n_v: 13,
        steps_per_year: 14,
        ..SvJyAdiConfig::default()
    };
    let lsmc_3d_sv = SvJyLsmcConfig {
        train_paths: 8_192,
        eval_paths: 16_384,
        steps_per_year: 24,
        seed: 2026_1002,
        antithetic: true,
    };
    let sv_call_adi =
        price_callable_floored_linker_adi(&full_sv_model, &sv_real_call, 0.0, &adi_3d_sv).unwrap();
    let sv_put_adi =
        price_callable_floored_linker_adi(&full_sv_model, &sv_real_put, 0.0, &adi_3d_sv).unwrap();
    let sv_call_lsmc =
        price_callable_floored_linker_lsmc(&full_sv_model, &sv_real_call, 0.0, lsmc_3d_sv).unwrap();
    let sv_put_lsmc =
        price_callable_floored_linker_lsmc(&full_sv_model, &sv_real_put, 0.0, lsmc_3d_sv).unwrap();
    // Also check single-exercise (t=2) 4F SV-JY Real callable & putable ADI vs LSMC!
    let mut sv_real_call_1 = sv_real_call.clone();
    sv_real_call_1.events = vec![sv_real_call.events[1]];
    let mut sv_real_put_1 = sv_real_put.clone();
    sv_real_put_1.events = vec![sv_real_put.events[1]];
    let sv_call1_adi =
        price_callable_floored_linker_adi(&full_sv_model, &sv_real_call_1, 0.0, &adi_3d_sv)
            .unwrap();
    let sv_put1_adi =
        price_callable_floored_linker_adi(&full_sv_model, &sv_real_put_1, 0.0, &adi_3d_sv).unwrap();
    let sv_call1_lsmc =
        price_callable_floored_linker_lsmc(&full_sv_model, &sv_real_call_1, 0.0, lsmc_3d_sv)
            .unwrap();
    let sv_put1_lsmc =
        price_callable_floored_linker_lsmc(&full_sv_model, &sv_real_put_1, 0.0, lsmc_3d_sv)
            .unwrap();
    assert!(
        (sv_call1_lsmc.npv - sv_call1_adi.dirty_npv).abs() <= 3.5 * sv_call1_lsmc.std_error + 0.05,
        "4F SV-JY 1-date Real callable ADI ({:.4}) vs LSMC ({:.4} +/- {:.4})",
        sv_call1_adi.dirty_npv,
        sv_call1_lsmc.npv,
        sv_call1_lsmc.std_error
    );
    assert!(
        (sv_put1_lsmc.npv - sv_put1_adi.dirty_npv).abs() <= 3.5 * sv_put1_lsmc.std_error + 0.05,
        "4F SV-JY 1-date Real putable ADI ({:.4}) vs LSMC ({:.4} +/- {:.4})",
        sv_put1_adi.dirty_npv,
        sv_put1_lsmc.npv,
        sv_put1_lsmc.std_error
    );
    assert!(
        sv_call_adi.dirty_npv < sv_call_adi.bullet_dirty_npv
            && sv_call_adi.bullet_dirty_npv < sv_put_adi.dirty_npv
    );
    assert!(
        (sv_call_lsmc.npv - sv_call_adi.dirty_npv).abs() <= 4.0 * sv_call_lsmc.std_error + 0.25,
        "4F SV-JY Bermudan Real callable ADI ({:.4}) vs LSMC ({:.4} +/- {:.4})",
        sv_call_adi.dirty_npv,
        sv_call_lsmc.npv,
        sv_call_lsmc.std_error
    );
    assert!(
        (sv_put_lsmc.npv - sv_put_adi.dirty_npv).abs() <= 4.0 * sv_put_lsmc.std_error + 0.25,
        "4F SV-JY Bermudan Real putable ADI ({:.4}) vs LSMC ({:.4} +/- {:.4})",
        sv_put_adi.dirty_npv,
        sv_put_lsmc.npv,
        sv_put_lsmc.std_error
    );

    // 10c. Dual<2> / Dual2<1> / TapeVar AD & 1D-IFT OAS/OAD/OAC parity for Real callable linker with sigma_r > 0.
    let adi_ad_real = SvJyAdiConfig {
        n_x: 11,
        n_y: 25,
        n_v: 11,
        steps_per_year: 10,
        smooth_exercise_eps: 0.0,
        fixed_domain: Some((0.15, 0.45, 5.0)),
        ..SvJyAdiConfig::default()
    };
    let eval_real_call_f64 = |sr: f64, k: f64| -> f64 {
        let mut mp = full_sv_model.params().clone();
        mp.sigma_r = SvJyFactorVol::constant(sr);
        let m = SvJyModel::new(mp).unwrap();
        let mut l = sv_real_call.clone();
        l.events[1].strike_price = k;
        price_callable_floored_linker_adi(&m, &l, 0.0, &adi_ad_real)
            .unwrap()
            .dirty_npv
    };
    let mut mp_d2 = full_sv_model.params().map_scalars(Dual::<2>::from_value);
    mp_d2.sigma_r = SvJyFactorVol::constant(Dual::<2>::variable(0.015, 0));
    let m_d2 = SvJyModel::new(mp_d2).unwrap();
    let mut l_d2 = sv_real_call.map_scalars(Dual::<2>::from_value);
    l_d2.events[1].strike_price = Dual::<2>::variable(101.0, 1);
    let val_d2 =
        price_callable_floored_linker_adi(&m_d2, &l_d2, Dual::from_value(0.0), &adi_ad_real)
            .unwrap()
            .dirty_npv;

    let h_sr = 1e-7;
    let h_k = 1e-4;
    let fd_sr = (eval_real_call_f64(0.015 + h_sr, 101.0) - eval_real_call_f64(0.015 - h_sr, 101.0))
        / (2.0 * h_sr);
    let fd_k = (eval_real_call_f64(0.015, 101.0 + h_k) - eval_real_call_f64(0.015, 101.0 - h_k))
        / (2.0 * h_k);
    near(
        val_d2.d[0],
        fd_sr,
        1e-5,
        "Real callable ADI Dual dV/d(sigma_r) vs FD",
    );
    near(
        val_d2.d[1],
        fd_k,
        1e-5,
        "Real callable ADI Dual dV/dK vs FD",
    );

    let (tv_val, tv_grad) = TapeScope::value_and_gradient(&[0.015, 101.0], |vars| {
        let mut mp_tv = full_sv_model.params().map_scalars(TapeVar::from_f64);
        mp_tv.sigma_r = SvJyFactorVol::constant(vars[0]);
        let m_tv = SvJyModel::new(mp_tv).unwrap();
        let mut l_tv = sv_real_call.map_scalars(TapeVar::from_f64);
        l_tv.events[1].strike_price = vars[1];
        price_callable_floored_linker_adi(&m_tv, &l_tv, TapeVar::from_f64(0.0), &adi_ad_real)
            .unwrap()
            .dirty_npv
    });
    near(
        tv_val,
        val_d2.val,
        1e-12,
        "Real callable ADI TapeVar primal vs Dual",
    );
    near(
        tv_grad[0],
        val_d2.d[0],
        1e-10,
        "Real callable ADI TapeVar vs Dual d/d(sigma_r)",
    );
    near(
        tv_grad[1],
        val_d2.d[1],
        1e-10,
        "Real callable ADI TapeVar vs Dual d/dK",
    );

    // 1D-IFT OAS/OAD/OAC with hard exercise (`smooth_exercise_eps = 0.0` is C^inf via Black kernel!).
    let true_oas = 0.0065_f64;
    let target_px =
        price_callable_floored_linker_adi(&full_sv_model, &sv_real_call, true_oas, &adi_ad_real)
            .unwrap()
            .dirty_npv;
    let oas_rep =
        solve_callable_floored_linker_oas(&full_sv_model, &sv_real_call, target_px, &adi_ad_real)
            .unwrap();
    near(oas_rep.oas, true_oas, 1e-10, "Real callable OAS recovery");
    let hs = 1e-5;
    let p_up = price_callable_floored_linker_adi(
        &full_sv_model,
        &sv_real_call,
        true_oas + hs,
        &adi_ad_real,
    )
    .unwrap()
    .dirty_npv;
    let p_dn = price_callable_floored_linker_adi(
        &full_sv_model,
        &sv_real_call,
        true_oas - hs,
        &adi_ad_real,
    )
    .unwrap()
    .dirty_npv;
    let oad_fd = -(p_up - p_dn) / (2.0 * hs * target_px);
    let oac_fd = (p_up - 2.0 * target_px + p_dn) / (hs * hs * target_px);
    near(oas_rep.oad, oad_fd, 2e-5, "Real callable OAD vs central FD");
    near(oas_rep.oac, oac_fd, 5e-3, "Real callable OAC vs central FD");

    // 1D-IFT Dual2<1> & TapeVar sensitivities of OAS wrt target dirty price on Real callable linker.
    let m_oas_d2 = full_sv_model.map_scalars(Dual2::<1>::from_value);
    let l_oas_d2 = sv_real_call.map_scalars(Dual2::<1>::from_value);
    let oas_d2 = solve_callable_floored_linker_oas(
        &m_oas_d2,
        &l_oas_d2,
        Dual2::<1>::variable(target_px, 0),
        &adi_ad_real,
    )
    .unwrap();
    let hp = 1e-3;
    let s_up = solve_callable_floored_linker_oas(
        &full_sv_model,
        &sv_real_call,
        target_px + hp,
        &adi_ad_real,
    )
    .unwrap()
    .oas;
    let s_dn = solve_callable_floored_linker_oas(
        &full_sv_model,
        &sv_real_call,
        target_px - hp,
        &adi_ad_real,
    )
    .unwrap()
    .oas;
    let fd_ds_dp = (s_up - s_dn) / (2.0 * hp);
    let fd_d2s_dp2 = (s_up - 2.0 * true_oas + s_dn) / (hp * hp);
    near(
        oas_d2.oas.d1[0],
        fd_ds_dp,
        1e-6,
        "Real callable 1D-IFT Dual2 d(OAS)/dP vs FD",
    );
    near(
        oas_d2.oas.d2[0][0],
        fd_d2s_dp2,
        1e-5,
        "Real callable 1D-IFT Dual2 d2(OAS)/dP2 vs FD",
    );
    let (tv_oas, tv_oas_g) = TapeScope::value_and_gradient(&[target_px], |vars| {
        let m_tv = full_sv_model.map_scalars(TapeVar::from_f64);
        let l_tv = sv_real_call.map_scalars(TapeVar::from_f64);
        solve_callable_floored_linker_oas(&m_tv, &l_tv, vars[0], &adi_ad_real)
            .unwrap()
            .oas
    });
    near(tv_oas, true_oas, 1e-10, "Real callable TapeVar OAS primal");
    near(
        tv_oas_g[0],
        oas_d2.oas.d1[0],
        1e-10,
        "Real callable TapeVar vs Dual2 d(OAS)/dP",
    );

    // 10d. Strict error propagation on LSMC swaption overflow (no silent `.unwrap_or(0.0)` masking).
    let overflow_model = SvJyModel::new(SvJyParams::continuous(
        0.04,
        0.03,
        SvJyFactorVol::constant(50.0),
        SvJyFactorVol::constant(50.0),
        SvJyFactorVol::constant(0.02),
        1.0,
        1.0,
        0.2,
        1.0,
        zero_corr,
    ))
    .unwrap();
    let (df2, fwd2) = flat_curve_factors(0.035, 0.012, 2.0);
    let (df5, fwd5) = flat_curve_factors(0.035, 0.012, 5.0);
    let lsmc_ovf_cfg = SvJyLsmcConfig {
        train_paths: 64,
        eval_paths: 64,
        steps_per_year: 8,
        seed: 2026_1004,
        antithetic: true,
    };
    for &is_payer in &[false, true] {
        let zciis_ovf = SvJyBermudanZciisSwaption {
            notional: 100.0,
            strike_ratio: 1.10,
            exercise_times: vec![2.0],
            maturity_time: 5.0,
            discount_factor_tm: df5,
            forward_cpi_ratio_tm: fwd5,
            is_payer,
        };
        assert!(
            matches!(
                price_bermudan_zciis_swaption_lsmc(
                    &overflow_model,
                    &zciis_ovf,
                    &[df2],
                    &[fwd2],
                    lsmc_ovf_cfg,
                ),
                Err(SvJyInflationError::NumericalFailure(_))
            ),
            "expected ZCIIS LSMC overflow (is_payer={is_payer}) to return NumericalFailure"
        );
    }
    let yyiis_times = vec![0.0, 1.0, 2.0, 3.0];
    let (yy_dfs, yy_fwds): (Vec<f64>, Vec<f64>) = yyiis_times
        .iter()
        .map(|&t| flat_curve_factors(0.035, 0.012, t))
        .unzip();
    let yyiis_ovf = SvJyBermudanYyiisSwaption {
        notional: 100.0,
        fixed_rate: 0.02,
        period_times: yyiis_times,
        exercise_period_indices: vec![1, 2],
        nominal_discounts: yy_dfs,
        forward_cpi_ratios: yy_fwds,
        is_payer: false,
    };
    assert!(matches!(
        price_bermudan_yyiis_swaption_lsmc(&overflow_model, &yyiis_ovf, lsmc_ovf_cfg),
        Err(SvJyInflationError::NumericalFailure(_))
    ));

    // 10e. Aligned `1e-11` exercise/period spacing guards in Bermudan ZCIIS & YYIIS validators.
    let close_zciis = SvJyBermudanZciisSwaption {
        notional: 100.0,
        strike_ratio: 1.10,
        exercise_times: vec![2.0, 2.0 + 5e-12],
        maturity_time: 5.0,
        discount_factor_tm: df5,
        forward_cpi_ratio_tm: fwd5,
        is_payer: true,
    };
    assert!(matches!(
        close_zciis.validate(),
        Err(SvJyInflationError::InvalidDates)
    ));
    let mut close_yyiis = yyiis_ovf;
    close_yyiis.period_times = vec![0.0, 1.0, 1.0 + 5e-12, 3.0];
    assert!(matches!(
        close_yyiis.validate(),
        Err(SvJyInflationError::InvalidDates)
    ));

    // 10f. Grid-regularized ZrConditionalProjection stability & AD continuity as xi_v -> 0+ and
    //      sigma_n -> 0+, plus rejection of non-positive dirty strike (strike + accrued <= 0).
    let make_sv_model = |xi_v: f64, sigma_n: f64| {
        SvJyModel::new(SvJyParams::continuous(
            0.05,
            0.035,
            SvJyFactorVol::constant(sigma_n),
            SvJyFactorVol::constant(0.015),
            SvJyFactorVol::constant(0.024),
            1.15,
            1.0,
            xi_v,
            1.0,
            SvJyCorrelation {
                rho_nr: 0.50,
                rho_ni: -0.18,
                rho_nv: -0.12,
                rho_ri: 0.22,
                rho_rv: -0.10,
                rho_iv: -0.45,
            },
        ))
        .unwrap()
    };
    let adi_reg_cfg = SvJyAdiConfig {
        n_x: 11,
        n_y: 25,
        n_v: 9,
        steps_per_year: 8,
        ..SvJyAdiConfig::default()
    };
    let tiny_xi_call = price_callable_floored_linker_adi(
        &make_sv_model(1e-5, 0.008),
        &sv_real_call,
        0.0,
        &adi_reg_cfg,
    )
    .expect("tiny xi_v = 1e-5 must not overflow ZrConditionalProjection");
    let zero_xi_call = price_callable_floored_linker_adi(
        &make_sv_model(0.0, 0.008),
        &sv_real_call,
        0.0,
        &adi_reg_cfg,
    )
    .expect("xi_v = 0.0 Real callable linker must succeed");
    assert!(
        (tiny_xi_call.dirty_npv - zero_xi_call.dirty_npv).abs() < 1e-3,
        "xi_v -> 0+ continuity broken: tiny={} vs zero={}",
        tiny_xi_call.dirty_npv,
        zero_xi_call.dirty_npv
    );
    let tiny_sn_call = price_callable_floored_linker_adi(
        &make_sv_model(0.55, 1e-8),
        &sv_real_call,
        0.0,
        &adi_reg_cfg,
    )
    .expect("tiny sigma_n = 1e-8 must not overflow ZrConditionalProjection");
    assert!(tiny_sn_call.dirty_npv.is_finite() && tiny_sn_call.dirty_npv > 0.0);

    // Smooth AD w.r.t. xi_v near 0+ (no rank-drop discontinuity).
    let eps_xi = 1e-3_f64;
    let h_xi = 2e-4_f64;
    let d_model = SvJyModel::new(SvJyParams::continuous(
        Dual::<1>::from_value(0.05),
        Dual::<1>::from_value(0.035),
        SvJyFactorVol::constant(Dual::<1>::from_value(0.008)),
        SvJyFactorVol::constant(Dual::<1>::from_value(0.015)),
        SvJyFactorVol::constant(Dual::<1>::from_value(0.024)),
        Dual::<1>::from_value(1.15),
        Dual::<1>::from_value(1.0),
        Dual::<1>::variable(eps_xi, 0),
        Dual::<1>::from_value(1.0),
        SvJyCorrelation {
            rho_nr: Dual::<1>::from_value(0.50),
            rho_ni: Dual::<1>::from_value(-0.18),
            rho_nv: Dual::<1>::from_value(-0.12),
            rho_ri: Dual::<1>::from_value(0.22),
            rho_rv: Dual::<1>::from_value(-0.10),
            rho_iv: Dual::<1>::from_value(-0.45),
        },
    ))
    .unwrap();
    let sv_real_call_d = sv_real_call.map_scalars(Dual::<1>::from_value);
    let ad_xi = price_callable_floored_linker_adi(
        &d_model,
        &sv_real_call_d,
        Dual::<1>::zero(),
        &adi_reg_cfg,
    )
    .unwrap()
    .dirty_npv
    .d[0];
    let fd_xi = (price_callable_floored_linker_adi(
        &make_sv_model(eps_xi + h_xi, 0.008),
        &sv_real_call,
        0.0,
        &adi_reg_cfg,
    )
    .unwrap()
    .dirty_npv
        - price_callable_floored_linker_adi(
            &make_sv_model(eps_xi - h_xi, 0.008),
            &sv_real_call,
            0.0,
            &adi_reg_cfg,
        )
        .unwrap()
        .dirty_npv)
        / (2.0 * h_xi);
    near(
        ad_xi,
        fd_xi,
        1e-3,
        "Dual dV/d(xi_v) vs central FD near xi_v = 1e-3",
    );

    // Non-positive dirty strike (strike_price + accrued_interest <= 0) must be rejected without
    // recording any AD tape ops on TapeVar.
    let mut bad_dirty = sv_real_call.clone();
    bad_dirty.events[0].accrued_interest = -bad_dirty.events[0].strike_price;
    assert!(matches!(
        bad_dirty.validate(),
        Err(SvJyInflationError::InvalidParameters(_))
    ));
    {
        let _guard = TapeScope::guard();
        let mut bad_tv = bad_dirty.map_scalars(TapeVar::from_f64);
        bad_tv.events[0].strike_price = TapeScope::with_active(|t| t.input(101.0));
        let before_ops = TapeScope::with_active(|t| t.len());
        assert!(matches!(
            bad_tv.validate(),
            Err(SvJyInflationError::InvalidParameters(_))
        ));
        assert_eq!(TapeScope::with_active(|t| t.len()), before_ops);
    }
}

#[test]
fn conditional_correlation_bounds_handle_nearly_identical_rate_factors() {
    let almost_one = 1_f64.next_down();
    let rates = SvJyCorrelation {
        rho_nr: almost_one,
        rho_ni: 0.,
        rho_ri: 0.,
        rho_nv: 0.,
        rho_rv: 0.,
        rho_iv: 0.,
    };
    assert_eq!(rates.admissible_rho_iv_bounds().unwrap(), (-1., 1.));
    let coupled = SvJyCorrelation {
        rho_ri: 1e-8,
        rho_rv: 1e-8,
        ..rates
    };
    // Both CPI and variance have the same exposure to the orthogonal
    // component of the real rate, so their projected variance is shared.
    let shared = 1e-16 / ((1. - almost_one) * (1. + almost_one));
    let (lo, hi) = coupled.admissible_rho_iv_bounds().unwrap();
    near(lo, 2. * shared - 1., 3e-16, "conditional lower bound");
    near(hi, 1., 3e-16, "conditional upper bound");
    coupled.validate().unwrap();
    let narrow = SvJyCorrelation {
        rho_nr: 0.,
        rho_nv: almost_one,
        ..rates
    };
    let sd = ((1. - almost_one) * (1. + almost_one)).sqrt();
    assert_eq!(narrow.admissible_rho_iv_bounds().unwrap(), (-sd, sd));
    let singular = SvJyCorrelation {
        rho_nr: 1.,
        ..rates
    };
    singular.validate().unwrap();
    assert!(singular.admissible_rho_iv_bounds().is_err());
}

#[test]
fn inconsistent_fourth_driver_is_rejected_even_when_all_triples_are_psd() {
    let impossible = SvJyCorrelation {
        rho_nr: 1_f64.next_down(),
        rho_ni: 0.,
        rho_ri: 1e-8,
        rho_nv: 0.,
        rho_rv: 1e-8,
        rho_iv: -0.5,
    };
    assert!(matches!(
        impossible.validate(),
        Err(SvJyInflationError::NonPsdCorrelation)
    ));
}

#[test]
fn fisher_identity_and_variance_mean_preserve_small_positive_inputs() {
    let mut p = deterministic_sv_jy().params().clone();
    p.v0 = 1e-20;
    p.theta_v = 1.;
    p.kappa_v = 0.;
    let frozen = SvJyModel::new(p.clone()).unwrap();
    assert_eq!(frozen.expected_variance(1.), p.v0);
    p.kappa_v = 1e-20;
    let model = SvJyModel::new(p).unwrap();
    near(
        model.expected_variance(1.),
        2e-20,
        1e-35,
        "small variance drift",
    );
    near(
        model.real_discount_factor(2., 1e308, 1e308),
        2.,
        1e-15,
        "Fisher scale",
    );
}

#[test]
fn conditional_covariance_keeps_small_pivots_and_perfect_pairs() {
    let identity = SvJyCorrelation {
        rho_nr: 0.,
        rho_nv: 0.,
        rho_rv: 0.,
        rho_ni: 0.,
        rho_ri: 0.,
        rho_iv: 0.,
    };
    for sign in [1., -1.] {
        let pair = SvJyCorrelation {
            rho_nr: sign,
            rho_ri: 1e-8,
            ..identity
        };
        assert!(matches!(
            pair.validate(),
            Err(SvJyInflationError::NonPsdCorrelation)
        ));
        SvJyCorrelation {
            rho_ni: sign * pair.rho_ri,
            ..pair
        }
        .validate()
        .unwrap();
    }
    let near_one = 1_f64.next_down();
    let impossible = SvJyCorrelation {
        rho_nr: near_one,
        rho_ri: 2e-8,
        ..identity
    };
    assert!(matches!(
        impossible.validate(),
        Err(SvJyInflationError::NonPsdCorrelation)
    ));
    SvJyCorrelation {
        rho_nr: near_one,
        rho_ni: 0.032,
        rho_ri: 0.03200001489352984,
        ..identity
    }
    .validate()
    .unwrap();
    for corr in [
        SvJyCorrelation {
            rho_nv: near_one,
            rho_nr: 1e-8,
            ..identity
        },
        SvJyCorrelation {
            rho_rv: near_one,
            rho_ri: -1e-8,
            ..identity
        },
        SvJyCorrelation {
            rho_iv: near_one,
            ..identity
        },
        SvJyCorrelation {
            rho_nr: near_one,
            rho_ri: 1e-8,
            ..identity
        },
        SvJyCorrelation {
            rho_nr: near_one,
            rho_ri: 1e-8,
            rho_rv: 1e-8,
            rho_iv: -0.08,
            ..identity
        },
        SvJyCorrelation {
            rho_nr: near_one,
            rho_ri: 1.3e-8,
            rho_rv: 1.3e-8,
            rho_iv: 0.55,
            ..identity
        },
        // The real and nominal rates can be nearly collinear *after*
        // conditioning, even when their raw correlation is moderate.
        SvJyCorrelation {
            rho_nr: -0.6638367176906169,
            rho_ni: 0.13729168699187477,
            rho_ri: 0.5748711964599832,
            rho_nv: -0.2,
            rho_rv: -0.6,
            rho_iv: -0.9,
        },
        SvJyCorrelation {
            rho_nr: -1.4901161193847655e-8,
            rho_ni: 0.599999998807907,
            rho_ri: 0.08000001126811582,
            rho_nv: -near_one,
            rho_rv: 0.,
            rho_iv: -0.6,
        },
    ] {
        corr.validate().unwrap();
        let l = corr.conditional_cholesky_3x3();
        let r = corr.matrix();
        for i in 0..3 {
            for j in 0..=i {
                let actual = (0..3).map(|k| l[i][k] * l[j][k]).sum::<f64>();
                let expected = (-r[i][3]).mul_add(r[j][3], r[i][j]);
                near(
                    actual,
                    expected,
                    8. * f64::EPSILON * expected.abs(),
                    "conditional covariance",
                );
            }
        }
    }
    let mut corr = identity.map_scalars(Dual2::<1>::from_value);
    corr.rho_nv = Dual2::from_value(near_one);
    corr.rho_nr = Dual2::variable(1e-8, 0);
    let l = corr.conditional_cholesky_3x3();
    let cov = l[0][0] * l[1][0];
    assert_eq!((cov.d1, cov.d2), ([1.], [[0.]]));
}

fn pure_cpi(sigma: f64, xi: f64) -> SvJyModel<f64> {
    let mut p = deterministic_sv_jy().params().clone();
    p.sigma_i = SvJyFactorVol::constant(sigma);
    p.xi_v = xi;
    SvJyModel::new(p).unwrap()
}

#[test]
fn riccati_keeps_positive_observation_and_volatility_intervals() {
    let mut p = pure_cpi(0., 0.).params().clone();
    p.sigma_i = SvJyFactorVol::piecewise(vec![1., 1_f64.next_up()], vec![0., 0.02, 0.]);
    let adjacent = SvJyModel::new(p).unwrap();
    for (model, t, period) in [
        (pure_cpi(0.02, 0.), 1e-16, 1e-16),
        (adjacent, 2., f64::EPSILON),
    ] {
        let value = model
            .price_zc_cpi_option(1., 1., t, t, 1., 1., true, SvJyFourierConfig::default())
            .unwrap()
            .npv;
        near(
            value / (0.02 * period.sqrt()),
            std::f64::consts::TAU.sqrt().recip(),
            1e-14,
            "one short CPI volatility bucket",
        );
    }
}

#[test]
fn tiny_cpi_volatility_retains_gaussian_and_stochastic_time_value() {
    let c = Dual2::<1>::from_value;
    for cfg in [SvJyFourierConfig::default(), SvJyFourierConfig::lewis(32)] {
        let mut p = pure_cpi(0., 0.).params().map_scalars(c);
        p.sigma_i = SvJyFactorVol::constant(Dual2::variable(1e-12, 0));
        let gaussian = SvJyModel::new(p).unwrap();
        let price = gaussian
            .price_zc_cpi_option(c(1.), c(1.), 1., 1., c(1.), c(1.), true, cfg)
            .unwrap()
            .npv;
        let phi0 = std::f64::consts::TAU.sqrt().recip();
        near(
            price.val / 1e-12,
            phi0,
            1e-14,
            "Gaussian ATM price / volatility",
        );
        near(price.d1[0], phi0, 1e-14, "Gaussian ATM vega");
        // With independent variance A=∫Vdt, the conditional ATM call is
        // erf(σ√A/√8). Independent integration of the CIR Laplace transform
        // gives E[√A]=0.9970397336472989, E[A^(3/2)]=1.008883939210552.
        for sigma in [1e-4, 1e-8, 1e-12] {
            let model = pure_cpi(sigma, 0.4);
            let value = model
                .price_zc_cpi_option(1., 1., 1., 1., 1., 1., true, cfg)
                .unwrap()
                .npv;
            let target =
                phi0 * (0.997_039_733_647_298_9 - 1.008_883_939_210_552 * sigma * sigma / 24.);
            near(
                value / sigma,
                target,
                4e-12,
                "CIR mixture ATM price / volatility",
            );
        }
        let floor = pure_cpi(0., 0.)
            .price_yoy_optionlet(1e20, 1., 1., 0., 1., 1., 1., 1e-20, false, cfg)
            .unwrap();
        assert_eq!(floor.npv, 1.);
    }
}

#[test]
fn remote_cpi_strikes_preserve_parity_and_moderate_strike_risk() {
    let mut p = pure_cpi(1e-4, 0.4).params().clone();
    p.corr.rho_iv = -0.35;
    let m = SvJyModel::new(p).unwrap();
    let gaussian = pure_cpi(1e-4, 0.);
    for cfg in [SvJyFourierConfig::default(), SvJyFourierConfig::lewis(32)] {
        let price = |strike, call| {
            m.price_zc_cpi_option(1., 1., 1., 1., 1., strike, call, cfg)
                .unwrap()
                .npv
        };
        for side in [-1., 1.] {
            let call = side > 0.;
            for z in [15.99, 16.01, 100., 500.] {
                let k = f64::exp(side * z * 1e-4);
                near(price(k, call), 0., 1e-14, "far OTM time value");
                near(
                    price(k, true) - price(k, false),
                    1. - k,
                    2e-14,
                    "wing parity",
                );
            }
            // The analytic Gaussian branch retains representable remote tails.
            let k = f64::exp(side * 20. * 1e-4);
            assert!(
                gaussian
                    .price_zc_cpi_option(1., 1., 1., 1., 1., k, call, cfg)
                    .unwrap()
                    .npv
                    > 0.
            );
            let k = f64::exp(side * 1.8e-4);
            let h = 1e-8;
            let dk = (price(k + h, call) - price(k - h, call)) / (2. * h);
            let c = Dual::<1>::from_value;
            let active = m
                .map_scalars(c)
                .price_zc_cpi_option(c(1.), c(1.), 1., 1., c(1.), Dual::variable(k, 0), call, cfg)
                .unwrap()
                .npv;
            near(active.d[0], dk, 2e-8, "moderate strike risk");
        }
    }
}

fn one_cpi_vol_config() -> SvJyCalibrationConfig {
    SvJyCalibrationConfig {
        calibrate_xi_v: false,
        calibrate_rho_iv: false,
        calibrate_kappa_v: false,
        ..Default::default()
    }
}

fn atm_cpi_quote<T: Real>(notional: T, market_price: T, weight: f64) -> SvJyCalibrationQuote<T> {
    SvJyCalibrationQuote {
        instrument: SvJyCalibrationInstrument::ZcCpiOption {
            notional,
            discount_factor: T::one(),
            t_obs: 1.,
            t_pay: 1.,
            forward_cpi_ratio: T::one(),
            strike_ratio: T::one(),
            is_call: true,
        },
        market_price,
        weight,
    }
}

#[test]
fn nested_cpi_smile_risk_matches_the_inverse_atm_black_premium() {
    type J = ql_ad::Jet1<Dual2<1>>;
    let initial = pure_cpi(0.02, 0.).map_scalars(J::from_f64);
    let sigma = 0.03;
    let premium = Real::erf(sigma / 8_f64.sqrt());
    let vega = Real::norm_pdf(0.5 * sigma);
    let q = atm_cpi_quote(J::one(), J::variable(Dual2::variable(premium, 0)), 1.);
    let report = calibrate_sv_jy_smile(&initial, &[q], &one_cpi_vol_config()).unwrap();
    let vol = report.model.params().sigma_i.sigmas[0];
    near(
        vol.dv.d2[0][0] * vega.powi(3),
        0.25 + sigma * sigma / 8.,
        1e-10,
        "inverse third derivative",
    );
    near(report.residuals[0].dv.d2[0][0], 0., 1e-10, "repricing");
}

#[test]
fn cpi_calibration_is_invariant_to_quote_and_cash_units() {
    let c = Dual2::<1>::from_value;
    let initial = pure_cpi(0.02, 0.).map_scalars(c);
    let sigma = 0.03;
    let unit = Real::erf(sigma / 8_f64.sqrt());
    let vega = Real::norm_pdf(0.5 * sigma);
    for (n, weight) in [(1., 1.), (1., 1e-17), (1., 1e170), (1e-8, 1.), (1e8, 1.)] {
        let q = atm_cpi_quote(c(n), Dual2::variable(unit * n, 0), weight);
        let report = calibrate_sv_jy_smile(&initial, &[q], &one_cpi_vol_config()).unwrap();
        let vol = report.model.params().sigma_i.sigmas[0];
        near(vol.val, sigma, 2e-13, "fitted volatility");
        near(vol.d1[0] * n, 1. / vega, 2e-11, "inverse vega");
        near(
            vol.d2[0][0] * n * n,
            sigma / (4. * vega * vega),
            2e-10,
            "inverse curvature",
        );
        near(
            report.sensitivity.jacobian_dtheta_dq()[(0, 0)] * n,
            1. / vega,
            2e-11,
            "quote sensitivity",
        );
        assert_eq!(report.rmse, report.residuals[0].val.abs());
    }
}

#[test]
fn cpi_smile_does_not_report_a_stationary_maximum_as_a_fit() {
    let _guard = TapeScope::guard();
    let c = TapeVar::from_f64;
    let initial = pure_cpi(0.02, 0.).map_scalars(c);
    // Black vegas v_i and residuals r_i satisfy Σ v_i r_i = 0 at 2%,
    // but Σ (v_i² + r_i vomma_i) = −0.3172987828685.
    let quotes = [
        (1., 1., 0.003_794_502_388_994_061),
        (2., 1.07, 0.050_081_503_284_927_21),
    ]
    .map(|(t, k, y)| SvJyCalibrationQuote {
        instrument: SvJyCalibrationInstrument::ZcCpiOption {
            notional: c(1.),
            discount_factor: c(1.),
            t_obs: t,
            t_pay: t,
            forward_cpi_ratio: c(1.),
            strike_ratio: c(k),
            is_call: true,
        },
        market_price: TapeScope::with_active(|tape| tape.input(y)),
        weight: 1.,
    });
    let count = TapeScope::with_active(|tape| tape.len());
    assert!(matches!(
        calibrate_sv_jy_smile(&initial, &quotes, &one_cpi_vol_config()),
        Err(SvJyInflationError::CalibrationFailed(_))
    ));
    assert_eq!(TapeScope::with_active(|tape| tape.len()), count);
}
fn small_cpi_changes(
    rate: f64,
    sigma_n: f64,
    test: impl FnOnce(
        &DatedJy3fModel,
        &SvJyModel,
        &MonthlyCpiHistory,
        &Jy3fMarket<'_, f64, FlatForwardCurve<f64>>,
    ),
) {
    let as_of = d(2025, 1, 1);
    let base = d(2024, 10, 1);
    let dc = DayCounter::Act365Fixed;
    let idx = MonthlyCpiIndex::uk_rpi();
    let hist = MonthlyCpiHistory::try_new(&idx, vec![(base, 100.), (d(2023, 10, 1), 98.)]).unwrap();
    let zc = MonthlyZeroCurve::new(
        MonthlyZeroTerms {
            reference_date: as_of,
            base_month: base,
            base_cpi: 100.,
            clock: dc.clone(),
            seasonality: None,
            extrapolation: MonthlyZeroExtrapolation::Flat,
        },
        vec![base, d(2027, 1, 1)],
        vec![rate; 2],
    )
    .unwrap();
    let params = Jy3fParams {
        reference_date: as_of,
        clock: dc.clone(),
        a_nom: 0.,
        a_real: 0.,
        sigma_nom: Jy3fFactorVol::constant(sigma_n),
        sigma_real: Jy3fFactorVol::constant(0.),
        sigma_cpi: Jy3fFactorVol::constant(0.),
        rho_nom_real: 0.,
        rho_nom_cpi: 0.,
        rho_real_cpi: 0.,
    };
    let sv = SvJyModel::new(SvJyParams::from_jy3f(&params, 1., 1., 0., 1., 0., 0., 0.).unwrap())
        .unwrap();
    let model = DatedJy3fModel::new(params).unwrap();
    test(
        &model,
        &sv,
        &hist,
        &Jy3fMarket {
            as_of,
            zero_curve: &zc,
            seasonality: None,
            discount: &FlatForwardCurve::new(as_of, 0.),
            discount_clock: &dc,
            dates: SwapValuationDates::at(as_of),
        },
    );
}

#[test]
fn dated_swap_cash_keeps_growth_and_payment_lag_below_one_ulp_of_cpi() {
    for (rate, sigma) in [(0., 1e-9), (1e-20, 0.), (1e-20, 1e-9)] {
        small_cpi_changes(rate, sigma, |jy, sv, h, m| {
            let swap = DatedZciis::resolve(
                h.index().clone(),
                DatedZciisTerms {
                    side: ZciisSide::PayFixed,
                    notional: 1e20,
                    start: m.as_of,
                    maturity: d(2026, 1, 1),
                    fixed_payment: d(2026, 1, 1),
                    inflation_payment: d(2027, 1, 1),
                    day_counter: DayCounter::Act365Fixed,
                    observation_lag_months: 3,
                    interpolation: CpiInterpolation::Flat,
                },
            )
            .unwrap();
            // The one-year lag multiplies the one-year CPI by exp(-sigma^2/2).
            let expected = 1e20 * (rate + (1. + rate) * (-0.5 * sigma * sigma).exp_m1());
            let neutral = DatedMultiplicativeSeasonality::new(m.as_of, [1.; 12]).unwrap();
            for seasonality in [None, Some(&neutral)] {
                let m = &Jy3fMarket { seasonality, ..*m };
                let a = AnalyticJy3fEngine::new(jy)
                    .price_zciis(&swap, swap.inflation_payment(), h, m, 0.)
                    .unwrap();
                let b = sv
                    .price_dated_zciis(&swap, h, m, 0., SvJyRiccatiConfig::default())
                    .unwrap();
                for v in [a, b] {
                    near(v.npv, expected, 1e-11, "small ZCIIS cash");
                    near(
                        v.fair_fixed_rate.unwrap(),
                        expected / 1e20,
                        1e-31,
                        "small ZCIIS fair rate",
                    );
                }
            }
        });
    }
}

#[test]
fn deterministic_yoy_intrinsic_keeps_the_forecast_rate_after_displacement() {
    small_cpi_changes(1e-20, 0., |jy, sv, h, m| {
        let cal = Arc::new(BitsetCalendar::weekends_only());
        let sched = build_sched(m.as_of, d(2026, 1, 1), Period::Years(1), &cal, Unadjusted);
        let cap = DatedYoyCapFloor::from_schedule(
            &sched,
            DatedYoyCapFloorTerms {
                index: YoySwapIndex::Ratio(h.index().clone()),
                notional: 1e20,
                yoy_tenor: Period::Years(1),
                yoy_clock: DayCounter::Act365Fixed,
                yoy_payment: SwapPayment {
                    calendar: &cal,
                    convention: Unadjusted,
                    lag_business_days: 0,
                },
                observation_lag_months: 3,
                interpolation: CpiInterpolation::Flat,
                gearing: 1.,
                spread: 0.,
                strikes: DatedYoyStrike::Cap(0.),
            },
        )
        .unwrap();
        let a = AnalyticJy3fEngine::new(jy)
            .price_yoy_capfloor(&cap, YoyHistory::Ratio(h), m)
            .unwrap();
        let b = sv
            .price_dated_yoy_capfloor(&cap, YoyHistory::Ratio(h), m, SvJyFourierConfig::lewis(32))
            .unwrap();
        for v in [a, b] {
            near(v.npv, 1., 1e-14, "small YoY cap cash");
        }
    });
}

#[test]
fn collared_growth_and_known_resets_agree_across_lpi_engines() {
    small_cpi_changes(0., 0.02, |jy, sv, h, m| {
        let cal = Arc::new(BitsetCalendar::weekends_only());
        let engine = AnalyticJy3fEngine::new(jy);
        let cfg = SvJyMcConfig {
            num_paths: 10,
            steps_per_year: 3,
            ..Default::default()
        };
        for periodic in [false, true] {
            for historical in [false, true] {
                let (start, end, floor, cap, lag, n, expected) = if historical {
                    let amount = 100. * 2. / 98.;
                    (
                        d(2024, 1, 1),
                        m.as_of,
                        -0.5,
                        0.5,
                        60,
                        100.,
                        if periodic {
                            amount * 366. / 365.
                        } else {
                            amount
                        },
                    )
                } else {
                    (
                        m.as_of,
                        d(2027, 1, 1),
                        1e-20,
                        1e-20,
                        0,
                        1e20,
                        if periodic { 3. } else { 2. },
                    )
                };
                let sch = build_sched(start, end, Period::Years(1), &cal, Unadjusted);
                let pay = SwapPayment {
                    calendar: &cal,
                    convention: Unadjusted,
                    lag_business_days: lag,
                };
                let swap = DatedLpiSwap::from_schedule(
                    &sch,
                    DatedLpiSwapTerms {
                        index: h.index().clone(),
                        side: InflationSwapSide::PayFixed,
                        kind: if periodic {
                            DatedLpiSwapKind::PeriodicCompounded
                        } else {
                            DatedLpiSwapKind::ZeroCoupon
                        },
                        notional: n,
                        tenor: Period::Years(1),
                        day_counter: DayCounter::Act365Fixed,
                        lpi_payment: pay,
                        fixed_payment: pay,
                        observation_lag_months: 3,
                        interpolation: CpiInterpolation::Flat,
                        floor_rate: floor,
                        cap_rate: cap,
                    },
                )
                .unwrap();
                near(
                    engine.price_lpi_swap_analytic(&swap, h, m, 0.).unwrap().npv,
                    expected,
                    1e-13,
                    "analytic LPI cash",
                );
                let a = engine
                    .price_lpi_swap_mc(
                        &swap,
                        h,
                        m,
                        0.,
                        Jy3fMcConfig {
                            num_paths: 10,
                            ..Default::default()
                        },
                    )
                    .unwrap();
                let b = price_dated_lpi_swap_mc(sv, &swap, h, m, 0., cfg).unwrap();
                for v in [a, b] {
                    near(v.value.npv, expected, 1e-13, "LPI cash");
                    assert_eq!(v.npv_std_error, 0.);
                }
                if !historical {
                    let spec = SvJyLpiSwapSpec {
                        notional: n,
                        fixed_rate: 0.,
                        kind: if periodic {
                            SvJyLpiSwapKind::PeriodicCompounded
                        } else {
                            SvJyLpiSwapKind::ZeroCoupon
                        },
                        pay_fixed: true,
                        period_times: vec![1., 2.],
                        nominal_discounts: vec![1., 1.],
                        forward_cpi_ratios: vec![1., 1.],
                        floor_rate: Some(floor),
                        cap_rate: Some(cap),
                    };
                    let v = price_lpi_swap_mc(sv, &spec, cfg).unwrap();
                    near(v.npv, expected, 1e-13, "continuous LPI cash");
                    near(
                        v.fair_fixed_rate.unwrap(),
                        floor,
                        1e-32,
                        "continuous LPI fair rate",
                    );
                    assert_eq!(v.npv_std_error, 0.);
                }
            }
        }
    });
}
#[test]
fn nearly_equal_reversions_keep_the_small_rate_spread_and_its_risk() {
    // B(0,u)-B(g,u)=g*u^2/2 + O(g^2). Integrating the squared
    // exposure gives sigma^2*g^2/20 at one year.
    let g = 1e-10;
    let s2 = 0.02_f64.powi(2);
    let scale = s2 * g * g;
    let c = Dual2::<1>::from_value;
    let p = Jy3fParams {
        reference_date: d(2025, 1, 1),
        clock: DayCounter::Act365Fixed,
        a_nom: c(0.),
        a_real: Dual2::variable(g, 0),
        sigma_nom: Jy3fFactorVol::constant(c(0.02)),
        sigma_real: Jy3fFactorVol::constant(c(0.02)),
        sigma_cpi: Jy3fFactorVol::constant(c(0.)),
        rho_nom_real: c(1.),
        rho_nom_cpi: c(0.),
        rho_real_cpi: c(0.),
    };
    let m = DatedJy3fModel::new(p.clone()).unwrap();
    let v = m.cpi_log_variance(0., 1.).unwrap();
    near(v.val / scale, 1. / 20., 1e-10, "spread variance");
    near(v.d1[0] / (s2 * g), 1. / 10., 1e-10, "spread delta");
    near(v.d2[0][0] / s2, 1. / 10., 1e-10, "spread gamma");
    let yoy = m.yoy_variance(1., 2.).unwrap();
    let cov = m.cpi_log_covariance(1., 2.).unwrap();
    near(yoy.val / scale, 17. / 15., 1e-9, "increment variance");
    near(cov.val / scale, 31. / 120., 1e-10, "cross covariance");
    let tr = m.forward_measure_step_transition(0., 1., 1.).unwrap();
    near(
        tr.mean_3[2].val / v.val,
        -0.5,
        1e-12,
        "Gaussian martingale log drift",
    );
    let l = tr.chol_3x3;
    near(l[1][1].val.powi(2) / scale, 1. / 12., 1e-10, "second pivot");
    near(
        l[2].iter().map(|x| x.val.powi(2)).sum::<f64>() / v.val,
        1.,
        1e-11,
        "CPI innovation",
    );
    let p = SvJyParams::from_jy3f(&p, c(1.), c(1.), c(0.), c(1.), c(0.), c(0.), c(0.))
        .unwrap()
        .map_scalars(|x| x.val);
    let sv = SvJyModel::new(p).unwrap();
    let cfg = SvJyRiccatiConfig {
        steps_per_year: 128,
        min_steps_per_segment: 4,
    };
    for (start, end, expected) in [(0., 1., v.val), (1., 2., yoy.val)] {
        let cf = sv
            .normalized_characteristic_function(start, end, end, SvJyComplex::from_f64(1., 0.), cfg)
            .unwrap();
        near(
            -2. * cf.log_transform.re / expected,
            1.,
            1e-9,
            "Riccati Gaussian variance",
        );
    }
}

#[test]
fn riccati_forward_increments_keep_the_nominal_martingale_drift() {
    let mut p = deterministic_sv_jy().params().clone();
    p.kappa_n = 0.;
    p.kappa_r = 0.;
    p.sigma_n = SvJyFactorVol::constant(0.02);
    p.corr = SvJyCorrelation {
        rho_nr: 1.,
        rho_ni: 0.,
        rho_ri: 0.,
        rho_nv: 0.,
        rho_rv: 0.,
        rho_iv: 0.,
    };
    let dt = f64::EPSILON;
    // At zero nominal mean reversion the pre-reset loading is sigma*dt.
    // The total variance adds the integral of the remaining tenor squared.
    for (sr, si, v) in [
        (0., 0., 0.02 * 0.02 * dt * dt * (1. + dt / 3.)),
        (0.02, 1e-12, 1e-24 * dt),
    ] {
        p.sigma_r = SvJyFactorVol::constant(sr);
        p.sigma_i = SvJyFactorVol::constant(si);
        let m = SvJyModel::new(p.clone()).unwrap();
        let cf = m
            .normalized_characteristic_function(
                1.,
                1. + dt,
                1. + dt,
                SvJyComplex::from_f64(1., 0.),
                SvJyRiccatiConfig::default(),
            )
            .unwrap();
        near(cf.log_transform.re / v, -0.5, 1e-12, "adjacent variance");
        near(cf.log_transform.im / v, -0.5, 1e-12, "adjacent mean");
    }
}
fn isolated_cpi_vol(vol: SvJyFactorVol) -> SvJyModel {
    let mut p = deterministic_sv_jy().params().clone();
    p.kappa_v = 0.;
    p.sigma_i = vol;
    p.corr = SvJyCorrelation {
        rho_nr: 0.,
        rho_ni: 0.,
        rho_ri: 0.,
        rho_nv: 0.,
        rho_rv: 0.,
        rho_iv: 0.,
    };
    SvJyModel::new(p).unwrap()
}

#[test]
fn isolated_short_volatility_buckets_reach_both_rollback_and_path_grids() {
    let cfg = SvJyMcConfig {
        num_paths: 2048,
        steps_per_year: 1,
        ..Default::default()
    };
    let adi = SvJyAdiConfig {
        n_x: 5,
        n_y: 65,
        n_v: 7,
        steps_per_year: 1,
        rannacher_steps: 0,
        fixed_domain: Some((0.1, 0.5, 2.0)),
        ..Default::default()
    };
    let trade = SvJyBermudanZciisSwaption {
        notional: 1.,
        strike_ratio: 1.,
        exercise_times: vec![2.],
        maturity_time: 2.,
        discount_factor_tm: 1.,
        forward_cpi_ratio_tm: 1.,
        is_payer: true,
    };
    // With constant variance and zero rates the rollback has just one
    // nontrivial step with sigma² dt = .01 in every case.
    let reference = isolated_cpi_vol(SvJyFactorVol::piecewise(vec![1.], vec![0.1, 0.]));
    let expected = price_bermudan_zciis_swaption_adi(&reference, &trade, &adi).unwrap();
    assert!(expected > 0.);
    for (lo, hi) in [
        (0., 1e-12),
        (1_f64.next_down(), 1.),
        (1., 1_f64.next_up()),
        (0.1, 0.1 + 2e-12),
    ] {
        let sigma = 0.1 / (hi - lo).sqrt();
        let vol = if lo == 0. {
            SvJyFactorVol::piecewise(vec![hi], vec![sigma, 0.])
        } else {
            SvJyFactorVol::piecewise(vec![lo, hi], vec![0., sigma, 0.])
        };
        let m = isolated_cpi_vol(vol);
        near(
            price_bermudan_zciis_swaption_adi(&m, &trade, &adi).unwrap(),
            expected,
            1e-12,
            "same integrated variance",
        );
        let v = price_european_ratio_option_mc(&m, 1., 0., 2., 2., 1., 1., 1., true, cfg).unwrap();
        let inc =
            price_european_ratio_option_mc(&m, 1., lo, hi, hi, 1., 1., 1., true, cfg).unwrap();
        assert_eq!(v, inc);
        near(
            v.npv,
            0.03987761167674497,
            5. * v.std_error,
            "Black with ten percent total deviation",
        );
    }
}

#[test]
fn forward_ratio_mc_uses_only_the_increment_and_preserves_a_small_option_payoff() {
    let cfg = SvJyMcConfig {
        num_paths: 2048,
        steps_per_year: 1,
        ..Default::default()
    };
    let end = 1_f64.next_up();
    let reset = |prior| {
        let m = isolated_cpi_vol(SvJyFactorVol::piecewise(vec![1.], vec![prior, 1e6]));
        price_european_ratio_option_mc(&m, 1., 1., end, end, 1., 1., 1., true, cfg).unwrap()
    };
    let v = reset(0.);
    assert!(v.npv > 0.);
    assert_eq!(v, reset(1e6));
    let m = isolated_cpi_vol(SvJyFactorVol::constant(1e-19));
    let v = price_european_ratio_option_mc(&m, 1e20, 0., 1., 1., 1., 1., 1., true, cfg).unwrap();
    near(
        v.npv,
        10. / (2. * std::f64::consts::PI).sqrt(),
        5. * v.std_error,
        "small ATM time value",
    );
}
#[test]
fn monte_carlo_sampling_errors_scale_with_cash_units() {
    let m = sample_sv_jy(0.4, -0.2);
    let cfg = SvJyMcConfig {
        num_paths: 257,
        steps_per_year: 3,
        ..Default::default()
    };
    let run = |n: f64| {
        let v = price_european_ratio_option_mc(&m, n, 0., 1., 1., 1., 1., 1., true, cfg).unwrap();
        let spec = SvJyLpiSwapSpec {
            notional: n,
            fixed_rate: 0.,
            kind: SvJyLpiSwapKind::ZeroCoupon,
            pay_fixed: true,
            period_times: vec![1.],
            nominal_discounts: vec![1.],
            forward_cpi_ratios: vec![1.],
            floor_rate: Some(0.),
            cap_rate: None,
        };
        let w = price_lpi_swap_mc(&m, &spec, cfg).unwrap();
        let b = verify_mc_bond_conservation(&m, 1., 2., 1., 1., n, n, n, cfg).unwrap();
        let linker = SvJyCallableFlooredLinker {
            notional: n,
            maturity_time: 1.,
            maturity_discount_factor: 1.,
            maturity_forward_cpi_ratio: 1.,
            deflation_floor_ratio: 0.,
            accrued_at_valuation: 0.,
            coupons: vec![],
            events: vec![],
        };
        let x = price_callable_floored_linker_lsmc(
            &m,
            &linker,
            0.,
            SvJyLsmcConfig {
                train_paths: 64,
                eval_paths: 257,
                steps_per_year: 3,
                ..Default::default()
            },
        )
        .unwrap();
        // These engines complete an odd request with the entire last pair.
        assert_eq!(
            [
                v.effective_paths,
                w.effective_paths,
                b.effective_paths,
                x.effective_paths
            ],
            [258; 4]
        );
        // A single reset floored at zero pays the same cash as the call.
        near(v.npv / n, w.npv / n, 1e-14, "LPI/call price");
        near(v.std_error / n, w.npv_std_error / n, 1e-14, "LPI/call SE");
        [
            v.npv,
            v.std_error,
            b.mc_discounted_real_bond_cpi,
            b.real_std_error,
            x.npv,
            x.std_error,
        ]
        .map(|p| p / n)
    };
    let unit = run(1.);
    for n in [1e-200, 1e200, 1e307] {
        for (scaled, expected) in run(n).into_iter().zip(unit) {
            assert!(expected > 0.);
            near(scaled / expected, 1., 1e-11, "cash homogeneity");
        }
    }
}
