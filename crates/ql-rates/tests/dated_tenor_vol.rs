//! Integration tests for dated tenor-basis optionlet and swaption smile transport.

mod common;

use common::{Curve, d};
use ql_ad::{ArenaTape, Dual, Dual2, Real, TapeScope};
use ql_curves::{IndexFixings, RateIndex, SwapPayment, SwapValuationDates, YieldTermStructure};
use ql_instruments::{
    DatedIborSwap, DatedIborSwapTerms, IborCoupon, IborCouponConvention, IndexMarket, SwapType,
};
use ql_rates::{
    DatedCapFloor, DatedCapFloorStrike, DatedCapFloorlet, DatedEuropeanSwaption,
    DatedSwaptionSettlement, DatedSwaptionVolMatrix, LagrangeCubicOptionletSmile, OptionletModel,
    StrippedOptionletSurface, SwaptionMatrixRegime, SwaptionVolQuote, TenorBasisSpreadMode,
    TenorCorrelationFitConfig, TenorCorrelationTarget, TenorIborLegCashFlows,
    TenorOptionletCorrelation, TenorOptionletTransport, TenorSwapCashFlows,
    TenorSwaptionStrikeMode, TenorSwaptionTransport, TenorVolError,
    calibrate_tenor_optionlet_correlation, to_normal_annual_vol, validate_correlation_psd,
};
use ql_time::{
    BitsetCalendar, BusinessDayConvention, Date, DateGenerationRule, DayCounter, Period, Schedule,
    ScheduleBuilder, Thirty360Convention,
};
use std::sync::Arc;

const ACT360: DayCounter = DayCounter::Act360;
const ACT365: DayCounter = DayCounter::Act365Fixed;

fn today() -> Date {
    d(2024, 5, 15)
}

fn scenario_curves(scen: i32) -> (Curve, Curve, Curve) {
    let disc = Curve::new(today(), 0.028 + if scen == 2 { 0.006 } else { 0.0 }, 0.0008);
    let proj_base = Curve::new(today(), 0.018 + if scen == 3 { 0.004 } else { 0.0 }, 0.0017);
    let proj_targ = Curve::new(today(), 0.034 + if scen == 1 { 0.003 } else { 0.0 }, 0.0011);
    (disc, proj_base, proj_targ)
}

fn make_ibor(months: i32, fixing_days: u32, cal: &Arc<BitsetCalendar>) -> Arc<RateIndex> {
    Arc::new(
        RateIndex::ibor(
            format!("EUR-{months}M-lag{fixing_days}"),
            Period::Months(months),
            cal.clone(),
            fixing_days,
            BusinessDayConvention::ModifiedFollowing,
            true,
            DayCounter::Act360,
        )
        .unwrap(),
    )
}

fn smile_shape<T: Real>(t: f64, swap_len: f64, k: T, scen: i32) -> T {
    let bump = if scen == 3 || scen == 6 { 0.00045 } else { 0.0 };
    T::from_f64(0.007 + 0.00038 * t + 0.00021 * swap_len + bump) + k * 0.114 + k * k * 0.65
}

fn backward_schedule(start: Date, end: Date, months: i32, cal: &Arc<BitsetCalendar>) -> Schedule {
    ScheduleBuilder::new(start, end, Period::Months(months), cal.clone())
        .convention(BusinessDayConvention::ModifiedFollowing)
        .termination_convention(BusinessDayConvention::Unadjusted)
        .rule(DateGenerationRule::Backward)
        .end_of_month(false)
        .try_build()
        .unwrap()
}

/// Kruger cubic zero curve matching `InterpolatedZeroCurve<Cubic>` in `orig-market.hpp`.
struct KrugerZeroCurve {
    ref_date: Date,
    times: Vec<f64>,
    rates: Vec<f64>,
    slopes: Vec<f64>,
}

impl KrugerZeroCurve {
    fn new(ref_date: Date, terms: &[Period], rates: &[f64]) -> Self {
        let dates: Vec<Date> = terms
            .iter()
            .map(|&p| match p {
                Period::Days(d) => ref_date.add_days(d),
                Period::Years(y) => ref_date.add_months(12 * y, false),
                Period::Months(m) => ref_date.add_months(m, false),
                _ => unreachable!(),
            })
            .collect();
        let times: Vec<f64> = dates
            .iter()
            .map(|&d| DayCounter::Act365Fixed.year_fraction(ref_date, d, None, None))
            .collect();
        let n = times.len();
        let mut dx = vec![0.; n - 1];
        let mut sec = vec![0.; n - 1];
        for i in 0..(n - 1) {
            dx[i] = times[i + 1] - times[i];
            sec[i] = (rates[i + 1] - rates[i]) / dx[i];
        }
        let mut slopes = vec![0.; n];
        for i in 1..(n - 1) {
            if sec[i - 1] * sec[i] > 0. {
                slopes[i] = 2. / (1. / sec[i - 1] + 1. / sec[i]);
            }
        }
        slopes[0] = 0.5 * (3. * sec[0] - slopes[1]);
        slopes[n - 1] = 0.5 * (3. * sec[n - 2] - slopes[n - 2]);
        Self {
            ref_date,
            times,
            rates: rates.to_vec(),
            slopes,
        }
    }

    fn eval_zero(&self, t: f64) -> f64 {
        let n = self.times.len();
        let idx = if t <= self.times[0] {
            0
        } else if t >= self.times[n - 1] {
            n - 2
        } else {
            self.times
                .partition_point(|&ti| ti <= t)
                .saturating_sub(1)
                .min(n - 2)
        };
        let h = self.times[idx + 1] - self.times[idx];
        let s = (self.rates[idx + 1] - self.rates[idx]) / h;
        let a = self.slopes[idx];
        let b = (3. * s - 2. * self.slopes[idx] - self.slopes[idx + 1]) / h;
        let c = (self.slopes[idx] + self.slopes[idx + 1] - 2. * s) / (h * h);
        let u = t - self.times[idx];
        self.rates[idx] + u * (a + u * (b + u * c))
    }
}

impl YieldTermStructure<f64> for KrugerZeroCurve {
    fn reference_date(&self) -> Date {
        self.ref_date
    }
    fn discount_factor(&self, t: f64) -> f64 {
        if t == 0. {
            1.
        } else {
            (-t * self.eval_zero(t)).exp()
        }
    }
    fn zero_rate(&self, t: f64) -> f64 {
        self.eval_zero(t)
    }
    fn instantaneous_forward(&self, t: f64) -> f64 {
        self.eval_zero(t)
    }
}

#[test]
fn optionlet_1d_vs_7y_3m_to_12m_annual_normal_vol_vs_wrong_total_variance() {
    let cal = Arc::new(BitsetCalendar::target());
    let (disc, proj_base, proj_targ) = scenario_curves(0);
    let ib = make_ibor(3, 2, &cal);
    let it = make_ibor(12, 2, &cal);
    let hb = IndexFixings::empty(&ib);
    let ht = IndexFixings::empty(&it);
    let mb = IndexMarket {
        as_of: today(),
        history: &hb,
        policy: Default::default(),
        forward: &proj_base,
        curve_clock: &ACT365,
    };
    let mt = IndexMarket {
        as_of: today(),
        history: &ht,
        policy: Default::default(),
        forward: &proj_targ,
        curve_clock: &ACT360,
    };

    let transport =
        TenorOptionletTransport::new(ib.clone(), it.clone(), today(), DayCounter::Act365Fixed)
            .unwrap();

    // Reference values from `tenor-vol-study/falsifiers.txt` (`K = 0.027`, notional `1e6`).
    let cases = [
        (1, 0.30, 0.84, 0.00801628331241159, 8060.848070382309),
        (1, 0.30, 0.00, 0.008701119118788757, 8060.848070382309),
        (1, -0.16, 1.70, 0.006612419044849575, 8060.848070382309),
        (2556, 0.30, 0.84, 0.011095112177073495, 17056.838334721473),
        (2556, 0.30, 0.00, 0.012044000991986305, 17742.206812934037),
        (2556, -0.16, 1.70, 0.009150273522747785, 15713.576640558147),
    ];

    for (day_offset, rho_inf, beta, expected_vol, expected_pv) in cases {
        let fixing = today().add_days(day_offset);
        let corr = TenorOptionletCorrelation::ExponentialDecay { rho_inf, beta };
        let sec = transport.section(fixing, &mb, &mt, &corr).unwrap();
        let details = sec
            .volatility_with_details(0.027, |fix_d, k| {
                let t = DayCounter::Act365Fixed.year_fraction(today(), fix_d, None, None);
                Ok(SwaptionVolQuote {
                    model: OptionletModel::Normal,
                    volatility: smile_shape(t, 0., k, 0),
                })
            })
            .unwrap();
        assert!(
            (details.annual_normal_vol - expected_vol).abs() < 1e-15,
            "offset={day_offset} ({rho_inf},{beta}): got {}, expected {expected_vol}",
            details.annual_normal_vol
        );
        // Explicitly guard against the 0.0844366 own-expiry total-variance shortcut at 1D!
        if day_offset == 1 && (beta - 0.84).abs() < 1e-12 {
            assert!((details.annual_normal_vol - 0.08443659927188148).abs() > 0.07);
        }

        // Verify central FD Jacobian of frozen multiplicative basis product matches weights v_i.
        let g = sec.frozen_basis_factor;
        let tau = sec.schedule_accrual;
        let deltas: Vec<f64> = sec.components.iter().map(|c| c.accrual).collect();
        let fwds: Vec<f64> = sec.components.iter().map(|c| c.forward).collect();
        let realized = |fs: &[f64]| -> f64 {
            let prod: f64 = deltas.iter().zip(fs).map(|(d, f)| 1. + d * f).product();
            (g * prod - 1.) / tau
        };
        for j in 0..fwds.len() {
            let mut up = fwds.clone();
            let mut dn = fwds.clone();
            up[j] += 1e-5;
            dn[j] -= 1e-5;
            let fd_w = (realized(&up) - realized(&dn)) / 2e-5;
            assert!(
                (fd_w - sec.components[j].weight).abs() < 1e-10,
                "fd_w={fd_w}, w={}",
                sec.components[j].weight
            );
        }

        // Price target 12M caplet via `price_capfloor`.
        let obs = it.resolve(fixing).unwrap();
        let pay = cal
            .try_adjust(obs.maturity_date, BusinessDayConvention::Following)
            .unwrap();
        let coupon = IborCoupon::resolve(
            it.clone(),
            obs.value_date,
            obs.maturity_date,
            pay,
            DayCounter::Act360,
            None,
            IborCouponConvention::default(),
        )
        .unwrap();
        let trade = DatedCapFloor::new(vec![DatedCapFloorlet {
            coupon,
            notional: 1e6,
            gearing: 1.,
            spread: 0.,
            strikes: DatedCapFloorStrike::Cap(0.027),
            timing: None,
        }])
        .unwrap();
        let res = transport
            .price_capfloor(
                &trade,
                &mb,
                &mt,
                &disc,
                &ACT360,
                SwapValuationDates::at(today()),
                &corr,
                |fix_d, k| {
                    let t = DayCounter::Act365Fixed.year_fraction(today(), fix_d, None, None);
                    Ok(SwaptionVolQuote {
                        model: OptionletModel::Normal,
                        volatility: smile_shape(t, 0., k, 0),
                    })
                },
            )
            .unwrap();
        assert!(
            (res.npv - expected_pv).abs() < 1e-9,
            "PV mismatch at offset={day_offset}: got {}, expected {expected_pv}",
            res.npv
        );
    }
}

#[test]
fn optionlet_rejects_non_divisible_tenors_and_non_psd_correlations_and_handles_today_fixing() {
    let cal = Arc::new(BitsetCalendar::target());
    let i3 = make_ibor(3, 2, &cal);
    let i5 = make_ibor(5, 2, &cal);
    let i6 = make_ibor(6, 2, &cal);
    let i7 = make_ibor(7, 2, &cal);
    let i12 = make_ibor(12, 2, &cal);

    // 5M -> 7M (upstream silently passed via OtherFrequency == 999) and 6M -> 3M must fail!
    assert!(matches!(
        TenorOptionletTransport::new(i5, i7, today(), DayCounter::Act365Fixed),
        Err(TenorVolError::IncompatibleTenors {
            base_months: 5,
            target_months: 7
        })
    ));
    assert!(matches!(
        TenorOptionletTransport::new(i6.clone(), i3.clone(), today(), DayCounter::Act365Fixed),
        Err(TenorVolError::IncompatibleTenors {
            base_months: 6,
            target_months: 3
        })
    ));

    // 4-factor equicorrelation -0.6 has min eigenvalue 1 + 3*(-0.6) = -0.8 < 0 -> rejected!
    let bad_corr = TenorOptionletCorrelation::constant_off_diagonal(4, -0.6);
    if let TenorOptionletCorrelation::Matrix(m) = &bad_corr {
        assert!(matches!(
            validate_correlation_psd(m),
            Err(TenorVolError::InvalidCorrelation)
        ));
    }
    let (disc, proj_base, proj_targ) = scenario_curves(0);
    let hb = IndexFixings::empty(&i3);
    let ht_empty = IndexFixings::empty(&i12);
    let mb = IndexMarket {
        as_of: today(),
        history: &hb,
        policy: Default::default(),
        forward: &proj_base,
        curve_clock: &ACT365,
    };
    let mt12 = IndexMarket {
        as_of: today(),
        history: &ht_empty,
        policy: Default::default(),
        forward: &proj_targ,
        curve_clock: &ACT360,
    };
    let tr12 =
        TenorOptionletTransport::new(i3.clone(), i12, today(), DayCounter::Act365Fixed).unwrap();
    let e_1y = cal
        .try_advance(
            today(),
            Period::Years(1),
            BusinessDayConvention::Following,
            false,
        )
        .unwrap();
    assert!(matches!(
        tr12.section(e_1y, &mb, &mt12, &bad_corr),
        Err(TenorVolError::InvalidCorrelation)
    ));

    // Rank-deficient boundary PSD matrices (rho = 1.0 and rho = -1/3 on 4x4) are accepted!
    let rank1_corr = TenorOptionletCorrelation::constant_off_diagonal(4, 1.0);
    let sec_rank1 = tr12.section(e_1y, &mb, &mt12, &rank1_corr).unwrap();
    assert!(sec_rank1.min_correlation_eigenvalue().abs() < 1e-12);
    let boundary_corr = TenorOptionletCorrelation::constant_off_diagonal(4, -1.0 / 3.0);
    let sec_bound = tr12.section(e_1y, &mb, &mt12, &boundary_corr).unwrap();
    assert!(sec_bound.min_correlation_eigenvalue().abs() < 1e-12);

    // Same-day fixing (`e == today`) rejects direct vol query, while `price_capfloor`
    // evaluates deterministic intrinsic ($0 without fixing; $11,647.52412656 with 7.3% fixing).
    let tr6 =
        TenorOptionletTransport::new(i3.clone(), i6.clone(), today(), DayCounter::Act365Fixed)
            .unwrap();
    let corr = TenorOptionletCorrelation::ExponentialDecay {
        rho_inf: 0.30,
        beta: 0.84,
    };
    let ht6_none = IndexFixings::empty(&i6);
    let mt6_none = IndexMarket {
        as_of: today(),
        history: &ht6_none,
        policy: Default::default(),
        forward: &proj_targ,
        curve_clock: &ACT360,
    };
    assert!(matches!(
        tr6.section(today(), &mb, &mt6_none, &corr),
        Err(TenorVolError::NonFutureFixing(_))
    ));

    let obs_today = i6.resolve(today()).unwrap();
    let pay_today = cal
        .try_adjust(
            obs_today.maturity_date,
            BusinessDayConvention::ModifiedFollowing,
        )
        .unwrap();
    let c_today = IborCoupon::resolve(
        i6.clone(),
        obs_today.value_date,
        obs_today.maturity_date,
        pay_today,
        DayCounter::Act360,
        None,
        IborCouponConvention::default(),
    )
    .unwrap();
    let cap_today = DatedCapFloor::new(vec![DatedCapFloorlet {
        coupon: c_today,
        notional: 1e6,
        gearing: 1.,
        spread: 0.,
        strikes: DatedCapFloorStrike::Cap(0.05),
        timing: None,
    }])
    .unwrap();
    let pv_unfixed = tr6
        .price_capfloor(
            &cap_today,
            &mb,
            &mt6_none,
            &disc,
            &ACT360,
            SwapValuationDates::at(today()),
            &corr,
            |_, _| unreachable!("same-day fixing must not query base smile"),
        )
        .unwrap();
    assert_eq!(pv_unfixed.npv, 0.0);

    let ht6_known = IndexFixings::try_new(&i6, vec![(today(), 0.073)]).unwrap();
    let mt6_known = IndexMarket {
        as_of: today(),
        history: &ht6_known,
        policy: Default::default(),
        forward: &proj_targ,
        curve_clock: &ACT360,
    };
    let pv_known = tr6
        .price_capfloor(
            &cap_today,
            &mb,
            &mt6_known,
            &disc,
            &ACT360,
            SwapValuationDates::at(today()),
            &corr,
            |_, _| unreachable!("same-day fixing must not query base smile"),
        )
        .unwrap();
    assert!((pv_known.npv - 11647.52412655997).abs() < 1e-8);

    // ActActIsda volatility clock preserves exact input fixing date (no `t / day_1` 4-day shift!).
    let tr_isda =
        TenorOptionletTransport::new(i3, i6.clone(), today(), DayCounter::ActActIsda).unwrap();
    for ymd in [(2030, 5, 13), (2030, 5, 16), (2030, 6, 28)] {
        let d = Date::from_ymd(ymd.0, ymd.1, ymd.2).unwrap();
        let sec = tr_isda.section(d, &mb, &mt6_none, &corr).unwrap();
        let exact_fwd = i6.forecast_fixing(d, &proj_targ, &ACT360).unwrap();
        assert_eq!(sec.fixing_date, d);
        assert!((sec.target_forward - exact_fwd).abs() < 1e-16);
    }
}

#[test]
fn shifted_lognormal_conversion_and_dual2_ift_hessians_match_finite_differences() {
    let cal = Arc::new(BitsetCalendar::target());
    let ib = make_ibor(1, 2, &cal);
    let it = make_ibor(6, 0, &cal); // zero-lag target vs 2-day base!
    let hb = IndexFixings::empty(&ib);
    let ht = IndexFixings::empty(&it);

    let fixing = cal
        .try_advance(
            today(),
            Period::Months(23),
            BusinessDayConvention::Following,
            false,
        )
        .unwrap();
    let obs = it.resolve(fixing).unwrap();
    let pay = cal
        .try_adjust(obs.maturity_date, BusinessDayConvention::Following)
        .unwrap();
    let coupon = IborCoupon::resolve(
        it.clone(),
        obs.value_date,
        obs.maturity_date,
        pay,
        DayCounter::Act360,
        None,
        IborCouponConvention::default(),
    )
    .unwrap();

    let eval_pv = |a_base: Dual2<2>, vol_bump: Dual2<2>| -> Dual2<2> {
        let disc = Curve::new(today(), Dual2::from_value(0.028), 0.0008);
        let pb = Curve::new(today(), a_base, 0.0017);
        let pt = Curve::new(today(), Dual2::from_value(0.034), 0.0011);
        let mb = IndexMarket {
            as_of: today(),
            history: &hb,
            policy: Default::default(),
            forward: &pb,
            curve_clock: &ACT365,
        };
        let mt = IndexMarket {
            as_of: today(),
            history: &ht,
            policy: Default::default(),
            forward: &pt,
            curve_clock: &ACT360,
        };
        let tr =
            TenorOptionletTransport::new(ib.clone(), it.clone(), today(), DayCounter::Act365Fixed)
                .unwrap();
        let corr = TenorOptionletCorrelation::ExponentialDecay {
            rho_inf: Dual2::from_value(0.30),
            beta: Dual2::from_value(0.84),
        };
        let trade = DatedCapFloor::new(vec![DatedCapFloorlet {
            coupon: coupon.clone(),
            notional: 1e6,
            gearing: Dual2::one(),
            spread: Dual2::zero(),
            strikes: DatedCapFloorStrike::Cap(Dual2::from_value(0.027)),
            timing: None,
        }])
        .unwrap();
        tr.price_capfloor(
            &trade,
            &mb,
            &mt,
            &disc,
            &ACT360,
            SwapValuationDates::at(today()),
            &corr,
            |fix_d, k| {
                let t = DayCounter::Act365Fixed.year_fraction(today(), fix_d, None, None);
                Ok(SwaptionVolQuote {
                    model: OptionletModel::ShiftedLognormal {
                        shift: Dual2::from_value(0.035),
                    },
                    volatility: Dual2::from_value(0.19 + 0.001 * t) + k * 0.03 + vol_bump,
                })
            },
        )
        .unwrap()
        .npv
    };

    let a0 = 0.018;
    let b0 = 0.0;
    let jet = eval_pv(Dual2::variable(a0, 0), Dual2::variable(b0, 1));
    let h1 = 1e-6;
    let d1_0 = (eval_pv(Dual2::from_value(a0 + h1), Dual2::from_value(b0)).val
        - eval_pv(Dual2::from_value(a0 - h1), Dual2::from_value(b0)).val)
        / (2. * h1);
    let d1_1 = (eval_pv(Dual2::from_value(a0), Dual2::from_value(b0 + h1)).val
        - eval_pv(Dual2::from_value(a0), Dual2::from_value(b0 - h1)).val)
        / (2. * h1);

    let h = 2e-5;
    let f_pp = eval_pv(Dual2::from_value(a0 + h), Dual2::from_value(b0 + h)).val;
    let f_pm = eval_pv(Dual2::from_value(a0 + h), Dual2::from_value(b0 - h)).val;
    let f_mp = eval_pv(Dual2::from_value(a0 - h), Dual2::from_value(b0 + h)).val;
    let f_mm = eval_pv(Dual2::from_value(a0 - h), Dual2::from_value(b0 - h)).val;
    let f_p0 = eval_pv(Dual2::from_value(a0 + h), Dual2::from_value(b0)).val;
    let f_m0 = eval_pv(Dual2::from_value(a0 - h), Dual2::from_value(b0)).val;
    let f_0p = eval_pv(Dual2::from_value(a0), Dual2::from_value(b0 + h)).val;
    let f_0m = eval_pv(Dual2::from_value(a0), Dual2::from_value(b0 - h)).val;

    let d2_00 = (f_p0 - 2. * jet.val + f_m0) / (h * h);
    let d2_11 = (f_0p - 2. * jet.val + f_0m) / (h * h);
    let d2_01 = (f_pp - f_pm - f_mp + f_mm) / (4. * h * h);

    assert!(
        (jet.d1[0] - d1_0).abs() / d1_0.abs().max(1.) < 1e-9,
        "d1[0]={} vs fd={d1_0}",
        jet.d1[0]
    );
    assert!(
        (jet.d1[1] - d1_1).abs() / d1_1.abs().max(1.) < 1e-9,
        "d1[1]={} vs fd={d1_1}",
        jet.d1[1]
    );
    assert!((jet.d2[0][0] - d2_00).abs() / d2_00.abs().max(1.) < 1e-5);
    assert!((jet.d2[1][1] - d2_11).abs() / d2_11.abs().max(1.) < 1e-5);
    assert!((jet.d2[0][1] - d2_01).abs() / d2_01.abs().max(1.) < 1e-5);

    // Price-matching roundtrip check on `to_normal_annual_vol`.
    let q = SwaptionVolQuote {
        model: OptionletModel::ShiftedLognormal { shift: 0.035 },
        volatility: 0.21,
    };
    let s_norm = to_normal_annual_vol(0.024, 0.039, 2.5, q).unwrap();
    let p_blk = q.model.unit_price(0.024, 0.039, 2.5, 0.21, true).unwrap();
    let p_nrm = OptionletModel::Normal
        .unit_price(0.024, 0.039, 2.5, s_norm, true)
        .unwrap();
    assert!((p_blk - p_nrm).abs() < 1e-15);
}

#[test]
fn correlation_calibration_recovers_030_084_across_18_eur_quotes_and_rejects_rank1_6m_only() {
    let cal = Arc::new(BitsetCalendar::target());
    let terms = [
        Period::Days(0),
        Period::Years(1),
        Period::Years(2),
        Period::Years(3),
        Period::Years(5),
        Period::Years(7),
        Period::Years(10),
        Period::Years(15),
        Period::Years(20),
        Period::Years(61),
    ];
    let proj_3m = KrugerZeroCurve::new(
        today(),
        &terms,
        &[
            -0.000483439,
            -0.000578569,
            -0.000383832,
            0.000272656,
            0.002478699,
            0.005100113,
            0.008750643,
            0.012788095,
            0.014534052,
            0.014942896,
        ],
    );
    let proj_6m = KrugerZeroCurve::new(
        today(),
        &terms,
        &[
            0.000233608,
            0.000218862,
            0.000504018,
            0.001240556,
            0.003554415,
            0.006153921,
            0.009688264,
            0.013521628,
            0.015136391,
            0.015377704,
        ],
    );

    let caplet_tenors = [
        Period::Years(1),
        Period::Years(2),
        Period::Years(3),
        Period::Years(5),
        Period::Years(7),
        Period::Years(10),
        Period::Years(15),
        Period::Years(20),
        Period::Years(25),
        Period::Years(30),
    ];
    let caplet_dates: Vec<Date> = caplet_tenors
        .iter()
        .map(|&p| {
            cal.try_advance(today(), p, BusinessDayConvention::Following, false)
                .unwrap()
        })
        .collect();
    let caplet_strikes = vec![
        -0.0050, 0.0000, 0.0050, 0.0100, 0.0150, 0.0200, 0.0300, 0.0500,
    ];
    let caplet_vols = vec![
        vec![
            0.003010094,
            0.002628065,
            0.00456118,
            0.006731268,
            0.008678572,
            0.010570881,
            0.014149552,
            0.021000638,
        ],
        vec![
            0.004173715,
            0.003727039,
            0.004180263,
            0.005726083,
            0.006905876,
            0.008263514,
            0.010555395,
            0.014976523,
        ],
        vec![
            0.005870143,
            0.005334526,
            0.005599775,
            0.006633987,
            0.007773317,
            0.009036581,
            0.011474391,
            0.016277549,
        ],
        vec![
            0.007458597,
            0.007207522,
            0.007263995,
            0.007308727,
            0.007813586,
            0.008274858,
            0.009743988,
            0.012555171,
        ],
        vec![
            0.007711531,
            0.007608826,
            0.007572816,
            0.007684107,
            0.007971932,
            0.008283118,
            0.009268828,
            0.011574083,
        ],
        vec![
            0.007619605,
            0.007639059,
            0.007719825,
            0.007823373,
            0.00800813,
            0.008113384,
            0.008616374,
            0.009785436,
        ],
        vec![
            0.007312199,
            0.007352993,
            0.007369116,
            0.007468333,
            0.007515657,
            0.00767695,
            0.008020447,
            0.009072769,
        ],
        vec![
            0.006905851,
            0.006966315,
            0.007056413,
            0.007116494,
            0.007259661,
            0.00733308,
            0.007667563,
            0.008419696,
        ],
        vec![
            0.006529553,
            0.006630731,
            0.006749022,
            0.006858027,
            0.007001959,
            0.007139097,
            0.007390404,
            0.008036255,
        ],
        vec![
            0.006225482,
            0.006404012,
            0.00651594,
            0.006642273,
            0.006640887,
            0.006885713,
            0.007093024,
            0.00767373,
        ],
    ];

    let stripped = StrippedOptionletSurface::new(
        today(),
        DayCounter::Act365Fixed,
        caplet_dates,
        caplet_strikes,
        caplet_vols,
    )
    .unwrap();
    let cubic_smile =
        LagrangeCubicOptionletSmile::from_stripped_surface(&stripped, OptionletModel::Normal)
            .unwrap();

    let i3 = Arc::new(RateIndex::euribor(Period::Months(3)).unwrap());
    let i6 = Arc::new(RateIndex::euribor(Period::Months(6)).unwrap());
    let i12 = Arc::new(RateIndex::euribor(Period::Years(1)).unwrap());
    let h3 = IndexFixings::empty(&i3);
    let h6 = IndexFixings::empty(&i6);
    let h12 = IndexFixings::empty(&i12);

    let act365 = DayCounter::Act365Fixed;
    let m3 = IndexMarket {
        as_of: today(),
        history: &h3,
        policy: Default::default(),
        forward: &proj_3m,
        curve_clock: &act365,
    };
    let m6 = IndexMarket {
        as_of: today(),
        history: &h6,
        policy: Default::default(),
        forward: &proj_6m,
        curve_clock: &act365,
    };
    let m12 = IndexMarket {
        as_of: today(),
        history: &h12,
        policy: Default::default(),
        forward: &proj_6m,
        curve_clock: &act365,
    };

    let d_2y = cal
        .try_advance(
            today(),
            Period::Years(2),
            BusinessDayConvention::Following,
            false,
        )
        .unwrap();

    // Verify exact reproduction of the two 2Y ATM targets `.00380221702648` and `.00401579081787`.
    let planted = TenorOptionletCorrelation::ExponentialDecay {
        rho_inf: 0.30,
        beta: 0.84,
    };
    let tr6 =
        TenorOptionletTransport::new(i3.clone(), i6.clone(), today(), act365.clone()).unwrap();
    let tr12 =
        TenorOptionletTransport::new(i3.clone(), i12.clone(), today(), act365.clone()).unwrap();
    let s6 = tr6.section(d_2y, &m3, &m6, &planted).unwrap();
    let s12 = tr12.section(d_2y, &m3, &m12, &planted).unwrap();
    let v6_atm = s6
        .volatility(s6.target_forward, |d, k| cubic_smile.quote(d, k))
        .unwrap();
    let v12_atm = s12
        .volatility(s12.target_forward, |d, k| cubic_smile.quote(d, k))
        .unwrap();
    assert!((v6_atm - 0.003802217026476659).abs() < 1e-15);
    assert!((v12_atm - 0.004015790817867244).abs() < 1e-15);

    // Fit `(rho_inf, beta)` from ONLY those two 2Y ATM observations!
    let fit = calibrate_tenor_optionlet_correlation(
        i3.clone(),
        today(),
        act365.clone(),
        &m3,
        &[
            (
                TenorCorrelationTarget {
                    target_index: i6.clone(),
                    fixing_date: d_2y,
                    strike: None,
                    target_normal_vol: 0.003802217026476659,
                },
                &m6,
            ),
            (
                TenorCorrelationTarget {
                    target_index: i12.clone(),
                    fixing_date: d_2y,
                    strike: None,
                    target_normal_vol: 0.004015790817867244,
                },
                &m12,
            ),
        ],
        |d, k| cubic_smile.quote(d, k),
        &TenorCorrelationFitConfig::default(),
    )
    .unwrap();

    assert!(
        (fit.rho_inf - 0.30).abs() < 1e-11,
        "rho_inf={}",
        fit.rho_inf
    );
    assert!((fit.beta - 0.84).abs() < 1e-10, "beta={}", fit.beta);
    assert!(fit.max_abs_error < 1e-15);
    assert!(fit.condition_number < 100.0);

    // Check held-out 18 market quotes from `edge-replay.tsv` across 2Y/6Y/15Y, 6M/12M, shifts -100bp/0/+130bp!
    let expected_18 = [
        (2, 6, -0.01, 0.005170018827840937),
        (2, 6, 0.0, 0.003802217026476659),
        (2, 6, 0.013, 0.006550611058950604),
        (6, 6, -0.01, 0.007194484670167613),
        (6, 6, 0.0, 0.007444565607294558),
        (6, 6, 0.013, 0.008578430637861945),
        (15, 6, -0.01, 0.007246998734222986),
        (15, 6, 0.0, 0.007453063999906911),
        (15, 6, 0.013, 0.007895927747480973),
        (2, 12, -0.01, 0.005174238495626127),
        (2, 12, 0.0, 0.004015790817867244),
        (2, 12, 0.013, 0.006588860127651066),
        (6, 12, -0.01, 0.006952641337423049),
        (6, 12, 0.0, 0.007220641421830179),
        (6, 12, 0.013, 0.008261113144079082),
        (15, 12, -0.01, 0.006970281127882751),
        (15, 12, 0.0, 0.007172529179176226),
        (15, 12, 0.013, 0.007596077446384231),
    ];
    let fitted_corr = TenorOptionletCorrelation::ExponentialDecay {
        rho_inf: fit.rho_inf,
        beta: fit.beta,
    };
    for (yrs, m_len, shift, expected_vol) in expected_18 {
        let d = cal
            .try_advance(
                today(),
                Period::Years(yrs),
                BusinessDayConvention::Following,
                false,
            )
            .unwrap();
        let vol = if m_len == 6 {
            let s = tr6.section(d, &m3, &m6, &fitted_corr).unwrap();
            s.volatility(s.target_forward + shift, |fd, k| cubic_smile.quote(fd, k))
                .unwrap()
        } else {
            let s = tr12.section(d, &m3, &m12, &fitted_corr).unwrap();
            s.volatility(s.target_forward + shift, |fd, k| cubic_smile.quote(fd, k))
                .unwrap()
        };
        assert!(
            (vol - expected_vol).abs() < 1e-13,
            "held-out {yrs}Y {m_len}M shift={shift}: got {vol}, expected {expected_vol}"
        );
    }

    // Falsifier: even 3 distinct strikes on the SAME 2Y 3M->6M fixing are rank-1 -> rejected!
    let rank1_attempt = calibrate_tenor_optionlet_correlation(
        i3,
        today(),
        act365.clone(),
        &m3,
        &[
            (
                TenorCorrelationTarget {
                    target_index: i6.clone(),
                    fixing_date: d_2y,
                    strike: Some(s6.target_forward - 0.01),
                    target_normal_vol: 0.005170018827840937,
                },
                &m6,
            ),
            (
                TenorCorrelationTarget {
                    target_index: i6.clone(),
                    fixing_date: d_2y,
                    strike: Some(s6.target_forward),
                    target_normal_vol: 0.003802217026476659,
                },
                &m6,
            ),
            (
                TenorCorrelationTarget {
                    target_index: i6,
                    fixing_date: d_2y,
                    strike: Some(s6.target_forward + 0.013),
                    target_normal_vol: 0.0065506110589506035,
                },
                &m6,
            ),
        ],
        |d, k| cubic_smile.quote(d, k),
        &TenorCorrelationFitConfig::default(),
    );
    assert!(matches!(rank1_attempt, Err(TenorVolError::RankDeficient)));
}

#[test]
fn swaption_transport_handles_6m_and_18m_and_exact_vs_legacy_strike_composition() {
    let cal = Arc::new(BitsetCalendar::target());
    let ib = make_ibor(3, 2, &cal);
    let it = make_ibor(6, 2, &cal);
    let hb = IndexFixings::empty(&ib);
    let ht = IndexFixings::empty(&it);
    let bond_dc = DayCounter::Thirty360(Thirty360Convention::BondBasis);

    // 1. Subyear `6M` swaption (failed all 189 cases in C++ due to integer-year truncation)
    // and fractional `18M` swaption!
    let (disc0, pb0, pt0) = scenario_curves(0);
    let mb0 = IndexMarket {
        as_of: today(),
        history: &hb,
        policy: Default::default(),
        forward: &pb0,
        curve_clock: &ACT365,
    };
    let mt0 = IndexMarket {
        as_of: today(),
        history: &ht,
        policy: Default::default(),
        forward: &pt0,
        curve_clock: &ACT360,
    };

    let transport = TenorSwaptionTransport::new(
        ib.clone(),
        it.clone(),
        Period::Months(12),
        Period::Months(6),
        bond_dc.clone(),
        DayCounter::Act360,
        today(),
        DayCounter::Act365Fixed,
    )
    .unwrap();

    let ex_1m = cal
        .try_advance(
            today(),
            Period::Months(1),
            BusinessDayConvention::Following,
            false,
        )
        .unwrap();

    // 6M subyear swaption works cleanly and maps S_f -> S_b under Exact mode!
    let sec_6m = transport
        .section(ex_1m, Period::Months(6), &mb0, &mt0, &disc0, &ACT360)
        .unwrap();
    assert!((sec_6m.swap_length - 0.5).abs() < 1e-12);
    assert!(
        (sec_6m.swap_rate_final - sec_6m.annuity_scaling * sec_6m.swap_rate_target).abs() < 1e-15
    );
    let kb_6m_atm = sec_6m
        .base_strike(sec_6m.swap_rate_final, TenorSwaptionStrikeMode::Exact)
        .unwrap();
    assert!((kb_6m_atm - sec_6m.swap_rate_base).abs() < 1e-16);

    // 18M swaption: uses true 18M maturity (offset 583 days, NOT C++'s truncated 400-day 12M swap!).
    let sec_18m = transport
        .section(ex_1m, Period::Months(18), &mb0, &mt0, &disc0, &ACT360)
        .unwrap();
    assert_eq!(sec_18m.maturity_date, today().add_days(583));
    assert!((sec_18m.swap_rate_final - 0.03525030601521918).abs() < 1e-15);

    // 2. Compare `Exact` vs `QuantLibLegacy` on 7Yx5Y (`scen = 1`, `months = 60`, `K = 0.053`, `#594`):
    // `data-check.log` line 12: legacy PV = `53852.89626503214`, exact composed PV = `54068.75622184435`
    // (a `$215.8599568` difference per 1M notional when c != 1!).
    let (disc1, pb1, pt1) = scenario_curves(1);
    let mb1 = IndexMarket {
        as_of: today(),
        history: &hb,
        policy: Default::default(),
        forward: &pb1,
        curve_clock: &ACT365,
    };
    let mt1 = IndexMarket {
        as_of: today(),
        history: &ht,
        policy: Default::default(),
        forward: &pt1,
        curve_clock: &ACT360,
    };
    let ex_7y = today().add_days(2556);
    let sec_7y5y = transport
        .section(ex_7y, Period::Months(60), &mb1, &mt1, &disc1, &ACT360)
        .unwrap();
    assert!((sec_7y5y.annuity_scaling - 1.0).abs() > 0.01);

    // Exact ATM mapping check: K = S_f maps identically to S_b, whereas Legacy misses S_b!
    let kb_exact_atm = sec_7y5y
        .base_strike(sec_7y5y.swap_rate_final, TenorSwaptionStrikeMode::Exact)
        .unwrap();
    let kb_legacy_atm = sec_7y5y
        .base_strike(
            sec_7y5y.swap_rate_final,
            TenorSwaptionStrikeMode::QuantLibLegacy,
        )
        .unwrap();
    assert!((kb_exact_atm - sec_7y5y.swap_rate_base).abs() < 1e-16);
    assert!((kb_legacy_atm - sec_7y5y.swap_rate_base).abs() > 3e-4);

    let vol_exact = sec_7y5y
        .volatility(0.053, TenorSwaptionStrikeMode::Exact, |q| {
            let t = DayCounter::Act365Fixed.year_fraction(today(), q.exercise, None, None);
            Ok(SwaptionVolQuote {
                model: OptionletModel::Normal,
                volatility: smile_shape(t, q.swap_length, q.strike, 1),
            })
        })
        .unwrap();
    let vol_legacy = sec_7y5y
        .volatility(0.053, TenorSwaptionStrikeMode::QuantLibLegacy, |q| {
            let t = DayCounter::Act365Fixed.year_fraction(today(), q.exercise, None, None);
            Ok(SwaptionVolQuote {
                model: OptionletModel::Normal,
                volatility: smile_shape(t, q.swap_length, q.strike, 1),
            })
        })
        .unwrap();
    assert!((vol_exact - 0.01605222669202406).abs() < 1e-15);
    assert!((vol_legacy - 0.015996597105147767).abs() < 1e-15);

    // Full physical swaption PV check for both modes against `data-check.log` (`#594`).
    let pay = SwapPayment {
        calendar: &cal,
        convention: BusinessDayConvention::ModifiedFollowing,
        lag_business_days: 0,
    };
    let target_swap = DatedIborSwap::from_schedules(
        &backward_schedule(sec_7y5y.effective_date, sec_7y5y.maturity_date, 6, &cal),
        &backward_schedule(sec_7y5y.effective_date, sec_7y5y.maturity_date, 6, &cal),
        DatedIborSwapTerms {
            side: SwapType::Payer,
            notional: 1e6,
            index: it.clone(),
            fixed_tenor: Period::Months(6),
            float_tenor: Period::Months(6),
            fixed_clock: DayCounter::Act360,
            float_clock: DayCounter::Act360,
            fixed_payment: pay,
            float_payment: pay,
            coupon_convention: IborCouponConvention::default(),
        },
    )
    .unwrap();
    let swaption = DatedEuropeanSwaption::new(
        target_swap.clone(),
        ex_7y,
        0.053,
        0.,
        DatedSwaptionSettlement::Physical,
    )
    .unwrap();

    let pv_exact = transport
        .price_swaption(
            &swaption,
            &target_swap,
            &mb1,
            &mt1,
            &disc1,
            &ACT360,
            false,
            |q| {
                let t = DayCounter::Act365Fixed.year_fraction(today(), q.exercise, None, None);
                Ok(SwaptionVolQuote {
                    model: OptionletModel::Normal,
                    volatility: smile_shape(t, q.swap_length, q.strike, 1),
                })
            },
        )
        .unwrap()
        .npv;
    let pv_legacy = transport
        .clone()
        .with_strike_mode(TenorSwaptionStrikeMode::QuantLibLegacy)
        .price_swaption(
            &swaption,
            &target_swap,
            &mb1,
            &mt1,
            &disc1,
            &ACT360,
            false,
            |q| {
                let t = DayCounter::Act365Fixed.year_fraction(today(), q.exercise, None, None);
                Ok(SwaptionVolQuote {
                    model: OptionletModel::Normal,
                    volatility: smile_shape(t, q.swap_length, q.strike, 1),
                })
            },
        )
        .unwrap()
        .npv;
    assert!((pv_exact - 54068.75622184435).abs() < 1e-8);
    assert!((pv_legacy - 53852.89626503214).abs() < 1e-8);
    assert!(((pv_exact - pv_legacy) - 215.8599568122081).abs() < 1e-7);

    // 3. Verify EUR swaption vol matrix 9 benchmarks from `edge-replay.tsv` (`marketSw`).
    let terms = [
        Period::Days(0),
        Period::Years(1),
        Period::Years(2),
        Period::Years(3),
        Period::Years(5),
        Period::Years(7),
        Period::Years(10),
        Period::Years(15),
        Period::Years(20),
        Period::Years(61),
    ];
    let disc_eur = KrugerZeroCurve::new(
        today(),
        &terms,
        &[
            -0.00147407,
            -0.001761684,
            -0.001736745,
            -0.00119244,
            0.000896055,
            0.003537077,
            0.007213824,
            0.011391278,
            0.013334611,
            0.013982809,
        ],
    );
    let p3_eur = KrugerZeroCurve::new(
        today(),
        &terms,
        &[
            -0.000483439,
            -0.000578569,
            -0.000383832,
            0.000272656,
            0.002478699,
            0.005100113,
            0.008750643,
            0.012788095,
            0.014534052,
            0.014942896,
        ],
    );
    let p6_eur = KrugerZeroCurve::new(
        today(),
        &terms,
        &[
            0.000233608,
            0.000218862,
            0.000504018,
            0.001240556,
            0.003554415,
            0.006153921,
            0.009688264,
            0.013521628,
            0.015136391,
            0.015377704,
        ],
    );
    let sw_tenors = vec![
        Period::Years(1),
        Period::Years(5),
        Period::Years(10),
        Period::Years(20),
        Period::Years(30),
    ];
    let sw_matrix = DatedSwaptionVolMatrix::from_tenors(
        today(),
        DayCounter::Act365Fixed,
        &cal,
        BusinessDayConvention::Following,
        &sw_tenors,
        sw_tenors.clone(),
        vec![
            vec![0.002616, 0.00468, 0.0056, 0.005852, 0.005823],
            vec![0.006213, 0.00643, 0.006622, 0.006124, 0.005958],
            vec![0.006658, 0.006723, 0.006602, 0.005802, 0.005464],
            vec![0.005728, 0.005814, 0.005663, 0.004689, 0.004276],
            vec![0.005041, 0.005059, 0.004746, 0.003927, 0.003608],
        ],
        SwaptionMatrixRegime::Normal,
        true,
    )
    .unwrap();
    let e_i3 = Arc::new(RateIndex::euribor(Period::Months(3)).unwrap());
    let e_i6 = Arc::new(RateIndex::euribor(Period::Months(6)).unwrap());
    let eh3 = IndexFixings::empty(&e_i3);
    let eh6 = IndexFixings::empty(&e_i6);
    let act365 = DayCounter::Act365Fixed;
    let em3 = IndexMarket {
        as_of: today(),
        history: &eh3,
        policy: Default::default(),
        forward: &p3_eur,
        curve_clock: &act365,
    };
    let em6 = IndexMarket {
        as_of: today(),
        history: &eh6,
        policy: Default::default(),
        forward: &p6_eur,
        curve_clock: &act365,
    };
    let svm = TenorSwaptionTransport::new(
        e_i3,
        e_i6,
        Period::Years(1),
        Period::Months(6),
        bond_dc,
        DayCounter::Act360,
        today(),
        act365.clone(),
    )
    .unwrap();
    // At ATM under `Exact`, sigma_{N,f}(S_f) == c * (1 + lambda) * sw_matrix(e, len, S_b).
    for yrs in [2, 6, 15] {
        let e = cal
            .try_advance(
                today(),
                Period::Years(yrs),
                BusinessDayConvention::Following,
                false,
            )
            .unwrap();
        for m in [18, 36, 60] {
            let sec = svm
                .section(e, Period::Months(m), &em3, &em6, &disc_eur, &act365)
                .unwrap();
            let v_out = sec
                .volatility(sec.swap_rate_final, TenorSwaptionStrikeMode::Exact, |q| {
                    Ok(sw_matrix.quote(q.exercise, q.swap_length, q.strike, true)?)
                })
                .unwrap();
            let v_base = sw_matrix
                .quote(e, sec.swap_length, sec.swap_rate_base, true)
                .unwrap()
                .volatility;
            assert!((v_out - sec.annuity_scaling * sec.slope * v_base).abs() < 1e-18);
        }
    }
}

#[test]
fn basis_cashflows_match_level_pv_and_reject_seasoned_amortizing_and_lagged_legs() {
    let cal = Arc::new(BitsetCalendar::target());
    let (disc, pb, _) = scenario_curves(0);
    let ib = make_ibor(3, 2, &cal);

    let start_1y = cal
        .try_advance(
            today(),
            Period::Years(1),
            BusinessDayConvention::Following,
            false,
        )
        .unwrap();
    let end_2y = cal
        .try_advance(
            start_1y,
            Period::Years(1),
            BusinessDayConvention::ModifiedFollowing,
            false,
        )
        .unwrap();
    let sched = backward_schedule(start_1y, end_2y, 3, &cal);
    let pay0 = SwapPayment {
        calendar: &cal,
        convention: BusinessDayConvention::ModifiedFollowing,
        lag_business_days: 0,
    };
    let swap_ok = DatedIborSwap::from_schedules(
        &backward_schedule(start_1y, end_2y, 12, &cal),
        &sched,
        DatedIborSwapTerms {
            side: SwapType::Payer,
            notional: 100.0,
            index: ib.clone(),
            fixed_tenor: Period::Months(12),
            float_tenor: Period::Months(3),
            fixed_clock: DayCounter::Act360,
            float_clock: DayCounter::Act360,
            fixed_payment: pay0,
            float_payment: pay0,
            coupon_convention: IborCouponConvention::default(),
        },
    )
    .unwrap();

    let hb = IndexFixings::empty(&ib);
    let mb = IndexMarket {
        as_of: today(),
        history: &hb,
        policy: Default::default(),
        forward: &pb,
        curve_clock: &ACT365,
    };

    // Valid future level-notional zero-lag leg matches exact floating leg PV (`1.964893863581298`)!
    let leg_pv = swap_ok
        .price(
            &mb,
            &disc,
            &ACT360,
            SwapValuationDates::at(today()),
            0.,
            1.,
            0.,
        )
        .unwrap()
        .floating_leg_npv;
    assert!((leg_pv - 1.9648938635812978).abs() < 1e-13);

    for mode in [
        TenorBasisSpreadMode::Continuous,
        TenorBasisSpreadMode::SimpleAdditive,
    ] {
        let cfs = TenorSwapCashFlows::from_swap(&swap_ok, pay0, &mb, &disc, &ACT360, mode).unwrap();
        let eq_pv = cfs.ibor.equivalent_pv(&disc, &ACT360).unwrap();
        assert!(
            (eq_pv - leg_pv).abs() < 1e-13,
            "mode={mode:?}: {eq_pv} vs {leg_pv}"
        );
        let mut malformed = cfs.ibor;
        malformed.float_weights.pop();
        assert!(malformed.equivalent_pv(&disc, &ACT360).is_err());
        malformed.float_dates.pop();
        assert!(malformed.equivalent_pv(&disc, &ACT360).is_err());
    }

    let resolve = |notionals: &[f64]| {
        TenorIborLegCashFlows::resolve(
            swap_ok.floating_leg(),
            notionals,
            pay0,
            &mb,
            &disc,
            &ACT360,
            TenorBasisSpreadMode::Continuous,
        )
    };
    assert!(resolve(&[1e-15; 4]).is_ok());
    for notionals in [
        [100., 70., 60., 45.],
        [1e-15, 1e-15, 0.0, 1e-15],
        [1e-15, 1e-15, 2e-15, 1e-15],
    ] {
        assert!(matches!(
            resolve(&notionals),
            Err(TenorVolError::AmortizingNotional)
        ));
    }

    // 2. Reject mismatched payment lag (`pay0` vs 10B-lagged swap) and accept matching 10B lag!
    let pay10 = SwapPayment {
        calendar: &cal,
        convention: BusinessDayConvention::ModifiedFollowing,
        lag_business_days: 10,
    };
    let swap_lag10 = DatedIborSwap::from_schedules(
        &backward_schedule(start_1y, end_2y, 12, &cal),
        &sched,
        DatedIborSwapTerms {
            side: SwapType::Payer,
            notional: 100.0,
            index: ib.clone(),
            fixed_tenor: Period::Months(12),
            float_tenor: Period::Months(3),
            fixed_clock: DayCounter::Act360,
            float_clock: DayCounter::Act360,
            fixed_payment: pay10,
            float_payment: pay10,
            coupon_convention: IborCouponConvention::default(),
        },
    )
    .unwrap();
    assert!(matches!(
        TenorSwapCashFlows::from_swap(
            &swap_lag10,
            pay0,
            &mb,
            &disc,
            &ACT360,
            TenorBasisSpreadMode::Continuous,
        ),
        Err(TenorVolError::UnsupportedPaymentLag)
    ));
    let lag10_pv = swap_lag10
        .price(
            &mb,
            &disc,
            &ACT360,
            SwapValuationDates::at(today()),
            0.,
            1.,
            0.,
        )
        .unwrap()
        .floating_leg_npv;
    for mode in [
        TenorBasisSpreadMode::Continuous,
        TenorBasisSpreadMode::SimpleAdditive,
    ] {
        let cfs_lag10 =
            TenorSwapCashFlows::from_swap(&swap_lag10, pay10, &mb, &disc, &ACT360, mode).unwrap();
        let eq_pv = cfs_lag10.ibor.equivalent_pv(&disc, &ACT360).unwrap();
        assert!(
            (eq_pv - lag10_pv).abs() < 1e-13,
            "lag10 mode={mode:?}: {eq_pv} vs {lag10_pv}"
        );
    }

    // 3. Reject seasoned swap (`start = today - 1M < as_of`)!
    let start_past = today().add_months(-1, false);
    let end_past = cal
        .try_advance(
            start_past,
            Period::Years(1),
            BusinessDayConvention::ModifiedFollowing,
            false,
        )
        .unwrap();
    let swap_seasoned = DatedIborSwap::from_schedules(
        &backward_schedule(start_past, end_past, 12, &cal),
        &backward_schedule(start_past, end_past, 3, &cal),
        DatedIborSwapTerms {
            side: SwapType::Payer,
            notional: 100.0,
            index: ib,
            fixed_tenor: Period::Months(12),
            float_tenor: Period::Months(3),
            fixed_clock: DayCounter::Act360,
            float_clock: DayCounter::Act360,
            fixed_payment: pay0,
            float_payment: pay0,
            coupon_convention: IborCouponConvention::default(),
        },
    )
    .unwrap();
    assert!(matches!(
        TenorSwapCashFlows::from_swap(
            &swap_seasoned,
            pay0,
            &mb,
            &disc,
            &ACT360,
            TenorBasisSpreadMode::Continuous,
        ),
        Err(TenorVolError::SeasonedSwap)
    ));

    // 4. Dual AD check on `TenorSwaptionTransport::section` wrt base & target curve rates.
    let ib3 = make_ibor(3, 2, &cal);
    let it6 = make_ibor(6, 2, &cal);
    let hb3 = IndexFixings::empty(&ib3);
    let ht6 = IndexFixings::empty(&it6);
    let tr_ad = TenorSwaptionTransport::new(
        ib3,
        it6,
        Period::Months(12),
        Period::Months(6),
        DayCounter::Thirty360(Thirty360Convention::BondBasis),
        DayCounter::Act360,
        today(),
        DayCounter::Act365Fixed,
    )
    .unwrap();
    let eval_vol = |a_t: Dual<2>| -> Dual<2> {
        let d_c = Curve::new(today(), Dual::from_value(0.028), 0.0008);
        let b_c = Curve::new(today(), Dual::from_value(0.018), 0.0017);
        let t_c = Curve::new(today(), a_t, 0.0011);
        let mb_ad = IndexMarket {
            as_of: today(),
            history: &hb3,
            policy: Default::default(),
            forward: &b_c,
            curve_clock: &ACT365,
        };
        let mt_ad = IndexMarket {
            as_of: today(),
            history: &ht6,
            policy: Default::default(),
            forward: &t_c,
            curve_clock: &ACT360,
        };
        let sec = tr_ad
            .section(start_1y, Period::Months(30), &mb_ad, &mt_ad, &d_c, &ACT360)
            .unwrap();
        sec.volatility(
            Dual::from_value(0.035),
            TenorSwaptionStrikeMode::Exact,
            |q| {
                let t = DayCounter::Act365Fixed.year_fraction(today(), q.exercise, None, None);
                Ok(SwaptionVolQuote {
                    model: OptionletModel::Normal,
                    volatility: smile_shape(t, q.swap_length, q.strike, 0),
                })
            },
        )
        .unwrap()
    };
    let ad = eval_vol(Dual::variable(0.034, 0));
    let eps = 1e-6;
    let fd = (eval_vol(Dual::from_value(0.034 + eps)).val
        - eval_vol(Dual::from_value(0.034 - eps)).val)
        / (2. * eps);
    assert!((ad.d[0] - fd).abs() < 1e-9);
}

#[test]
fn swaption_transport_strict_mode_cross_calendar_and_distinct_float_bdc_parity() {
    // Base index on TARGET with ModifiedFollowing vs target index on US Settlement with Following.
    // Effective 2025-05-30 -> Maturity 2028-05-30 (3Y) straddles US-only holidays (Jul 4, Nov 30/May 31
    // month-end rolls where Following moves into June while ModifiedFollowing rolls back into May).
    let cal_target = Arc::new(BitsetCalendar::target());
    let cal_us = Arc::new(BitsetCalendar::us_settlement());

    let base_idx = Arc::new(
        RateIndex::ibor(
            "EUR-3M-TARGET-MF",
            Period::Months(3),
            cal_target.clone(),
            2,
            BusinessDayConvention::ModifiedFollowing,
            true,
            DayCounter::Act360,
        )
        .unwrap(),
    );
    let targ_idx = Arc::new(
        RateIndex::ibor(
            "USD-6M-US-FOL",
            Period::Months(6),
            cal_us.clone(),
            2,
            BusinessDayConvention::Following,
            false,
            DayCounter::Act360,
        )
        .unwrap(),
    );

    let (disc, proj_base, proj_targ) = scenario_curves(0);
    let hb = IndexFixings::empty(&base_idx);
    let ht = IndexFixings::empty(&targ_idx);
    let mb = IndexMarket {
        as_of: today(),
        history: &hb,
        policy: Default::default(),
        forward: &proj_base,
        curve_clock: &ACT365,
    };
    let mt = IndexMarket {
        as_of: today(),
        history: &ht,
        policy: Default::default(),
        forward: &proj_targ,
        curve_clock: &ACT360,
    };

    // Maturity 2027-05-30 (Sunday) -> Following moves to Tue 2027-06-01 (May 31 is US Memorial Day!),
    // while TARGET ModifiedFollowing moves to Fri 2027-05-28: guarantees both calendar and BDC divergence.
    let ex = d(2025, 5, 28);
    let eff = d(2025, 5, 30);
    let mat = d(2027, 5, 30);

    let pay_base_flt = SwapPayment {
        calendar: &cal_target,
        convention: BusinessDayConvention::ModifiedFollowing,
        lag_business_days: 0,
    };
    let pay_targ_fix = SwapPayment {
        calendar: &cal_us,
        convention: BusinessDayConvention::ModifiedFollowing,
        lag_business_days: 0,
    };
    let pay_targ_flt = SwapPayment {
        calendar: &cal_us,
        convention: BusinessDayConvention::Following,
        lag_business_days: 0,
    };

    let fixed_sched = backward_schedule(eff, mat, 12, &cal_us);
    let float_sched = backward_schedule(eff, mat, 6, &cal_us);
    let target_swap = DatedIborSwap::from_schedules(
        &fixed_sched,
        &float_sched,
        DatedIborSwapTerms {
            side: SwapType::Payer,
            notional: 1_000_000.0,
            index: targ_idx.clone(),
            fixed_tenor: Period::Months(12),
            float_tenor: Period::Months(6),
            fixed_clock: DayCounter::Thirty360(Thirty360Convention::BondBasis),
            float_clock: DayCounter::Act360,
            fixed_payment: pay_targ_fix,
            float_payment: pay_targ_flt,
            coupon_convention: IborCouponConvention::default(),
        },
    )
    .unwrap();

    // Confirm at least one floating coupon payment date differs between TARGET/MF and US/Following.
    assert!(
        target_swap
            .floating_leg()
            .iter()
            .any(|c| c.payment_date() != pay_base_flt.pay(c.accrual_end()).unwrap()),
        "test setup must exercise distinct calendar/BDC floating payment dates"
    );

    // Strict mode (default: no payment_calendar / payment_convention override, no irregular lags).
    let transport = TenorSwaptionTransport::new(
        base_idx.clone(),
        targ_idx.clone(),
        Period::Months(12),
        Period::Months(12),
        DayCounter::Thirty360(Thirty360Convention::BondBasis),
        DayCounter::Thirty360(Thirty360Convention::BondBasis),
        today(),
        DayCounter::Act365Fixed,
    )
    .unwrap();

    let sec = transport
        .section_for_swap(ex, &target_swap, &mb, &mt, &disc, &ACT360)
        .unwrap();
    let tv = target_swap
        .price(
            &mt,
            &disc,
            &ACT360,
            SwapValuationDates::at(today()),
            0.0,
            1.0,
            0.0,
        )
        .unwrap();
    let actual_fair = tv.fair_fixed_rate.unwrap();
    let actual_unit_ann = tv.fixed_annuity / target_swap.notional();

    assert!(
        (sec.swap_rate_final - actual_fair).abs() < 1e-14,
        "strict-mode cross-calendar swap_rate_final mismatch: {} vs {}",
        sec.swap_rate_final,
        actual_fair
    );
    assert!(
        (sec.final_fixed_annuity - actual_unit_ann).abs() < 1e-14,
        "strict-mode cross-calendar final_fixed_annuity mismatch: {} vs {}",
        sec.final_fixed_annuity,
        actual_unit_ann
    );
    assert!(
        (sec.swap_rate_final - sec.annuity_scaling * sec.swap_rate_target).abs() < 1e-14,
        "3-swap rate consistency violated: {} vs {}",
        sec.swap_rate_final,
        sec.annuity_scaling * sec.swap_rate_target
    );
    let kb_atm = sec
        .base_strike(actual_fair, TenorSwaptionStrikeMode::Exact)
        .unwrap();
    assert!((kb_atm - sec.swap_rate_base).abs() < 1e-15);

    // price_swaption at ATM strike agrees exactly with direct Bachelier pricing at transported vol.
    let sw = DatedEuropeanSwaption::new(
        target_swap.clone(),
        ex,
        actual_fair,
        0.0,
        DatedSwaptionSettlement::Physical,
    )
    .unwrap();
    let base_vol_fn = |q: ql_rates::SwaptionVolQuery<f64>| {
        let t = DayCounter::Act365Fixed.year_fraction(today(), q.exercise, None, None);
        Ok(SwaptionVolQuote {
            model: OptionletModel::Normal,
            volatility: smile_shape(t, q.swap_length, q.strike, 0),
        })
    };
    let priced = transport
        .price_swaption(
            &sw,
            &target_swap,
            &mb,
            &mt,
            &disc,
            &ACT360,
            false,
            base_vol_fn,
        )
        .unwrap();
    let expected_vol = sec
        .volatility(actual_fair, TenorSwaptionStrikeMode::Exact, base_vol_fn)
        .unwrap();
    let expected_npv = tv.fixed_annuity
        * ql_vol::bachelier_price(
            actual_fair,
            actual_fair,
            expected_vol,
            sec.expiry_time,
            1.0,
            true,
        );
    assert!(
        (priced.npv - expected_npv).abs() < 1e-10,
        "price_swaption ATM parity mismatch: {} vs {}",
        priced.npv,
        expected_npv
    );

    // Dual AD parity wrt target curve rate on strict-mode cross-calendar section_for_swap.
    let eval_sf = |a_t: Dual<1>| -> Dual<1> {
        let d_c = Curve::new(today(), Dual::from_value(0.028), 0.0008);
        let b_c = Curve::new(today(), Dual::from_value(0.018), 0.0017);
        let t_c = Curve::new(today(), a_t, 0.0011);
        let mb_d = IndexMarket {
            as_of: today(),
            history: &hb,
            policy: Default::default(),
            forward: &b_c,
            curve_clock: &ACT365,
        };
        let mt_d = IndexMarket {
            as_of: today(),
            history: &ht,
            policy: Default::default(),
            forward: &t_c,
            curve_clock: &ACT360,
        };
        let s = transport
            .section_for_swap(ex, &target_swap, &mb_d, &mt_d, &d_c, &ACT360)
            .unwrap();
        s.swap_rate_final + s.slope * 0.01
    };
    let ad = eval_sf(Dual::variable(0.034, 0));
    let h = 1e-6;
    let fd = (eval_sf(Dual::from_value(0.034 + h)).val - eval_sf(Dual::from_value(0.034 - h)).val)
        / (2.0 * h);
    assert!(
        (ad.d[0] - fd).abs() < 1e-9,
        "cross-calendar AD mismatch: {} vs {fd}",
        ad.d[0]
    );
}

#[test]
fn swaption_transport_endpoint_roll_irregular_lag_and_strict_contractual_schedules() {
    let as_of = d(2024, 6, 14);
    let cal_target = Arc::new(BitsetCalendar::target());
    let cal_us = Arc::new(BitsetCalendar::us_settlement());

    let disc = Curve::new(as_of, 0.028, 0.0008);
    let proj_base = Curve::new(as_of, 0.018, 0.0017);
    let proj_targ = Curve::new(as_of, 0.034, 0.0011);

    let base_idx = Arc::new(
        RateIndex::ibor(
            "EUR-3M-TARGET-MF",
            Period::Months(3),
            cal_target.clone(),
            2,
            BusinessDayConvention::ModifiedFollowing,
            true,
            DayCounter::Act360,
        )
        .unwrap(),
    );
    let targ_idx = Arc::new(
        RateIndex::ibor(
            "USD-6M-US-FOL",
            Period::Months(6),
            cal_us.clone(),
            2,
            BusinessDayConvention::Following,
            false,
            DayCounter::Act360,
        )
        .unwrap(),
    );
    let targ_idx_eom = Arc::new(
        RateIndex::ibor(
            "USD-6M-US-FOL-EOM",
            Period::Months(6),
            cal_us.clone(),
            2,
            BusinessDayConvention::Following,
            true,
            DayCounter::Act360,
        )
        .unwrap(),
    );

    let hb = IndexFixings::empty(&base_idx);
    let ht = IndexFixings::empty(&targ_idx);
    let ht_eom = IndexFixings::empty(&targ_idx_eom);
    let mb = IndexMarket {
        as_of,
        history: &hb,
        policy: Default::default(),
        forward: &proj_base,
        curve_clock: &ACT365,
    };
    let mt = IndexMarket {
        as_of,
        history: &ht,
        policy: Default::default(),
        forward: &proj_targ,
        curve_clock: &ACT360,
    };
    let mt_eom = IndexMarket {
        as_of,
        history: &ht_eom,
        policy: Default::default(),
        forward: &proj_targ,
        curve_clock: &ACT360,
    };

    let bond_dc = DayCounter::Thirty360(Thirty360Convention::BondBasis);

    // 1. +10B float payment lag on 1Y [2025-02-28, 2026-02-28] under with_irregular_payment_lags(true):
    //    slope must match the exact direct TSR bond-kernel functional in both Continuous and SimpleAdditive.
    let ex_1y = d(2025, 2, 26);
    let eff_1y = d(2025, 2, 28);
    let mat_1y = d(2026, 2, 28);
    let pay_us_fix0 = SwapPayment {
        calendar: &cal_us,
        convention: BusinessDayConvention::ModifiedFollowing,
        lag_business_days: 0,
    };
    let pay_us_flt10 = SwapPayment {
        calendar: &cal_us,
        convention: BusinessDayConvention::Following,
        lag_business_days: 10,
    };
    let fixed_1y = backward_schedule(eff_1y, mat_1y, 12, &cal_us);
    let float_1y = ScheduleBuilder::new(eff_1y, mat_1y, Period::Months(6), cal_us.clone())
        .convention(BusinessDayConvention::Following)
        .termination_convention(BusinessDayConvention::Unadjusted)
        .rule(DateGenerationRule::Backward)
        .end_of_month(false)
        .try_build()
        .unwrap();
    let swap_lag10 = DatedIborSwap::from_schedules(
        &fixed_1y,
        &float_1y,
        DatedIborSwapTerms {
            side: SwapType::Payer,
            notional: 1_000_000.0,
            index: targ_idx.clone(),
            fixed_tenor: Period::Months(12),
            float_tenor: Period::Months(6),
            fixed_clock: bond_dc.clone(),
            float_clock: ACT360,
            fixed_payment: pay_us_fix0,
            float_payment: pay_us_flt10,
            coupon_convention: IborCouponConvention::default(),
        },
    )
    .unwrap();

    let pay_base_0 = SwapPayment {
        calendar: &cal_target,
        convention: BusinessDayConvention::ModifiedFollowing,
        lag_business_days: 0,
    };
    let base_fixed_1y = backward_schedule(eff_1y, mat_1y, 12, &cal_target);
    let base_float_1y = ScheduleBuilder::new(eff_1y, mat_1y, Period::Months(3), cal_target.clone())
        .convention(BusinessDayConvention::ModifiedFollowing)
        .termination_convention(BusinessDayConvention::Unadjusted)
        .rule(DateGenerationRule::Backward)
        .end_of_month(true)
        .try_build()
        .unwrap();
    let base_swap_1y = DatedIborSwap::from_schedules(
        &base_fixed_1y,
        &base_float_1y,
        DatedIborSwapTerms {
            side: SwapType::Payer,
            notional: 1.0,
            index: base_idx.clone(),
            fixed_tenor: Period::Months(12),
            float_tenor: Period::Months(3),
            fixed_clock: bond_dc.clone(),
            float_clock: ACT360,
            fixed_payment: pay_base_0,
            float_payment: pay_base_0,
            coupon_convention: IborCouponConvention::default(),
        },
    )
    .unwrap();

    for mode in [
        TenorBasisSpreadMode::Continuous,
        TenorBasisSpreadMode::SimpleAdditive,
    ] {
        let tr_irreg = TenorSwaptionTransport::new(
            base_idx.clone(),
            targ_idx.clone(),
            Period::Months(12),
            Period::Months(12),
            bond_dc.clone(),
            bond_dc.clone(),
            as_of,
            ACT365,
        )
        .unwrap()
        .with_spread_mode(mode)
        .with_irregular_payment_lags(true);

        let sec = tr_irreg
            .section_for_swap(ex_1y, &swap_lag10, &mb, &mt, &disc, &ACT360)
            .unwrap();

        let cfs_base =
            TenorSwapCashFlows::from_swap(&base_swap_1y, pay_base_0, &mb, &disc, &ACT360, mode)
                .unwrap();
        let h_fix = *cfs_base.fixed_times.last().unwrap();
        let unit_n = vec![1.0; swap_lag10.floating_leg().len()];
        let ibor_targ = TenorIborLegCashFlows::resolve_actual_payments(
            swap_lag10.floating_leg(),
            &unit_n,
            eff_1y,
            &mt,
            &disc,
            &ACT360,
            mode,
        )
        .unwrap();
        let exact_slope: f64 = ibor_targ
            .float_weights
            .iter()
            .zip(&ibor_targ.float_times)
            .map(|(&w, &t)| w * (sec.u * (h_fix - t) + sec.v))
            .sum();
        assert!(
            (sec.slope - exact_slope).abs() < 1e-14,
            "irregular +10B slope mismatch ({mode:?}): got {}, exact TSR kernel {}",
            sec.slope,
            exact_slope
        );
        assert!(
            sec.slope > 1.04,
            "expected +10B maturity duration shift (~1.04+), got {} ({mode:?})",
            sec.slope
        );
    }

    // 2. 0B-lag cross-calendar swap [2025-05-30, 2027-05-30] (Sunday maturity):
    //    strict mode, irregular mode, and section_for_dates must all agree identically.
    let ex_2y = d(2025, 5, 28);
    let eff_2y = d(2025, 5, 30);
    let mat_2y = d(2027, 5, 30);
    let pay_us_flt0 = SwapPayment {
        calendar: &cal_us,
        convention: BusinessDayConvention::Following,
        lag_business_days: 0,
    };
    let swap_cc = DatedIborSwap::from_schedules(
        &backward_schedule(eff_2y, mat_2y, 12, &cal_us),
        &ScheduleBuilder::new(eff_2y, mat_2y, Period::Months(6), cal_us.clone())
            .convention(BusinessDayConvention::Following)
            .termination_convention(BusinessDayConvention::Unadjusted)
            .rule(DateGenerationRule::Backward)
            .end_of_month(false)
            .try_build()
            .unwrap(),
        DatedIborSwapTerms {
            side: SwapType::Payer,
            notional: 1_000_000.0,
            index: targ_idx.clone(),
            fixed_tenor: Period::Months(12),
            float_tenor: Period::Months(6),
            fixed_clock: bond_dc.clone(),
            float_clock: ACT360,
            fixed_payment: pay_us_fix0,
            float_payment: pay_us_flt0,
            coupon_convention: IborCouponConvention::default(),
        },
    )
    .unwrap();
    let tr_strict = TenorSwaptionTransport::new(
        base_idx.clone(),
        targ_idx.clone(),
        Period::Months(12),
        Period::Months(12),
        bond_dc.clone(),
        bond_dc.clone(),
        as_of,
        ACT365,
    )
    .unwrap();
    let tr_irreg0 = tr_strict.clone().with_irregular_payment_lags(true);
    let sec_strict = tr_strict
        .section_for_swap(ex_2y, &swap_cc, &mb, &mt, &disc, &ACT360)
        .unwrap();
    let sec_irreg = tr_irreg0
        .section_for_swap(ex_2y, &swap_cc, &mb, &mt, &disc, &ACT360)
        .unwrap();
    let sec_dates = tr_strict
        .section_for_dates(ex_2y, eff_2y, mat_2y, &mb, &mt, &disc, &ACT360)
        .unwrap();
    assert!((sec_strict.slope - sec_irreg.slope).abs() < 1e-15);
    assert!((sec_strict.lambda - sec_irreg.lambda).abs() < 1e-15);
    assert!((sec_strict.swap_rate_final - sec_irreg.swap_rate_final).abs() < 1e-15);
    assert!((sec_strict.slope - sec_dates.slope).abs() < 1e-14);
    assert!((sec_strict.swap_rate_final - sec_dates.swap_rate_final).abs() < 1e-14);

    // 3. Strict-mode section_for_swap exact fair rate & ATM price_swaption parity on:
    //    (a) 2Y EOM swap [2025-02-28, 2027-02-28] on USD-6M (Following, EOM=true), and
    //    (b) 2Y3M Forward-rule stub swap [2025-05-30, 2027-08-30].
    let mat_eom = d(2027, 2, 28);
    let eom_fixed = ScheduleBuilder::new(eff_1y, mat_eom, Period::Months(12), cal_us.clone())
        .convention(BusinessDayConvention::ModifiedFollowing)
        .termination_convention(BusinessDayConvention::Unadjusted)
        .rule(DateGenerationRule::Backward)
        .end_of_month(false)
        .try_build()
        .unwrap();
    let eom_float = ScheduleBuilder::new(eff_1y, mat_eom, Period::Months(6), cal_us.clone())
        .convention(BusinessDayConvention::Following)
        .termination_convention(BusinessDayConvention::Unadjusted)
        .rule(DateGenerationRule::Backward)
        .end_of_month(true)
        .try_build()
        .unwrap();
    let swap_eom = DatedIborSwap::from_schedules(
        &eom_fixed,
        &eom_float,
        DatedIborSwapTerms {
            side: SwapType::Payer,
            notional: 10_000_000.0,
            index: targ_idx_eom.clone(),
            fixed_tenor: Period::Months(12),
            float_tenor: Period::Months(6),
            fixed_clock: bond_dc.clone(),
            float_clock: ACT360,
            fixed_payment: pay_us_fix0,
            float_payment: pay_us_flt0,
            coupon_convention: IborCouponConvention::default(),
        },
    )
    .unwrap();
    let tr_eom = TenorSwaptionTransport::new(
        base_idx.clone(),
        targ_idx_eom.clone(),
        Period::Months(12),
        Period::Months(12),
        bond_dc.clone(),
        bond_dc.clone(),
        as_of,
        ACT365,
    )
    .unwrap();
    let sec_eom_swap = tr_eom
        .section_for_swap(ex_1y, &swap_eom, &mb, &mt_eom, &disc, &ACT360)
        .unwrap();
    let sec_eom_dates = tr_eom
        .section_for_dates(ex_1y, eff_1y, mat_eom, &mb, &mt_eom, &disc, &ACT360)
        .unwrap();
    let tv_eom = swap_eom
        .price(
            &mt_eom,
            &disc,
            &ACT360,
            SwapValuationDates::at(as_of),
            0.0,
            1.0,
            0.0,
        )
        .unwrap();
    let fair_eom = tv_eom.fair_fixed_rate.unwrap();
    assert!((sec_eom_swap.swap_rate_final - fair_eom).abs() < 1e-14);
    assert!((sec_eom_dates.swap_rate_final - fair_eom).abs() < 1e-14);
    assert!((sec_eom_swap.slope - sec_eom_dates.slope).abs() < 1e-14);
    assert!(
        (sec_eom_swap
            .base_strike(fair_eom, TenorSwaptionStrikeMode::Exact)
            .unwrap()
            - sec_eom_swap.swap_rate_base)
            .abs()
            < 1e-15
    );
    let sw_eom = DatedEuropeanSwaption::new(
        swap_eom.clone(),
        ex_1y,
        fair_eom,
        0.0,
        DatedSwaptionSettlement::Physical,
    )
    .unwrap();
    let skewed_smile = |q: ql_rates::SwaptionVolQuery<f64>| {
        Ok(SwaptionVolQuote {
            model: OptionletModel::Normal,
            volatility: 0.0080 - 0.25 * (q.strike - q.forward),
        })
    };
    let pv_eom = tr_eom
        .price_swaption(
            &sw_eom,
            &swap_eom,
            &mb,
            &mt_eom,
            &disc,
            &ACT360,
            false,
            skewed_smile,
        )
        .unwrap()
        .npv;
    let vol_eom_atm = sec_eom_swap
        .volatility(fair_eom, TenorSwaptionStrikeMode::Exact, skewed_smile)
        .unwrap();
    let expected_eom_npv = tv_eom.fixed_annuity
        * ql_vol::bachelier_price(
            fair_eom,
            fair_eom,
            vol_eom_atm,
            sec_eom_swap.expiry_time,
            1.0,
            true,
        );
    assert!(
        (pv_eom - expected_eom_npv).abs() < 1e-10,
        "2Y EOM ATM price_swaption mismatch: {pv_eom} vs {expected_eom_npv}"
    );

    // (b) 2Y3M Forward-rule stub swap [2025-05-30, 2027-08-30]:
    let mat_stub = d(2027, 8, 30);
    let fwd_fixed = ScheduleBuilder::new(eff_2y, mat_stub, Period::Months(12), cal_us.clone())
        .convention(BusinessDayConvention::ModifiedFollowing)
        .termination_convention(BusinessDayConvention::Unadjusted)
        .rule(DateGenerationRule::Forward)
        .end_of_month(false)
        .try_build()
        .unwrap();
    let fwd_float = ScheduleBuilder::new(eff_2y, mat_stub, Period::Months(6), cal_us.clone())
        .convention(BusinessDayConvention::Following)
        .termination_convention(BusinessDayConvention::Unadjusted)
        .rule(DateGenerationRule::Forward)
        .end_of_month(false)
        .try_build()
        .unwrap();
    let swap_fwd_stub = DatedIborSwap::from_schedules(
        &fwd_fixed,
        &fwd_float,
        DatedIborSwapTerms {
            side: SwapType::Payer,
            notional: 10_000_000.0,
            index: targ_idx.clone(),
            fixed_tenor: Period::Months(12),
            float_tenor: Period::Months(6),
            fixed_clock: bond_dc.clone(),
            float_clock: ACT360,
            fixed_payment: pay_us_fix0,
            float_payment: pay_us_flt0,
            coupon_convention: IborCouponConvention::default(),
        },
    )
    .unwrap();
    let sec_stub_strict = tr_strict
        .section_for_swap(ex_2y, &swap_fwd_stub, &mb, &mt, &disc, &ACT360)
        .unwrap();
    let sec_stub_irreg = tr_irreg0
        .section_for_swap(ex_2y, &swap_fwd_stub, &mb, &mt, &disc, &ACT360)
        .unwrap();
    let tv_stub = swap_fwd_stub
        .price(
            &mt,
            &disc,
            &ACT360,
            SwapValuationDates::at(as_of),
            0.0,
            1.0,
            0.0,
        )
        .unwrap();
    let fair_stub = tv_stub.fair_fixed_rate.unwrap();
    assert!((sec_stub_strict.swap_rate_final - fair_stub).abs() < 1e-14);
    assert!(
        (sec_stub_strict.final_fixed_annuity - tv_stub.fixed_annuity / 10_000_000.0).abs() < 1e-14
    );
    assert!(
        (sec_stub_strict.swap_rate_final
            - sec_stub_strict.annuity_scaling * sec_stub_strict.swap_rate_target)
            .abs()
            < 1e-14
    );
    assert!((sec_stub_strict.slope - sec_stub_irreg.slope).abs() < 1e-15);
    assert!(
        (sec_stub_strict
            .base_strike(fair_stub, TenorSwaptionStrikeMode::Exact)
            .unwrap()
            - sec_stub_strict.swap_rate_base)
            .abs()
            < 1e-15
    );
}

#[test]
fn price_swaption_rejects_mismatched_target_swap_and_to_normal_vol_rolls_back_tape() {
    let cal = Arc::new(BitsetCalendar::target());
    let ib = make_ibor(3, 2, &cal);
    let it = make_ibor(6, 2, &cal);
    let hb = IndexFixings::empty(&ib);
    let ht = IndexFixings::empty(&it);
    let (disc, proj_b, proj_t) = scenario_curves(1);
    let mb = IndexMarket {
        as_of: today(),
        history: &hb,
        policy: Default::default(),
        forward: &proj_b,
        curve_clock: &ACT365,
    };
    let mt = IndexMarket {
        as_of: today(),
        history: &ht,
        policy: Default::default(),
        forward: &proj_t,
        curve_clock: &ACT360,
    };

    let transport = TenorSwaptionTransport::new(
        ib.clone(),
        it.clone(),
        Period::Months(6),
        Period::Months(6),
        DayCounter::Act360,
        DayCounter::Act360,
        today(),
        DayCounter::Act365Fixed,
    )
    .unwrap();
    let ex_7y = today().add_days(2556);
    let eff = it.value_date(ex_7y).unwrap();
    let pay = SwapPayment {
        calendar: &cal,
        convention: BusinessDayConvention::ModifiedFollowing,
        lag_business_days: 0,
    };
    let mk_swap = |years: i32, side: SwapType, notional: f64, fixed_dc: DayCounter| {
        let mat = eff.add_months(12 * years, false);
        DatedIborSwap::from_schedules(
            &backward_schedule(eff, mat, 6, &cal),
            &backward_schedule(eff, mat, 6, &cal),
            DatedIborSwapTerms {
                side,
                notional,
                index: it.clone(),
                fixed_tenor: Period::Months(6),
                float_tenor: Period::Months(6),
                fixed_clock: fixed_dc,
                float_clock: DayCounter::Act360,
                fixed_payment: pay,
                float_payment: pay,
                coupon_convention: IborCouponConvention::default(),
            },
        )
        .unwrap()
    };

    let swap_5y = mk_swap(5, SwapType::Payer, 1e6, DayCounter::Act360);
    let swaption_5y = DatedEuropeanSwaption::new(
        swap_5y.clone(),
        ex_7y,
        0.053,
        0.0,
        DatedSwaptionSettlement::Physical,
    )
    .unwrap();

    let mismatched_swaps = [
        mk_swap(2, SwapType::Payer, 1e6, DayCounter::Act360),
        mk_swap(5, SwapType::Receiver, 1e6, DayCounter::Act360),
        mk_swap(5, SwapType::Payer, 2e6, DayCounter::Act360),
        mk_swap(5, SwapType::Payer, 1e6, DayCounter::Act365Fixed),
    ];
    for other_swap in &mismatched_swaps {
        let err = transport.price_swaption(
            &swaption_5y,
            other_swap,
            &mb,
            &mt,
            &disc,
            &ACT360,
            false,
            |_| {
                Ok(SwaptionVolQuote {
                    model: OptionletModel::Normal,
                    volatility: 0.01,
                })
            },
        );
        assert!(
            matches!(err, Err(TenorVolError::InvalidIndex)),
            "expected Err(InvalidIndex) for mismatched target_swap, got {err:?}"
        );
    }

    // Verify TapeScope::rollback_on_err on to_normal_annual_vol leaks zero ArenaTape ops.
    let guard = TapeScope::guard();
    let f = TapeScope::with_active(|t| t.input(0.03));
    let k_diff = TapeScope::with_active(|t| t.input(0.05));
    let k_otm = TapeScope::with_active(|t| t.input(0.95));
    let v_zero = TapeScope::with_active(|t| t.input(0.0));
    let v_pos = TapeScope::with_active(|t| t.input(0.20));
    let shift = TapeScope::with_active(|t| t.input(0.01));
    let neg_shift = TapeScope::with_active(|t| t.input(-0.02));
    let len_before = TapeScope::with_active(|t| t.len());

    let e1 = to_normal_annual_vol(
        f,
        k_diff,
        1.0,
        SwaptionVolQuote {
            model: OptionletModel::ShiftedLognormal { shift },
            volatility: v_zero,
        },
    );
    assert!(e1.is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), len_before);

    let e2 = to_normal_annual_vol(
        f,
        k_otm,
        0.01,
        SwaptionVolQuote {
            model: OptionletModel::ShiftedLognormal { shift },
            volatility: v_pos,
        },
    );
    assert!(e2.is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), len_before);

    let e3 = to_normal_annual_vol(
        f,
        k_diff,
        1.0,
        SwaptionVolQuote {
            model: OptionletModel::ShiftedLognormal { shift: neg_shift },
            volatility: v_pos,
        },
    );
    assert!(e3.is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), len_before);

    let mut tape: ArenaTape = guard.stop().unwrap();
    tape.clear();
}

#[test]
fn fixed_atm_zero_volatility_retains_normal_vega_on_the_reverse_tape() {
    let guard = TapeScope::guard_with_hessian();
    let [f, k, v, s] = TapeScope::with_active(|t| [0.03, 0.03, 0., 0.01].map(|x| t.input(x)));
    let convert = |strike| {
        to_normal_annual_vol(
            f,
            strike,
            1.,
            SwaptionVolQuote {
                model: OptionletModel::ShiftedLognormal { shift: s },
                volatility: v,
            },
        )
    };
    let before = TapeScope::with_active(|t| t.len());
    assert!(matches!(
        convert(k),
        Err(TenorVolError::Optionlet(
            ql_vol::OptionletError::NotIdentified
        ))
    ));
    assert_eq!(before, TapeScope::with_active(|t| t.len()));
    let value = convert(f).unwrap();
    let (_, g, h) = guard
        .stop()
        .unwrap()
        .value_grad_and_hessian(&value, &[f, s, v]);
    assert_eq!(g, [0., 0., 0.04]);
    assert_eq!((h[0][2], h[1][2]), (1., 1.));
}

#[test]
fn optionlet_failures_restore_the_callers_tape() {
    let _guard = TapeScope::guard_with_hessian();
    let rate = TapeScope::with_active(|t| t.input(0.02));
    let c = ql_curves::FlatForwardCurve::new(today(), rate);
    let cal = Arc::new(BitsetCalendar::target());
    let ib = make_ibor(3, 2, &cal);
    let it = make_ibor(6, 2, &cal);
    let hb = IndexFixings::empty(&ib);
    let ht = IndexFixings::empty(&it);
    let mb = IndexMarket {
        as_of: today(),
        history: &hb,
        policy: Default::default(),
        forward: &c,
        curve_clock: &ACT365,
    };
    let mt = IndexMarket { history: &ht, ..mb };
    let tr = TenorOptionletTransport::new(ib, it, today(), ACT365).unwrap();
    let date = today().add_days(1);
    let mark = || TapeScope::with_active(|t| (t.len(), t.mark()));
    let section = tr
        .section(
            date,
            &mb,
            &mt,
            &TenorOptionletCorrelation::constant_off_diagonal(2, rate),
        )
        .unwrap();
    let bad = TenorOptionletCorrelation::constant_off_diagonal(2, ql_ad::TapeVar::from_f64(1.1));
    TapeScope::set_mark();
    let before_bad = mark();
    assert!(matches!(
        tr.section(date, &mb, &mt, &bad),
        Err(TenorVolError::InvalidCorrelation)
    ));
    assert_eq!(mark(), before_bad);
    let mut calls = 0;
    let quote = section.volatility(rate, |_, k| {
        calls += 1;
        if calls == 2 {
            return Err(TenorVolError::InvalidVolatility);
        }
        Ok(SwaptionVolQuote {
            model: OptionletModel::Normal,
            volatility: k * 0.1,
        })
    });
    assert!(quote.is_err() && calls == 2);
    assert_eq!(mark(), before_bad);
    let smile = LagrangeCubicOptionletSmile::new(
        today(),
        ACT365,
        vec![date, date.add_days(1)],
        vec![0., 0.01],
        vec![vec![0.01, 0.]; 2],
        OptionletModel::Normal,
    )
    .unwrap();
    assert!(smile.quote(date, rate).is_err());
    assert_eq!(mark(), before_bad);
}

#[test]
fn optionlet_transport_keeps_tiny_and_large_component_scales() {
    let cal = Arc::new(BitsetCalendar::target());
    let ib = make_ibor(3, 2, &cal);
    let it = make_ibor(6, 2, &cal);
    let hb = IndexFixings::empty(&ib);
    let ht = IndexFixings::empty(&it);
    let c = ql_curves::FlatForwardCurve::new(today(), -0.007);
    let mb = IndexMarket {
        as_of: today(),
        history: &hb,
        policy: Default::default(),
        forward: &c,
        curve_clock: &ACT365,
    };
    let mt = IndexMarket { history: &ht, ..mb };
    let tr = TenorOptionletTransport::new(ib.clone(), it, today(), ACT365).unwrap();
    let d = today().add_days(1);
    for rho in [1., -1.] {
        let mut sec = tr
            .section(
                d,
                &mb,
                &mt,
                &TenorOptionletCorrelation::constant_off_diagonal(2, rho),
            )
            .unwrap();
        for sigma in [1e-200, 1., 1e200] {
            let vols = [sigma, sigma * (1. + 1e-9)];
            let wa = sec.components[0].weight;
            let wb = sec.components[1].weight;
            let a = vols[0] / wa;
            let b = vols[1] / wb;
            let expected = (wa * a + rho * (wb * b)).abs();
            let vol = sec
                .volatility(0., |fix, _| {
                    Ok(SwaptionVolQuote {
                        model: OptionletModel::Normal,
                        volatility: if fix == sec.components[0].fixing_date {
                            a
                        } else {
                            b
                        },
                    })
                })
                .unwrap();
            assert!((vol / expected - 1.).abs() < 1e-13, "{vol} vs {expected}");
        }
        sec.components.push(sec.components[0]);
        assert!(
            sec.volatility(0., |_, _| Ok(SwaptionVolQuote {
                model: OptionletModel::Normal,
                volatility: 0.01
            }))
            .is_err()
        );
    }
    let target = make_ibor(9, 2, &cal);
    let history = IndexFixings::empty(&target);
    let nine = IndexMarket {
        history: &history,
        ..mb
    };
    let transport = TenorOptionletTransport::new(ib, target, today(), ACT365).unwrap();
    let corr = TenorOptionletCorrelation::Matrix(vec![
        vec![1., 1., -1.],
        vec![1., 1., -1.],
        vec![-1., -1., 1.],
    ]);
    let sec = transport.section(d, &mb, &nine, &corr).unwrap();
    let sizes = [0.2, 0.3, 0.5000000001];
    let actual = sec
        .volatility(0., |date, _| {
            let i = sec
                .components
                .iter()
                .position(|c| c.fixing_date == date)
                .unwrap();
            Ok(SwaptionVolQuote {
                model: OptionletModel::Normal,
                volatility: sizes[i] / sec.components[i].weight,
            })
        })
        .unwrap();
    assert!((actual - 1e-10).abs() < 2e-16, "{actual}");
}

#[test]
fn correlation_fit_rejects_nonfinite_boxes_and_guesses_before_requesting_quotes() {
    let cal = Arc::new(BitsetCalendar::target());
    let ib = make_ibor(3, 2, &cal);
    let it = make_ibor(6, 2, &cal);
    let hb = IndexFixings::empty(&ib);
    let ht = IndexFixings::empty(&it);
    let c = ql_curves::FlatForwardCurve::new(today(), 0.02);
    let mb = IndexMarket {
        as_of: today(),
        history: &hb,
        policy: Default::default(),
        forward: &c,
        curve_clock: &ACT365,
    };
    let mt = IndexMarket { history: &ht, ..mb };
    let target = TenorCorrelationTarget {
        target_index: it,
        fixing_date: today().add_days(1),
        strike: None,
        target_normal_vol: 0.01,
    };
    for cfg in [
        TenorCorrelationFitConfig {
            rho_bounds: (f64::NAN, 0.9),
            ..Default::default()
        },
        TenorCorrelationFitConfig {
            beta_bounds: (0., f64::INFINITY),
            ..Default::default()
        },
        TenorCorrelationFitConfig {
            initial_guesses: vec![(0.2, f64::NAN)],
            ..Default::default()
        },
    ] {
        let mut calls = 0;
        let result = calibrate_tenor_optionlet_correlation(
            ib.clone(),
            today(),
            ACT365,
            &mb,
            &[(target.clone(), &mt), (target.clone(), &mt)],
            |_, _| {
                calls += 1;
                Ok(SwaptionVolQuote {
                    model: OptionletModel::Normal,
                    volatility: 0.01,
                })
            },
            &cfg,
        );
        assert!(matches!(result, Err(TenorVolError::InvalidCorrelation)));
        assert_eq!(calls, 0);
    }
}

#[test]
fn payment_lagged_basis_reconstructs_small_signed_ibor_cash() {
    let cal = Arc::new(BitsetCalendar::target());
    let ib = make_ibor(3, 2, &cal);
    let hb = IndexFixings::empty(&ib);
    let obs = ib.resolve(today().add_days(1)).unwrap();
    let pay = SwapPayment {
        calendar: &cal,
        convention: BusinessDayConvention::Following,
        lag_business_days: 3,
    };
    let date = pay.pay(obs.maturity_date).unwrap();
    let c = IborCoupon::resolve(
        ib,
        obs.value_date,
        obs.maturity_date,
        date,
        ACT360,
        None,
        IborCouponConvention::default(),
    )
    .unwrap();
    for r in [-1e-20, 1e-20] {
        let fwd = ql_curves::FlatForwardCurve::new(today(), Dual2::<2>::variable(r, 0));
        let m = IndexMarket {
            as_of: today(),
            history: &hb,
            policy: Default::default(),
            forward: &fwd,
            curve_clock: &ACT365,
        };
        let disc = ql_curves::FlatForwardCurve::new(today(), Dual2::<2>::variable(-r * 2., 1));
        let expected = c.value(&m, 1., Dual2::one(), Dual2::zero()).unwrap().amount
            * disc.discount_factor(ACT365.year_fraction(today(), date, None, None));
        for mode in [
            TenorBasisSpreadMode::Continuous,
            TenorBasisSpreadMode::SimpleAdditive,
        ] {
            let leg = TenorIborLegCashFlows::resolve(
                std::slice::from_ref(&c),
                &[1.],
                pay,
                &m,
                &disc,
                &ACT365,
                mode,
            )
            .unwrap();
            let pv = leg.equivalent_pv(&disc, &ACT365).unwrap();
            assert!(
                (pv.val / expected.val - 1.).abs() < 2e-14,
                "{mode:?} {pv:?} vs {expected:?}"
            );
            for i in 0..2 {
                assert!((pv.d1[i] - expected.d1[i]).abs() < 2e-15);
                for j in 0..2 {
                    assert!((pv.d2[i][j] - expected.d2[i][j]).abs() < 2e-15);
                }
            }
        }
    }
}

#[test]
fn correlation_fit_keeps_the_same_parameters_when_all_quote_units_change() {
    let cal = Arc::new(BitsetCalendar::target());
    let base = make_ibor(3, 2, &cal);
    let targets = [6, 12, 18].map(|tenor| make_ibor(tenor, 2, &cal));
    let hb = IndexFixings::empty(&base);
    let hs = targets.each_ref().map(|idx| IndexFixings::empty(idx));
    let curve = Curve::flat(today(), 0.02);
    let mb = IndexMarket {
        as_of: today(),
        history: &hb,
        forward: &curve,
        curve_clock: &ACT365,
        policy: Default::default(),
    };
    let markets = hs.each_ref().map(|h| IndexMarket { history: h, ..mb });
    let fixing = today().add_days(1);
    let loadings: Vec<_> = targets
        .iter()
        .zip(&markets)
        .map(|(index, market)| {
            let tr =
                TenorOptionletTransport::new(base.clone(), index.clone(), today(), ACT365).unwrap();
            let sec = tr
                .section(
                    fixing,
                    &mb,
                    market,
                    &TenorOptionletCorrelation::ExponentialDecay {
                        rho_inf: 0.3,
                        beta: 0.84,
                    },
                )
                .unwrap();
            let mut variance = 0.;
            for a in &sec.components {
                for b in &sec.components {
                    let rho = 0.3 + 0.7 * (-0.84 * (a.start_time - b.start_time).abs()).exp();
                    variance += a.weight * b.weight * rho;
                }
            }
            variance.sqrt()
        })
        .collect();
    for sigma in [0.01, 1e-310, 1e-200, 1e200, 1e308] {
        let quotes = targets
            .iter()
            .zip(&markets)
            .zip(&loadings)
            .map(|((index, m), factor)| {
                (
                    TenorCorrelationTarget {
                        target_index: index.clone(),
                        fixing_date: fixing,
                        strike: None,
                        target_normal_vol: sigma * factor,
                    },
                    m,
                )
            })
            .collect::<Vec<_>>();
        let fit = calibrate_tenor_optionlet_correlation(
            base.clone(),
            today(),
            ACT365,
            &mb,
            &quotes,
            |_, _| {
                Ok(SwaptionVolQuote {
                    model: OptionletModel::Normal,
                    volatility: sigma,
                })
            },
            &TenorCorrelationFitConfig {
                max_quote_error: sigma * 1e-9,
                ..Default::default()
            },
        )
        .unwrap_or_else(|e| panic!("sigma={sigma:e} {e:?}"));
        assert!(
            (fit.rho_inf - 0.3).abs() < 2e-8 && (fit.beta - 0.84).abs() < 2e-8,
            "{fit:?}"
        );
        assert!(fit.rms_error.is_finite() && fit.singular_values[1] > 0.);
    }
}
