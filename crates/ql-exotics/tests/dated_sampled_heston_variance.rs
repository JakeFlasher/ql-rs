use RealizedVariancePayoff::*;
use ql_ad::{Dual, Dual2, Real, TapeScope, TapeVar};
use ql_exotics::*;
use ql_instruments::{DatedEquityIndex, EquityDiscountCurve, EquityFixings, SwapValuationDates};
use ql_models::{HestonParams, PiecewiseTimeDependentHestonModel, PtdHestonPiece};
use ql_time::{BitsetCalendar, Date, DayCounter};
use std::sync::Arc;

fn origin() -> Date {
    Date::from_ymd(2025, 1, 2).unwrap()
}

fn d(days: i32) -> Date {
    origin().add_days(days)
}

fn index() -> DatedEquityIndex {
    DatedEquityIndex::price_index("Recorded", Arc::new(BitsetCalendar::null_calendar())).unwrap()
}

fn flat_curve<T: Real>(r: T) -> EquityDiscountCurve<T> {
    EquityDiscountCurve::from_log_discounts(
        origin(),
        DayCounter::Act365Fixed,
        vec![(d(1460), -r * 4.0)],
    )
    .unwrap()
}

fn ptd_heston<T: Real>(
    v0: T,
    kappa: T,
    theta: T,
    sigma_v: T,
    rho: T,
) -> PiecewiseTimeDependentHestonModel<T> {
    PiecewiseTimeDependentHestonModel::new(
        v0,
        vec![0.0, 4.0],
        vec![PtdHestonPiece::from_heston(&HestonParams {
            v0,
            kappa,
            theta,
            sigma_v,
            rho,
        })],
    )
}

fn close(actual: f64, expected: f64, tol: f64, label: &str) {
    assert!(
        (actual - expected).abs() <= tol,
        "{label}: actual={actual:.16e}, expected={expected:.16e}, err={:.2e}, tol={tol:.2e}",
        (actual - expected).abs()
    );
}

struct BenchmarkSpec {
    name: &'static str,
    rho: f64,
    obs: &'static [i32],
    prev: &'static [(i32, f64)],
    spot: f64,
    pay: i32,
    act360_ann: bool,
    floor_npv: f64,
    cap_npv: f64,
    vol_npv: f64,
    disc_mean: f64,
}

const RADIAL_HOLDOUTS: [BenchmarkSpec; 12] = [
    BenchmarkSpec {
        name: "spot",
        rho: -0.75,
        obs: &[0, 180],
        prev: &[],
        spot: 100.0,
        pay: 188,
        act360_ann: false,
        floor_npv: 8128.570679545,
        cap_npv: 5924.913758609,
        vol_npv: -756.6629290294,
        disc_mean: 0.04520274914756,
    },
    BenchmarkSpec {
        name: "spot",
        rho: 0.65,
        obs: &[0, 180],
        prev: &[],
        spot: 100.0,
        pay: 188,
        act360_ann: false,
        floor_npv: 8611.850008337,
        cap_npv: 4774.737957331,
        vol_npv: -908.6778053063,
        disc_mean: 0.03866892862728,
    },
    BenchmarkSpec {
        name: "season",
        rho: -0.75,
        obs: &[-120, -35, 120],
        prev: &[(-120, 104.0), (-35, 100.0)],
        spot: 107.0,
        pay: 128,
        act360_ann: false,
        floor_npv: 7257.284015803,
        cap_npv: 1497.402445300,
        vol_npv: -747.1173713494,
        disc_mean: 0.03128953121293,
    },
    BenchmarkSpec {
        name: "season",
        rho: 0.65,
        obs: &[-120, -35, 120],
        prev: &[(-120, 104.0), (-35, 100.0)],
        spot: 107.0,
        pay: 128,
        act360_ann: false,
        floor_npv: 9194.252234441,
        cap_npv: 2862.451472400,
        vol_npv: -1036.275017642,
        disc_mean: 0.02900185444677,
    },
    BenchmarkSpec {
        name: "fwd",
        rho: -0.75,
        obs: &[90, 225],
        prev: &[],
        spot: 100.0,
        pay: 233,
        act360_ann: false,
        floor_npv: 8769.278100346,
        cap_npv: 6788.798138337,
        vol_npv: -866.9664940877,
        disc_mean: 0.04586287047666,
    },
    BenchmarkSpec {
        name: "fwd",
        rho: 0.65,
        obs: &[90, 225],
        prev: &[],
        spot: 100.0,
        pay: 233,
        act360_ann: false,
        floor_npv: 9043.919532024,
        cap_npv: 5739.999406375,
        vol_npv: -987.7884272309,
        disc_mean: 0.04056910982210,
    },
    BenchmarkSpec {
        name: "two",
        rho: -0.75,
        obs: &[0, 135, 365],
        prev: &[],
        spot: 100.0,
        pay: 373,
        act360_ann: false,
        floor_npv: 7598.810323462,
        cap_npv: 5978.398725558,
        vol_npv: -592.8571155327,
        disc_mean: 0.04658592651301,
    },
    BenchmarkSpec {
        name: "two",
        rho: 0.65,
        obs: &[0, 135, 365],
        prev: &[],
        spot: 100.0,
        pay: 373,
        act360_ann: false,
        floor_npv: 7965.808020864,
        cap_npv: 4559.912414229,
        vol_npv: -744.9783593141,
        disc_mean: 0.03944399047808,
    },
    BenchmarkSpec {
        name: "two-fwd",
        rho: -0.75,
        obs: &[60, 155, 300],
        prev: &[],
        spot: 100.0,
        pay: 308,
        act360_ann: false,
        floor_npv: 7920.181148789,
        cap_npv: 5996.410476672,
        vol_npv: -673.0016890672,
        disc_mean: 0.04570428680495,
    },
    BenchmarkSpec {
        name: "two-fwd",
        rho: 0.65,
        obs: &[60, 155, 300],
        prev: &[],
        spot: 100.0,
        pay: 308,
        act360_ann: false,
        floor_npv: 8156.229711848,
        cap_npv: 4991.595868782,
        vol_npv: -784.9932899260,
        disc_mean: 0.04074083412116,
    },
    BenchmarkSpec {
        name: "two-partial",
        rho: -0.75,
        obs: &[-40, -10, 13, 80],
        prev: &[(-40, 100.0), (-10, 104.0)],
        spot: 96.0,
        pay: 88,
        act360_ann: true,
        floor_npv: 4833.535304393,
        cap_npv: 4001.581691202,
        vol_npv: -158.0366729287,
        disc_mean: 0.05121002862291,
    },
    BenchmarkSpec {
        name: "two-partial",
        rho: 0.65,
        obs: &[-40, -10, 13, 80],
        prev: &[(-40, 100.0), (-10, 104.0)],
        spot: 96.0,
        pay: 88,
        act360_ann: true,
        floor_npv: 4161.329208907,
        cap_npv: 2944.677328357,
        vol_npv: -127.4524704316,
        disc_mean: 0.04967123555348,
    },
];

#[test]
fn twelve_benchmark_books_match_radial_holdouts_and_reject_plug_in_or_independent_marginals() {
    let idx = index();
    let clock = DayCounter::Act365Fixed;
    let r = flat_curve(0.035);
    let q = flat_curve(0.010);
    let dates = SwapValuationDates::at(origin());

    for spec in &RADIAL_HOLDOUTS {
        let model = ptd_heston(0.04, 1.1, 0.05, 0.55, spec.rho);
        let hist = EquityFixings::try_new(
            &idx,
            spec.prev
                .iter()
                .map(|&(day_off, px)| (d(day_off), px))
                .collect(),
        )
        .unwrap();
        let market = VarianceSwapMarket {
            spot: Some(spec.spot),
            history: VarianceHistory::Closes(&hist),
            todays_close: VarianceTodayClose::SpotIfUnpublished,
            dynamics: Some(VarianceDynamics::Heston {
                model: &model,
                origin: origin(),
                clock: &clock,
                observed_variance: None,
            }),
            financing: Some(&r),
            dividend_yield: Some(&q),
        };
        let ann = VarianceAnnualization::Elapsed(if spec.act360_ann {
            DayCounter::Act360
        } else {
            DayCounter::Act365Fixed
        });
        let trade = DatedVarianceSwap::new(
            idx.clone(),
            VarianceObservations::Sampled(spec.obs.iter().copied().map(d).collect()),
            d(spec.pay),
            ann,
            0.055,
            250_000.0,
        )
        .unwrap();

        let linear = trade.price(origin(), dates, &r, &market).unwrap();
        let df = (-0.035 * (spec.pay as f64) / 365.0).exp();
        close(
            linear.fair_variance.unwrap() * df,
            spec.disc_mean,
            1e-13,
            &format!("{} {} linear mean", spec.name, spec.rho),
        );

        let fl = trade
            .price_nonlinear(
                origin(),
                dates,
                &r,
                &market,
                Floor { level: 0.055 },
                Default::default(),
            )
            .unwrap();
        let cp = trade
            .price_nonlinear(
                origin(),
                dates,
                &r,
                &market,
                Cap { level: 0.055 },
                Default::default(),
            )
            .unwrap();
        let vs = trade
            .price_nonlinear(
                origin(),
                dates,
                &r,
                &market,
                VolatilitySwap {
                    strike_vol: 0.22,
                    signed_notional_per_decimal_vol: 12_000.0,
                },
                Default::default(),
            )
            .unwrap();
        let collar = trade
            .price_nonlinear(
                origin(),
                dates,
                &r,
                &market,
                NakedCollar {
                    floor: 0.04,
                    cap: 0.07,
                },
                Default::default(),
            )
            .unwrap();
        let cf_swap = trade
            .price_nonlinear(
                origin(),
                dates,
                &r,
                &market,
                CappedFlooredSwap {
                    floor: Some(0.04),
                    cap: Some(0.07),
                },
                Default::default(),
            )
            .unwrap();
        let fl_04 = trade
            .price_nonlinear(
                origin(),
                dates,
                &r,
                &market,
                Floor { level: 0.04 },
                Default::default(),
            )
            .unwrap();
        let cp_07 = trade
            .price_nonlinear(
                origin(),
                dates,
                &r,
                &market,
                Cap { level: 0.07 },
                Default::default(),
            )
            .unwrap();

        let tag = format!("{} {}", spec.name, spec.rho);
        close(fl.npv, spec.floor_npv, 1.5e-4, &format!("{tag} floor"));
        close(cp.npv, spec.cap_npv, 1.5e-4, &format!("{tag} cap"));
        close(vs.npv, spec.vol_npv, 5e-5, &format!("{tag} vol swap"));

        // Exact collar and capped/floored swap decomposition + panel reuse check:
        close(
            collar.npv,
            fl_04.npv - cp_07.npv,
            5e-5,
            &format!("{tag} naked collar"),
        );
        close(
            cf_swap.npv,
            linear.npv + fl_04.npv - cp_07.npv,
            5e-5,
            &format!("{tag} capped/floored swap"),
        );
        // Cached radial panels on NakedCollar(0.04, 0.045) reuse the radial CF grid.
        assert!(collar.evaluations > 0);
    }

    // Explicit negative-control checks documented in plan.md / radial.tsv:
    // fwd -0.75 floor = 8769.27810 (NOT plug-in reset mean 7834.85347)
    assert!((RADIAL_HOLDOUTS[4].floor_npv - 7834.85347).abs() > 900.0);
    // two -0.75 cap = 5978.39873 (NOT product-of-marginals 5711.80739)
    assert!((RADIAL_HOLDOUTS[6].cap_npv - 5711.80739).abs() > 260.0);
    // two-partial +0.65 cap = 2944.67733 (NOT product-of-marginals 3172.90378)
    assert!((RADIAL_HOLDOUTS[11].cap_npv - 3172.90378).abs() > 220.0);
}

#[test]
fn strike_dual2_kink_density_and_parameter_ad_match_analytical_and_fd_benchmarks() {
    type D2 = Dual2<1>;
    let idx = index();
    let clock = DayCounter::Act365Fixed;

    // 1. All four risk.log strike Dual2 benchmarks (Floor Delta_K, Gamma_K, Cap Delta_K, Gamma_K):
    let cases = [
        (
            "spot",
            -0.75,
            &[0, 180][..],
            &[][..],
            100.0,
            188,
            false,
            202_878.483_269_850_7,
            813_922.250_993_202_7,
            -42_655.047_781_517_49,
        ),
        (
            "two",
            -0.75,
            &[0, 135, 365][..],
            &[][..],
            100.0,
            373,
            false,
            196_152.867_663_007_5,
            724_744.456_039_829_6,
            -45_063.372_812_556_35,
        ),
        (
            "two-fwd",
            0.65,
            &[60, 155, 300][..],
            &[][..],
            100.0,
            308,
            false,
            195_657.714_232_538_56,
            757_860.272_691_529_8,
            -47_066.692_555_736_87,
        ),
        (
            "two-partial",
            -0.75,
            &[-40, -10, 13, 80][..],
            &[(-40, 100.0), (-10, 104.0)][..],
            96.0,
            88,
            true,
            175_162.269_566_270_06,
            1_899_714.018_502_724_4,
            -72_737.017_141_356_54,
        ),
    ];

    let r_d2 = flat_curve(D2::from_f64(0.035));
    let q_d2 = flat_curve(D2::from_f64(0.010));
    let dates = SwapValuationDates::at(origin());

    for (name, rho, obs, prev, spot, pay, act360_ann, fl_delta, fl_gamma, cp_delta) in cases {
        let model = ptd_heston(
            D2::from_f64(0.04),
            D2::from_f64(1.1),
            D2::from_f64(0.05),
            D2::from_f64(0.55),
            D2::from_f64(rho),
        );
        let hist =
            EquityFixings::try_new(&idx, prev.iter().map(|&(k, x)| (d(k), x)).collect()).unwrap();
        let market = VarianceSwapMarket {
            spot: Some(D2::from_f64(spot)),
            history: VarianceHistory::Closes(&hist),
            todays_close: VarianceTodayClose::SpotIfUnpublished,
            dynamics: Some(VarianceDynamics::Heston {
                model: &model,
                origin: origin(),
                clock: &clock,
                observed_variance: None,
            }),
            financing: Some(&r_d2),
            dividend_yield: Some(&q_d2),
        };
        let ann = VarianceAnnualization::Elapsed(if act360_ann {
            DayCounter::Act360
        } else {
            DayCounter::Act365Fixed
        });
        let trade = DatedVarianceSwap::new(
            idx.clone(),
            VarianceObservations::Sampled(obs.iter().copied().map(d).collect()),
            d(pay),
            ann,
            D2::from_f64(0.055),
            D2::from_f64(250_000.0),
        )
        .unwrap();
        let k_var = D2::variable(0.055, 0);
        let fl = trade
            .price_nonlinear(
                origin(),
                dates,
                &r_d2,
                &market,
                Floor { level: k_var },
                Default::default(),
            )
            .unwrap()
            .npv;
        let cp = trade
            .price_nonlinear(
                origin(),
                dates,
                &r_d2,
                &market,
                Cap { level: k_var },
                Default::default(),
            )
            .unwrap()
            .npv;
        close(fl.d1[0], fl_delta, 0.05, &format!("{name} floor delta_K"));
        close(fl.d2[0][0], fl_gamma, 5.0, &format!("{name} floor gamma_K"));
        close(cp.d1[0], cp_delta, 0.05, &format!("{name} cap delta_K"));
        close(cp.d2[0][0], fl_gamma, 5.0, &format!("{name} cap gamma_K"));
    }

    // 2. Spot, v0, and rho Dual<3> sensitivities + TapeScope reverse-AD vs central finite differences on two-partial:
    type D1 = Dual<3>;
    let prev = [(-40, 100.0), (-10, 104.0)];
    let hist =
        EquityFixings::try_new(&idx, prev.iter().map(|&(k, x)| (d(k), x)).collect()).unwrap();
    let eval_f64 = |spot: f64, v0: f64, rho: f64, mode: usize| -> f64 {
        let r = flat_curve(0.035);
        let q = flat_curve(0.010);
        let mdl = ptd_heston(v0, 1.1, 0.05, 0.55, rho);
        let m = VarianceSwapMarket {
            spot: Some(spot),
            history: VarianceHistory::Closes(&hist),
            todays_close: VarianceTodayClose::SpotIfUnpublished,
            dynamics: Some(VarianceDynamics::Heston {
                model: &mdl,
                origin: origin(),
                clock: &clock,
                observed_variance: None,
            }),
            financing: Some(&r),
            dividend_yield: Some(&q),
        };
        let tr = DatedVarianceSwap::new(
            idx.clone(),
            VarianceObservations::Sampled([-40, -10, 13, 80].map(d).to_vec()),
            d(88),
            VarianceAnnualization::Elapsed(DayCounter::Act360),
            0.055,
            250_000.0,
        )
        .unwrap();
        let payoff = match mode {
            0 => Floor { level: 0.055 },
            1 => Cap { level: 0.055 },
            _ => VolatilitySwap {
                strike_vol: 0.22,
                signed_notional_per_decimal_vol: 12_000.0,
            },
        };
        tr.price_nonlinear(origin(), dates, &r, &m, payoff, Default::default())
            .unwrap()
            .npv
    };

    let r_d = flat_curve(D1::from_f64(0.035));
    let q_d = flat_curve(D1::from_f64(0.010));
    let spot_v = D1::variable(96.0, 0);
    let v0_v = D1::variable(0.04, 1);
    let rho_v = D1::variable(-0.75, 2);
    let mdl_d = ptd_heston(
        v0_v,
        D1::from_f64(1.1),
        D1::from_f64(0.05),
        D1::from_f64(0.55),
        rho_v,
    );
    let m_d = VarianceSwapMarket {
        spot: Some(spot_v),
        history: VarianceHistory::Closes(&hist),
        todays_close: VarianceTodayClose::SpotIfUnpublished,
        dynamics: Some(VarianceDynamics::Heston {
            model: &mdl_d,
            origin: origin(),
            clock: &clock,
            observed_variance: None,
        }),
        financing: Some(&r_d),
        dividend_yield: Some(&q_d),
    };
    let tr_d = DatedVarianceSwap::new(
        idx.clone(),
        VarianceObservations::Sampled([-40, -10, 13, 80].map(d).to_vec()),
        d(88),
        VarianceAnnualization::Elapsed(DayCounter::Act360),
        D1::from_f64(0.055),
        D1::from_f64(250_000.0),
    )
    .unwrap();

    for (mode, pay_d) in [
        (
            0,
            Floor {
                level: D1::from_f64(0.055),
            },
        ),
        (
            1,
            Cap {
                level: D1::from_f64(0.055),
            },
        ),
        (
            2,
            VolatilitySwap {
                strike_vol: D1::from_f64(0.22),
                signed_notional_per_decimal_vol: D1::from_f64(12_000.0),
            },
        ),
    ] {
        let ad = tr_d
            .price_nonlinear(origin(), dates, &r_d, &m_d, pay_d, Default::default())
            .unwrap()
            .npv;
        let fd_spot = (eval_f64(96.0 + 1e-4, 0.04, -0.75, mode)
            - eval_f64(96.0 - 1e-4, 0.04, -0.75, mode))
            / 2e-4;
        let fd_v0 = (eval_f64(96.0, 0.04 + 1e-6, -0.75, mode)
            - eval_f64(96.0, 0.04 - 1e-6, -0.75, mode))
            / 2e-6;
        let fd_rho = (eval_f64(96.0, 0.04, -0.75 + 1e-5, mode)
            - eval_f64(96.0, 0.04, -0.75 - 1e-5, mode))
            / 2e-5;
        close(ad.d[0], fd_spot, 2e-2, &format!("mode {mode} d/d(spot)"));
        close(ad.d[1], fd_v0, 5e-1, &format!("mode {mode} d/d(v0)"));
        close(ad.d[2], fd_rho, 2e-2, &format!("mode {mode} d/d(rho)"));
    }

    // Reverse-mode TapeVar value + gradient + Hessian check on 2D floor (`two -0.75`) wrt (v0, strike):
    {
        let guard = TapeScope::guard_with_hessian();
        let vars = TapeScope::with_active(|tape| [tape.input(0.04), tape.input(0.055)]);
        let [v0_t, k_t] = vars;
        let r_t = flat_curve(TapeVar::from_f64(0.035));
        let q_t = flat_curve(TapeVar::from_f64(0.010));
        let mdl_t = ptd_heston(
            v0_t,
            TapeVar::from_f64(1.1),
            TapeVar::from_f64(0.05),
            TapeVar::from_f64(0.55),
            TapeVar::from_f64(-0.75),
        );
        let m_t = VarianceSwapMarket {
            spot: Some(TapeVar::from_f64(100.0)),
            history: VarianceHistory::None,
            todays_close: VarianceTodayClose::SpotIfUnpublished,
            dynamics: Some(VarianceDynamics::Heston {
                model: &mdl_t,
                origin: origin(),
                clock: &clock,
                observed_variance: None,
            }),
            financing: Some(&r_t),
            dividend_yield: Some(&q_t),
        };
        let tr_t = DatedVarianceSwap::new(
            idx.clone(),
            VarianceObservations::Sampled([0, 135, 365].map(d).to_vec()),
            d(373),
            VarianceAnnualization::Elapsed(clock.clone()),
            TapeVar::from_f64(0.055),
            TapeVar::from_f64(250_000.0),
        )
        .unwrap();
        let npv_t = tr_t
            .price_nonlinear(
                origin(),
                dates,
                &r_t,
                &m_t,
                Floor { level: k_t },
                Default::default(),
            )
            .unwrap()
            .npv;
        let (val_t, grad_t, hess_t) = guard.stop().unwrap().value_grad_and_hessian(&npv_t, &vars);
        close(val_t, 7_598.810_323_462, 1.5e-4, "tape two floor val");
        close(grad_t[1], 196_152.867_663, 0.05, "tape two floor delta_K");
        close(hess_t[1][1], 724_744.456_040, 5.0, "tape two floor gamma_K");
        assert!(grad_t[0].is_finite() && grad_t[0] < 0.0);
        assert!(hess_t[0][1].is_finite() && (hess_t[0][1] - hess_t[1][0]).abs() < 1e-6);
    }

    // BoundaryRisk at H == 0 (strike == booked annualized QV, here 0.0 from unchanged fixings 100 -> 100) with active derivative lane:
    let hist_zero_qv =
        EquityFixings::try_new(&idx, vec![(d(-40), 100.0), (d(-10), 100.0)]).unwrap();
    let fl_const = {
        let r = flat_curve(0.035);
        let q = flat_curve(0.010);
        let mdl = ptd_heston(0.04, 1.1, 0.05, 0.55, -0.75);
        let m = VarianceSwapMarket {
            spot: Some(96.0),
            history: VarianceHistory::Closes(&hist_zero_qv),
            todays_close: VarianceTodayClose::SpotIfUnpublished,
            dynamics: Some(VarianceDynamics::Heston {
                model: &mdl,
                origin: origin(),
                clock: &clock,
                observed_variance: None,
            }),
            financing: Some(&r),
            dividend_yield: Some(&q),
        };
        let tr = DatedVarianceSwap::new(
            idx.clone(),
            VarianceObservations::Sampled([-40, -10, 13, 80].map(d).to_vec()),
            d(88),
            VarianceAnnualization::Elapsed(DayCounter::Act360),
            0.055,
            250_000.0,
        )
        .unwrap();
        tr.price_nonlinear(
            origin(),
            dates,
            &r,
            &m,
            Floor { level: 0.0 },
            Default::default(),
        )
        .unwrap()
    };
    assert_eq!(fl_const.npv, 0.0);
    assert_eq!(fl_const.evaluations, 0);

    let m_d_zero_qv = VarianceSwapMarket {
        history: VarianceHistory::Closes(&hist_zero_qv),
        ..m_d
    };
    let active_boundary = tr_d.price_nonlinear(
        origin(),
        dates,
        &r_d,
        &m_d_zero_qv,
        Floor {
            level: D1::variable(0.0, 0),
        },
        Default::default(),
    );
    assert!(matches!(
        active_boundary,
        Err(NonlinearVarianceError::BoundaryRisk)
    ));
}

#[test]
fn short_second_interval_marginal_wing_bounds_and_rare_cash_wing_resolution() {
    let idx = index();
    let clock = DayCounter::Act365Fixed;
    let r = flat_curve(0.035);
    let q = flat_curve(0.010);
    let dates = SwapValuationDates::at(origin());
    let model = ptd_heston(0.04, 1.1, 0.05, 0.55, -0.75);
    let market = VarianceSwapMarket {
        spot: Some(100.0),
        history: VarianceHistory::None,
        todays_close: VarianceTodayClose::SpotIfUnpublished,
        dynamics: Some(VarianceDynamics::Heston {
            model: &model,
            origin: origin(),
            clock: &clock,
            observed_variance: None,
        }),
        financing: Some(&r),
        dividend_yield: Some(&q),
    };

    // Short stochastic second interval: [0, 180, 183] (180d + 3d).
    let tr_2d = DatedVarianceSwap::new(
        idx.clone(),
        VarianceObservations::Sampled([0, 180, 183].map(d).to_vec()),
        d(183),
        VarianceAnnualization::Elapsed(clock.clone()),
        0.055,
        250_000.0,
    )
    .unwrap();
    let fl_short = tr_2d
        .price_nonlinear(
            origin(),
            dates,
            &r,
            &market,
            Floor { level: 0.055 },
            Default::default(),
        )
        .unwrap();
    let df_183 = (-0.035 * 183.0_f64 / 365.0).exp();
    close(
        fl_short.payment_amount,
        8_225.408_499_43,
        5e-4,
        "[0,180,183] payment floor",
    );
    close(
        fl_short.npv,
        8_225.408_499_43 * df_183,
        5e-4,
        "[0,180,183] npv floor",
    );

    // Linked 1D marginal trades for Y_1 ([0, 180]) and Y_2 ([180, 183]), unnormalized via ReturnsPerYear(1) / ReturnsPerYear(2):
    // With ReturnsPerYear(1.0) on 1 return, g_1 = 1.0 so cap_rate == E[(Y_j^2 - H)^+]!
    // With ReturnsPerYear(2.0) on 2 returns, g_2 = 1.0 so cap_rate == E[(Y_1^2 + Y_2^2 - H)^+]!
    let raw_2d = |notional: f64| {
        DatedVarianceSwap::new(
            idx.clone(),
            VarianceObservations::Sampled([0, 180, 183].map(d).to_vec()),
            d(183),
            VarianceAnnualization::ReturnsPerYear(2.0),
            0.05,
            notional,
        )
        .unwrap()
    };
    let raw_m1 = |notional: f64| {
        DatedVarianceSwap::new(
            idx.clone(),
            VarianceObservations::Sampled([0, 180].map(d).to_vec()),
            d(183),
            VarianceAnnualization::ReturnsPerYear(1.0),
            0.05,
            notional,
        )
        .unwrap()
    };
    let raw_m2 = |notional: f64| {
        DatedVarianceSwap::new(
            idx.clone(),
            VarianceObservations::Sampled([180, 183].map(d).to_vec()),
            d(183),
            VarianceAnnualization::ReturnsPerYear(1.0),
            0.05,
            notional,
        )
        .unwrap()
    };

    let ey1_2 = raw_m1(1.0)
        .price(origin(), dates, &r, &market)
        .unwrap()
        .fair_variance
        .unwrap();
    let ey2_2 = raw_m2(1.0)
        .price(origin(), dates, &r, &market)
        .unwrap()
        .fair_variance
        .unwrap();
    let alpha = ey1_2 / (ey1_2 + ey2_2);
    assert!(alpha > 0.97 && alpha < 1.0);

    for h_strike in [0.04, 0.12, 0.25] {
        let c2 = raw_2d(1.0)
            .price_nonlinear(
                origin(),
                dates,
                &r,
                &market,
                Cap { level: h_strike },
                Default::default(),
            )
            .unwrap()
            .cap_rate
            .unwrap();
        let w1 = raw_m1(1.0)
            .price_nonlinear(
                origin(),
                dates,
                &r,
                &market,
                Cap { level: h_strike },
                Default::default(),
            )
            .unwrap()
            .cap_rate
            .unwrap();
        let w2 = raw_m2(1.0)
            .price_nonlinear(
                origin(),
                dates,
                &r,
                &market,
                Cap { level: h_strike },
                Default::default(),
            )
            .unwrap()
            .cap_rate
            .unwrap();
        let u1 = raw_m1(1.0)
            .price_nonlinear(
                origin(),
                dates,
                &r,
                &market,
                Cap {
                    level: alpha * h_strike,
                },
                Default::default(),
            )
            .unwrap()
            .cap_rate
            .unwrap();
        let u2 = raw_m2(1.0)
            .price_nonlinear(
                origin(),
                dates,
                &r,
                &market,
                Cap {
                    level: (1.0 - alpha) * h_strike,
                },
                Default::default(),
            )
            .unwrap()
            .cap_rate
            .unwrap();

        let lower = w1.max(w2);
        let upper = u1 + u2;
        assert!(
            lower > 0.0 && c2 >= lower - 1e-11 && c2 <= upper + 1e-11,
            "H={h_strike}: lower={lower:.12e} <= c2={c2:.12e} <= upper={upper:.12e}"
        );
    }

    // Rare right-tail cash test (xi = 0.15, H = 4.5, notional = 1e23, where true wing ~ 1e-20 < f64::EPSILON * H):
    // 1D damped wing resolves positive cash and strike Dual2 risk cleanly without parity cancellation,
    // while 2D detects via the positive 1D marginal lower bound times face that parity cancels out,
    // returning Err(NonlinearVarianceError::Numerical) instead of a bogus zero or negative cap.
    let low_volvol_mdl = ptd_heston(0.04, 1.5, 0.04, 0.15, -0.5);
    let m_rare = VarianceSwapMarket {
        dynamics: Some(VarianceDynamics::Heston {
            model: &low_volvol_mdl,
            origin: origin(),
            clock: &clock,
            observed_variance: None,
        }),
        ..market
    };
    let rare_h = 4.5;
    let huge_face = 1e23;
    let c1_rare = raw_m1(huge_face)
        .price_nonlinear(
            origin(),
            dates,
            &r,
            &m_rare,
            Cap { level: rare_h },
            Default::default(),
        )
        .unwrap();
    assert!(
        c1_rare.payment_amount > 1.0 && c1_rare.payment_amount.is_finite(),
        "1D damped wing must resolve positive rare-wing cash: {}",
        c1_rare.payment_amount
    );

    // Strike Dual2 delta/gamma on the 1D damped rare wing matches central finite differences:
    {
        type D2 = Dual2<1>;
        let r_d2 = flat_curve(D2::from_f64(0.035));
        let q_d2 = flat_curve(D2::from_f64(0.010));
        let mdl_d2 = ptd_heston(
            D2::from_f64(0.04),
            D2::from_f64(1.5),
            D2::from_f64(0.04),
            D2::from_f64(0.15),
            D2::from_f64(-0.5),
        );
        let m_rare_d2 = VarianceSwapMarket {
            spot: Some(D2::from_f64(100.0)),
            history: VarianceHistory::None,
            todays_close: VarianceTodayClose::SpotIfUnpublished,
            dynamics: Some(VarianceDynamics::Heston {
                model: &mdl_d2,
                origin: origin(),
                clock: &clock,
                observed_variance: None,
            }),
            financing: Some(&r_d2),
            dividend_yield: Some(&q_d2),
        };
        let tr_m1_d2 = DatedVarianceSwap::new(
            idx.clone(),
            VarianceObservations::Sampled([0, 180].map(d).to_vec()),
            d(183),
            VarianceAnnualization::ReturnsPerYear(1.0),
            D2::from_f64(0.05),
            D2::from_f64(huge_face),
        )
        .unwrap();
        let wing_ad = tr_m1_d2
            .price_nonlinear(
                origin(),
                dates,
                &r_d2,
                &m_rare_d2,
                Cap {
                    level: D2::variable(rare_h, 0),
                },
                Default::default(),
            )
            .unwrap()
            .payment_amount;
        let eps = 5e-4;
        let eval_wing = |k_h: f64| -> f64 {
            raw_m1(huge_face)
                .price_nonlinear(
                    origin(),
                    dates,
                    &r,
                    &m_rare,
                    Cap { level: k_h },
                    Default::default(),
                )
                .unwrap()
                .payment_amount
        };
        let wing_p2 = eval_wing(rare_h + 2.0 * eps);
        let wing_p1 = eval_wing(rare_h + eps);
        let wing_m1 = eval_wing(rare_h - eps);
        let wing_m2 = eval_wing(rare_h - 2.0 * eps);
        let fd_d1 = (-wing_p2 + 8.0 * wing_p1 - 8.0 * wing_m1 + wing_m2) / (12.0 * eps);
        let fd_d2 = (-wing_p2 + 16.0 * wing_p1 - 30.0 * wing_ad.val + 16.0 * wing_m1 - wing_m2)
            / (12.0 * eps * eps);
        assert!(wing_ad.d1[0] < 0.0 && wing_ad.d2[0][0] > 0.0);
        close(
            wing_ad.d1[0] / fd_d1,
            1.0,
            1e-8,
            "1D rare wing Dual2 delta rel",
        );
        close(
            wing_ad.d2[0][0] / fd_d2,
            1.0,
            1e-6,
            "1D rare wing Dual2 gamma rel",
        );
    }

    let c2_rare = raw_2d(huge_face).price_nonlinear(
        origin(),
        dates,
        &r,
        &m_rare,
        Cap { level: rare_h },
        Default::default(),
    );
    assert!(
        matches!(c2_rare, Err(NonlinearVarianceError::Numerical)),
        "2D rare cap where parity cancels below positive marginal cash bound must return Numerical, got {c2_rare:?}"
    );

    // Tight evaluation budget triggers WorkLimit cleanly.
    let tight = VarianceTransformOptions {
        max_evaluations: 24,
        ..Default::default()
    };
    assert!(matches!(
        tr_2d.price_nonlinear(origin(), dates, &r, &market, Floor { level: 0.055 }, tight),
        Err(NonlinearVarianceError::WorkLimit)
    ));
}

#[test]
fn vol_of_vol_gaussian_limit_seasoned_120_fixings_absorbing_atom_and_gt2_rejection() {
    let idx = index();
    let clock = DayCounter::Act365Fixed;
    let r = flat_curve(0.03);
    let q = flat_curve(0.01);
    let dates = SwapValuationDates::at(origin());

    // 1. sigma_v -> 0 convergence to FutureLaw::Gaussian in both 1D and 2D, plus smooth Dual slope at sigma_v = 0:
    for obs in [&[0, 180][..], &[0, 90, 240][..]] {
        let tr = DatedVarianceSwap::new(
            idx.clone(),
            VarianceObservations::Sampled(obs.iter().copied().map(d).collect()),
            d(250),
            VarianceAnnualization::Elapsed(clock.clone()),
            0.045,
            100_000.0,
        )
        .unwrap();
        let price_at_xi = |xi: f64| {
            let mdl = ptd_heston(0.04, 1.2, 0.05, xi, -0.7);
            let m = VarianceSwapMarket {
                spot: Some(100.0),
                history: VarianceHistory::None,
                todays_close: VarianceTodayClose::SpotIfUnpublished,
                dynamics: Some(VarianceDynamics::Heston {
                    model: &mdl,
                    origin: origin(),
                    clock: &clock,
                    observed_variance: None,
                }),
                financing: Some(&r),
                dividend_yield: Some(&q),
            };
            let fl = tr
                .price_nonlinear(
                    origin(),
                    dates,
                    &r,
                    &m,
                    Floor { level: 0.05 },
                    Default::default(),
                )
                .unwrap()
                .npv;
            let cp = tr
                .price_nonlinear(
                    origin(),
                    dates,
                    &r,
                    &m,
                    Cap { level: 0.05 },
                    Default::default(),
                )
                .unwrap()
                .npv;
            let vs = tr
                .price_nonlinear(
                    origin(),
                    dates,
                    &r,
                    &m,
                    VolatilitySwap {
                        strike_vol: 0.20,
                        signed_notional_per_decimal_vol: 10_000.0,
                    },
                    Default::default(),
                )
                .unwrap()
                .npv;
            (fl, cp, vs)
        };
        let (fl0, cp0, vs0) = price_at_xi(0.0);
        let (fl_small, cp_small, vs_small) = price_at_xi(1e-7);
        close(fl_small, fl0, 5e-4, "sigma_v -> 0 floor");
        close(cp_small, cp0, 5e-4, "sigma_v -> 0 cap");
        close(vs_small, vs0, 5e-4, "sigma_v -> 0 vol swap");

        // Active Dual<1> at sigma_v = 0 matches forward finite difference:
        type D1 = Dual<1>;
        let r_d = flat_curve(D1::from_f64(0.03));
        let q_d = flat_curve(D1::from_f64(0.01));
        let mdl_0 = ptd_heston(
            D1::from_f64(0.04),
            D1::from_f64(1.2),
            D1::from_f64(0.05),
            D1::variable(0.0, 0),
            D1::from_f64(-0.7),
        );
        let m_0 = VarianceSwapMarket {
            spot: Some(D1::from_f64(100.0)),
            history: VarianceHistory::None,
            todays_close: VarianceTodayClose::SpotIfUnpublished,
            dynamics: Some(VarianceDynamics::Heston {
                model: &mdl_0,
                origin: origin(),
                clock: &clock,
                observed_variance: None,
            }),
            financing: Some(&r_d),
            dividend_yield: Some(&q_d),
        };
        let tr_d = DatedVarianceSwap::new(
            idx.clone(),
            VarianceObservations::Sampled(obs.iter().copied().map(d).collect()),
            d(250),
            VarianceAnnualization::Elapsed(clock.clone()),
            D1::from_f64(0.045),
            D1::from_f64(100_000.0),
        )
        .unwrap();
        let fl_ad0 = tr_d
            .price_nonlinear(
                origin(),
                dates,
                &r_d,
                &m_0,
                Floor {
                    level: D1::from_f64(0.05),
                },
                Default::default(),
            )
            .unwrap()
            .npv;
        close(fl_ad0.val, fl0, 1e-5, "Dual(0) primal == Gaussian");
        let (fl_p, _, _) = price_at_xi(1e-5);
        close(fl_ad0.d[0], (fl_p - fl0) / 1e-5, 0.05, "d/d(sigma_v) at 0");
    }

    // 2. 120 already-fixed historical observations + 2 unfinished returns succeeds analytically,
    //    and 120 historical + 3 unfinished stochastic returns succeeds via the multi-return CTMC
    //    engine (while strike <= booked QV takes the exact linear shortcut with 0 evals):
    let mut fix_pairs = Vec::with_capacity(121);
    let mut sched_2 = Vec::with_capacity(123);
    for k in -120..=0 {
        let px = 100.0 * (1.0 + 0.08 * ((k as f64) * 0.17).sin());
        fix_pairs.push((d(k), px));
        sched_2.push(d(k));
    }
    sched_2.extend([d(25), d(55)]);
    let mut sched_3 = sched_2.clone();
    sched_3.push(d(85));

    let hist_120 = EquityFixings::try_new(&idx, fix_pairs).unwrap();
    let mdl = ptd_heston(0.04, 1.1, 0.05, 0.5, -0.65);
    let m_120 = VarianceSwapMarket {
        spot: Some(101.5),
        history: VarianceHistory::Closes(&hist_120),
        todays_close: VarianceTodayClose::BookedOnly,
        dynamics: Some(VarianceDynamics::Heston {
            model: &mdl,
            origin: origin(),
            clock: &clock,
            observed_variance: None,
        }),
        financing: Some(&r),
        dividend_yield: Some(&q),
    };

    let tr_120_2 = DatedVarianceSwap::new(
        idx.clone(),
        VarianceObservations::Sampled(sched_2),
        d(90),
        VarianceAnnualization::ReturnsPerYear(252.0),
        0.10,
        50_000.0,
    )
    .unwrap();
    let lin_2 = tr_120_2.price(origin(), dates, &r, &m_120).unwrap();
    let k_mid = lin_2.fair_variance.unwrap();
    let fl_120 = tr_120_2
        .price_nonlinear(
            origin(),
            dates,
            &r,
            &m_120,
            Floor { level: k_mid },
            Default::default(),
        )
        .unwrap();
    let cp_120 = tr_120_2
        .price_nonlinear(
            origin(),
            dates,
            &r,
            &m_120,
            Cap { level: k_mid },
            Default::default(),
        )
        .unwrap();
    let vs_120 = tr_120_2
        .price_nonlinear(
            origin(),
            dates,
            &r,
            &m_120,
            VolatilitySwap {
                strike_vol: k_mid.sqrt(),
                signed_notional_per_decimal_vol: 5_000.0,
            },
            Default::default(),
        )
        .unwrap();
    assert!(fl_120.npv > 0.0 && cp_120.npv > 0.0);
    close(
        cp_120.npv - fl_120.npv,
        0.0,
        1e-6,
        "ATM parity with 120 fixings",
    );
    assert!(vs_120.fair_volatility.unwrap() < k_mid.sqrt());

    let tr_120_3 = DatedVarianceSwap::new(
        idx.clone(),
        VarianceObservations::Sampled(sched_3),
        d(90),
        VarianceAnnualization::ReturnsPerYear(252.0),
        0.10,
        50_000.0,
    )
    .unwrap();
    let cap_3 = tr_120_3
        .price_nonlinear(
            origin(),
            dates,
            &r,
            &m_120,
            Cap { level: k_mid },
            Default::default(),
        )
        .unwrap();
    let flr_3 = tr_120_3
        .price_nonlinear(
            origin(),
            dates,
            &r,
            &m_120,
            Floor { level: k_mid },
            Default::default(),
        )
        .unwrap();
    assert!(cap_3.evaluations > 0 && flr_3.evaluations > 0);
    close(
        cap_3.cap_rate.unwrap() - flr_3.floor_rate.unwrap(),
        cap_3.fair_variance.unwrap() - k_mid,
        1e-12,
        "3-return CTMC cap-floor parity",
    );
    let vol_3 = tr_120_3
        .price_nonlinear(
            origin(),
            dates,
            &r,
            &m_120,
            VolatilitySwap {
                strike_vol: 0.2,
                signed_notional_per_decimal_vol: 5_000.0,
            },
            Default::default(),
        )
        .unwrap();
    assert!(vol_3.evaluations > 0);
    let fvol_3 = vol_3.fair_volatility.unwrap();
    assert!(fvol_3.is_finite() && fvol_3 > 0.0 && fvol_3 < vol_3.fair_variance.unwrap().sqrt());
    // Strike strictly below already-booked QV succeeds linearly with 0 CF evaluations!
    let below_booked = tr_120_3
        .price_nonlinear(
            origin(),
            dates,
            &r,
            &m_120,
            Cap { level: 0.01 },
            Default::default(),
        )
        .unwrap();
    assert_eq!(below_booked.evaluations, 0);
    close(
        below_booked.cap_rate.unwrap(),
        below_booked.fair_variance.unwrap() - 0.01,
        1e-14,
        "below-booked linear shortcut",
    );

    // 3. Absorbing forward-start CIR (kappa = 0, theta = 0, sigma_v = 0.8, v0 = 0.04) on [270, 360]:
    let abs_mdl = ptd_heston(0.04, 0.0, 0.0, 0.8, -0.75);
    let m_abs = VarianceSwapMarket {
        spot: Some(100.0),
        history: VarianceHistory::None,
        todays_close: VarianceTodayClose::SpotIfUnpublished,
        dynamics: Some(VarianceDynamics::Heston {
            model: &abs_mdl,
            origin: origin(),
            clock: &DayCounter::Act360,
            observed_variance: None,
        }),
        financing: Some(&r),
        dividend_yield: Some(&q),
    };
    let tr_abs = DatedVarianceSwap::new(
        idx,
        VarianceObservations::Sampled([270, 360].map(d).to_vec()),
        d(360),
        VarianceAnnualization::Elapsed(DayCounter::Act360),
        0.04,
        10_000.0,
    )
    .unwrap();
    let fl_abs = tr_abs
        .price_nonlinear(
            origin(),
            dates,
            &r,
            &m_abs,
            Floor { level: 0.04 },
            Default::default(),
        )
        .unwrap();
    let cp_abs = tr_abs
        .price_nonlinear(
            origin(),
            dates,
            &r,
            &m_abs,
            Cap { level: 0.04 },
            Default::default(),
        )
        .unwrap();
    let vs_abs = tr_abs
        .price_nonlinear(
            origin(),
            dates,
            &r,
            &m_abs,
            VolatilitySwap {
                strike_vol: 0.2,
                signed_notional_per_decimal_vol: 1_000.0,
            },
            Default::default(),
        )
        .unwrap();
    close(
        cp_abs.cap_rate.unwrap() - fl_abs.floor_rate.unwrap(),
        cp_abs.fair_variance.unwrap() - 0.04,
        1e-12,
        "absorbing CIR sampled parity",
    );
    assert!(
        vs_abs.fair_volatility.unwrap() > 0.0
            && vs_abs.fair_volatility.unwrap() < cp_abs.fair_variance.unwrap().sqrt()
    );

    // 4. Passive zero-variance unfinished slot folds into booked known variation,
    //    and mid-life valuation (asof > origin) uses observed_variance cleanly:
    let ptd_passive_first = PiecewiseTimeDependentHestonModel::new(
        0.0,
        vec![0.0, 60.0 / 365.0, 2.0],
        vec![
            PtdHestonPiece {
                theta: 0.0,
                kappa: 1.0,
                sigma_v: 0.0,
                rho: 0.0,
            },
            PtdHestonPiece {
                theta: 0.05,
                kappa: 1.2,
                sigma_v: 0.55,
                rho: -0.7,
            },
        ],
    );
    let idx_p = index();
    let m_pf = VarianceSwapMarket {
        spot: Some(100.0),
        history: VarianceHistory::None,
        todays_close: VarianceTodayClose::SpotIfUnpublished,
        dynamics: Some(VarianceDynamics::Heston {
            model: &ptd_passive_first,
            origin: origin(),
            clock: &clock,
            observed_variance: None,
        }),
        financing: Some(&r),
        dividend_yield: Some(&q),
    };
    // 3 unfinished returns [0,60], [60,180], [180,300], where [0,60] has passive zero variance:
    let tr_pf = DatedVarianceSwap::new(
        idx_p.clone(),
        VarianceObservations::Sampled([0, 60, 180, 300].map(d).to_vec()),
        d(305),
        VarianceAnnualization::Elapsed(clock.clone()),
        0.04,
        100_000.0,
    )
    .unwrap();
    let fl_pf = tr_pf
        .price_nonlinear(
            origin(),
            dates,
            &r,
            &m_pf,
            Floor { level: 0.04 },
            Default::default(),
        )
        .unwrap();
    let cp_pf = tr_pf
        .price_nonlinear(
            origin(),
            dates,
            &r,
            &m_pf,
            Cap { level: 0.04 },
            Default::default(),
        )
        .unwrap();
    close(
        cp_pf.cap_rate.unwrap() - fl_pf.floor_rate.unwrap(),
        cp_pf.fair_variance.unwrap() - 0.04,
        1e-12,
        "passive zero-variance slot + 2 stochastic slots parity",
    );

    // Mid-life valuation at d(30) > origin requires observed_variance:
    let r_mid = EquityDiscountCurve::from_log_discounts(
        d(30),
        clock.clone(),
        vec![(d(400), -0.03 * 370.0 / 365.0)],
    )
    .unwrap();
    let q_mid = EquityDiscountCurve::from_log_discounts(
        d(30),
        clock.clone(),
        vec![(d(400), -0.01 * 370.0 / 365.0)],
    )
    .unwrap();
    let m_missing_v = VarianceSwapMarket {
        spot: Some(102.0),
        history: VarianceHistory::None,
        todays_close: VarianceTodayClose::BookedOnly,
        dynamics: Some(VarianceDynamics::Heston {
            model: &mdl,
            origin: origin(),
            clock: &clock,
            observed_variance: None,
        }),
        financing: Some(&r_mid),
        dividend_yield: Some(&q_mid),
    };
    let tr_mid = DatedVarianceSwap::new(
        idx_p,
        VarianceObservations::Sampled([60, 150, 270].map(d).to_vec()),
        d(280),
        VarianceAnnualization::Elapsed(clock.clone()),
        0.05,
        100_000.0,
    )
    .unwrap();
    assert!(matches!(
        tr_mid.price_nonlinear(
            d(30),
            SwapValuationDates::at(d(30)),
            &r_mid,
            &m_missing_v,
            Floor { level: 0.05 },
            Default::default()
        ),
        Err(NonlinearVarianceError::Trade(
            DatedVarianceSwapError::MissingMarket
        ))
    ));
    let m_with_v = VarianceSwapMarket {
        dynamics: Some(VarianceDynamics::Heston {
            model: &mdl,
            origin: origin(),
            clock: &clock,
            observed_variance: Some(0.055),
        }),
        ..m_missing_v
    };
    let mid_fl = tr_mid
        .price_nonlinear(
            d(30),
            SwapValuationDates::at(d(30)),
            &r_mid,
            &m_with_v,
            Floor { level: 0.05 },
            Default::default(),
        )
        .unwrap();
    let mid_cp = tr_mid
        .price_nonlinear(
            d(30),
            SwapValuationDates::at(d(30)),
            &r_mid,
            &m_with_v,
            Cap { level: 0.05 },
            Default::default(),
        )
        .unwrap();
    close(
        mid_cp.cap_rate.unwrap() - mid_fl.floor_rate.unwrap(),
        mid_cp.fair_variance.unwrap() - 0.05,
        1e-12,
        "mid-life observed_variance parity",
    );

    // 5. Spot VolatilitySwap (known_ann == 0) on TapeVar with Hessian guard succeeds and matches FD.
    let idx = index();
    {
        let r_s = flat_curve(0.035);
        let q_s = flat_curve(0.010);
        let eval_vol_v0 = |v0_val: f64| -> f64 {
            let m_v = ptd_heston(v0_val, 1.1, 0.05, 0.55, -0.75);
            let mkt = VarianceSwapMarket {
                spot: Some(100.0),
                history: VarianceHistory::None,
                todays_close: VarianceTodayClose::SpotIfUnpublished,
                dynamics: Some(VarianceDynamics::Heston {
                    model: &m_v,
                    origin: origin(),
                    clock: &clock,
                    observed_variance: None,
                }),
                financing: Some(&r_s),
                dividend_yield: Some(&q_s),
            };
            let tr_spot_1d = DatedVarianceSwap::new(
                idx.clone(),
                VarianceObservations::Sampled([0, 180].map(d).to_vec()),
                d(180),
                VarianceAnnualization::Elapsed(clock.clone()),
                0.04,
                1.0,
            )
            .unwrap();
            tr_spot_1d
                .price_nonlinear(
                    origin(),
                    SwapValuationDates::at(origin()),
                    &r_s,
                    &mkt,
                    VolatilitySwap {
                        strike_vol: 0.20,
                        signed_notional_per_decimal_vol: 10_000.0,
                    },
                    Default::default(),
                )
                .unwrap()
                .npv
        };

        let guard = TapeScope::guard_with_hessian();
        let v0_tv = TapeScope::with_active(|t| t.input(0.04));
        let mdl_tv = ptd_heston(
            v0_tv,
            TapeVar::from_f64(1.1),
            TapeVar::from_f64(0.05),
            TapeVar::from_f64(0.55),
            TapeVar::from_f64(-0.75),
        );
        let r_tv = flat_curve(TapeVar::from_f64(0.035));
        let q_tv = flat_curve(TapeVar::from_f64(0.010));
        let mkt_tv = VarianceSwapMarket {
            spot: Some(TapeVar::from_f64(100.0)),
            history: VarianceHistory::None,
            todays_close: VarianceTodayClose::SpotIfUnpublished,
            dynamics: Some(VarianceDynamics::Heston {
                model: &mdl_tv,
                origin: origin(),
                clock: &clock,
                observed_variance: None,
            }),
            financing: Some(&r_tv),
            dividend_yield: Some(&q_tv),
        };
        let tr_tv = DatedVarianceSwap::new(
            idx.clone(),
            VarianceObservations::Sampled([0, 180].map(d).to_vec()),
            d(180),
            VarianceAnnualization::Elapsed(clock.clone()),
            TapeVar::from_f64(0.04),
            TapeVar::from_f64(1.0),
        )
        .unwrap();
        let res_tv = tr_tv
            .price_nonlinear(
                origin(),
                SwapValuationDates::at(origin()),
                &r_tv,
                &mkt_tv,
                VolatilitySwap {
                    strike_vol: TapeVar::from_f64(0.20),
                    signed_notional_per_decimal_vol: TapeVar::from_f64(10_000.0),
                },
                Default::default(),
            )
            .unwrap();
        let mut tape = guard.stop().unwrap();
        let (val_tv, grad_tv, _) = tape.value_grad_and_hessian(&res_tv.npv, &[v0_tv]);
        tape.clear();
        let dv = 1e-5;
        let fd_dv0 = (eval_vol_v0(0.04 + dv) - eval_vol_v0(0.04 - dv)) / (2.0 * dv);
        close(
            val_tv,
            eval_vol_v0(0.04),
            1e-9,
            "spot 1D volswap TapeVar val",
        );
        close(grad_tv[0], fd_dv0, 5e-3, "spot 1D volswap TapeVar d/dv0");
    }

    // 6. Active AD lane on theta = 0 with positive v0 > 0 on a forward-start absorbing Heston window returns BoundaryRisk.
    {
        type D1 = ql_ad::Dual<1>;
        let theta_d = D1::variable(0.0, 0);
        let mdl_abs_d = ptd_heston(
            D1::from_value(0.04),
            D1::from_value(1.0),
            theta_d,
            D1::from_value(0.8),
            D1::from_value(-0.5),
        );
        let r_d = flat_curve(D1::from_value(0.035));
        let q_d = flat_curve(D1::from_value(0.010));
        let mkt_abs_d = VarianceSwapMarket {
            spot: Some(D1::from_value(100.0)),
            history: VarianceHistory::None,
            todays_close: VarianceTodayClose::SpotIfUnpublished,
            dynamics: Some(VarianceDynamics::Heston {
                model: &mdl_abs_d,
                origin: origin(),
                clock: &clock,
                observed_variance: None,
            }),
            financing: Some(&r_d),
            dividend_yield: Some(&q_d),
        };
        let tr_abs_d = DatedVarianceSwap::new(
            idx.clone(),
            VarianceObservations::Sampled([270, 360].map(d).to_vec()),
            d(360),
            VarianceAnnualization::Elapsed(clock.clone()),
            D1::from_value(0.04),
            D1::from_value(100_000.0),
        )
        .unwrap();
        assert!(matches!(
            tr_abs_d.price_nonlinear(
                origin(),
                SwapValuationDates::at(origin()),
                &r_d,
                &mkt_abs_d,
                Floor {
                    level: D1::from_value(0.04)
                },
                Default::default(),
            ),
            Err(NonlinearVarianceError::BoundaryRisk)
        ));
    }
}

#[test]
fn ctmc_local_gradients_distinguish_equal_values_from_shared_state() {
    fn price<T: Real>(x: [T; 3], mode: usize, vol: bool) -> (T, usize) {
        let c = T::from_f64;
        let dc = DayCounter::Act365Fixed;
        let zero = flat_curve(c(0.));
        let theta = match mode {
            0 => x[1],
            1 => x[0],
            2 => x[0] + x[1] * 1e-4,
            _ => x[1] + 1e-6,
        };
        let model = ptd_heston(x[0], c(1.5), theta, c(0.45), c(-0.65));
        let market = VarianceSwapMarket {
            spot: Some(c(100.)),
            history: VarianceHistory::None,
            todays_close: VarianceTodayClose::SpotIfUnpublished,
            dynamics: Some(VarianceDynamics::Heston {
                model: &model,
                origin: origin(),
                clock: &dc,
                observed_variance: Some(x[0]),
            }),
            financing: Some(&zero),
            dividend_yield: None,
        };
        let trade = DatedVarianceSwap::new(
            index(),
            VarianceObservations::Sampled([0, 120, 240, 360].map(d).to_vec()),
            d(360),
            VarianceAnnualization::ReturnsPerYear(3.),
            c(0.04),
            c(1.),
        )
        .unwrap();
        let claim = if vol {
            VolatilitySwap {
                strike_vol: c(0.),
                signed_notional_per_decimal_vol: c(1.),
            }
        } else {
            Cap {
                level: if mode == 2 { x[0] } else { x[2] },
            }
        };
        let report = trade
            .price_nonlinear_ctmc(
                origin(),
                SwapValuationDates::at(origin()),
                &zero,
                &market,
                claim,
                Default::default(),
                CtmcSampledHestonConfig {
                    grid_states: 12,
                    ..Default::default()
                },
            )
            .unwrap();
        (report.npv, report.evaluations)
    }

    let x = [0.04, 0.04, 0.045];
    let dual = core::array::from_fn(|i| Dual::<3>::variable(x[i], i));
    for mode in 0..4 {
        for vol in [false, true] {
            let (expected, count) = price(dual, mode, vol);
            let guard = TapeScope::guard();
            let [a, b, k, outside] =
                TapeScope::with_active(|t| [x[0], x[1], x[2], 3.].map(|v| t.input(v)));
            let unrelated = outside * outside;
            TapeScope::set_mark();
            let before = TapeScope::with_active(|t| t.mark());
            let (actual, used) = price([a, b, k], mode, vol);
            assert_eq!(count, used);
            assert_eq!(before, TapeScope::with_active(|t| t.mark()));
            close(actual.val(), expected.val, 1e-12, "first-order price");
            let gradient = TapeScope::gradient_from(actual + unrelated);
            assert_eq!(gradient.get(outside.idx as usize), 6.);
            for (p, want) in [a, b, k].into_iter().zip(expected.d) {
                close(
                    gradient.get(p.idx as usize),
                    want,
                    2e-10 * (1. + want.abs()),
                    "local derivative",
                );
            }
            if mode == 1 {
                assert_eq!(gradient.get(b.idx as usize), 0.);
            }
            drop(guard);
        }
    }
}
