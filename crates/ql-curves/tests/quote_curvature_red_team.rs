use ql_ad::{Dual, Dual2, Real, TapeVar};
use ql_curves::{
    CalibratedCurveSystem, DepositInstrument, DiscountCurve, IrsSwapInstrument, OisSwapInstrument,
    SingleCurveHelper, SingleCurveJet2Evaluator, YieldTermStructure,
    bootstrap_piecewise_curve_helpers,
};
use ql_time::{Date, DayCounter, Frequency};
use std::{any::Any, sync::Arc};

#[derive(Clone, Copy)]
struct FinancingRow {
    index: usize,
    quote: f64,
    raw_cash: bool,
    scale: f64,
}

impl FinancingRow {
    fn eval<T: Real>(&self, curve: &DiscountCurve<T>, quote: T) -> T {
        let prev = if self.index == 0 {
            T::one()
        } else {
            curve.discounts[0]
        };
        let p = curve.discounts[self.index];
        let tau = 0.25;
        let base = if self.raw_cash {
            let annual_rate = if self.index == 0 {
                quote
            } else {
                T::one() - quote / 100.0
            };
            p * (T::one() + annual_rate * tau) - prev
        } else {
            let fwd = (prev / p - T::one()) / tau;
            let implied = if self.index == 0 {
                fwd
            } else {
                (T::one() - fwd) * 100.0
            };
            implied - quote
        };
        base * self.scale
    }
}

impl SingleCurveHelper for FinancingRow {
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn pillar_time(&self, _: Date) -> f64 {
        (self.index + 1) as f64 * 0.25
    }
    fn quote_value(&self) -> f64 {
        self.quote
    }
    fn residual_curve(&self, curve: &DiscountCurve<f64>) -> f64 {
        self.eval(curve, self.quote)
    }
    fn residual_curve_dual(&self, curve: &DiscountCurve<Dual<1>>) -> Dual<1> {
        self.eval(curve, Dual::from_value(self.quote))
    }
    fn residual_curve_jet2(
        &self,
        curve: &DiscountCurve<Dual2<2>>,
        quote: Dual2<2>,
    ) -> Option<Dual2<2>> {
        Some(self.eval(curve, quote))
    }
    fn boxed_jet2_evaluator(&self) -> Option<SingleCurveJet2Evaluator> {
        let this = *self;
        Some(Arc::new(move |curve, quote| this.eval(curve, quote)))
    }
}

fn build_financing_system(quotes: [f64; 2], raw_cash: bool, scale: f64) -> CalibratedCurveSystem {
    let r0 = FinancingRow {
        index: 0,
        quote: quotes[0],
        raw_cash,
        scale,
    };
    let r1 = FinancingRow {
        index: 1,
        quote: quotes[1],
        raw_cash,
        scale,
    };
    CalibratedCurveSystem::from_single_curve_helpers(Date::EPOCH, &[&r0, &r1]).unwrap()
}

#[test]
fn red_team_raw_cash_and_normalized_quotes_and_extreme_row_scaling_match_exact_oracle() {
    let q = [-0.012, 98.25];
    let tau = 0.25;
    let notional = -2.3e6;

    // Exact closed-form holding: V(q0, P) = -2.3e6 * (1 + tau * q0)^(-1) * (1 + tau * (1 - P/100))^(-1/2)
    let q0_jet = Dual2::<2>::variable(q[0], 0);
    let q1_jet = Dual2::<2>::variable(q[1], 1);
    let exact_holding = Dual2::from_value(notional)
        / ((Dual2::one() + q0_jet * tau)
            * (Dual2::one() + (Dual2::one() - q1_jet / 100.0) * tau).sqrt());

    assert!((exact_holding.val - (-2_301_890.871_445)).abs() < 1e-6);
    assert!((exact_holding.d1[0] - 577_204.330_854).abs() < 1e-6);
    assert!((exact_holding.d1[1] - (-2_864.829_958)).abs() < 1e-6);
    assert!((exact_holding.d2[0][0] - (-289_470.577)).abs() < 1e-3);
    assert!((exact_holding.d2[0][1] - 718.362_58).abs() < 1e-5);
    assert!((exact_holding.d2[1][1] - (-10.696_32)).abs() < 1e-5);

    for raw_cash in [false, true] {
        for scale in [1.0, 1e-18, 1e18] {
            let sys = build_financing_system(q, raw_cash, scale);
            let pricer = |nodes: &[TapeVar<f64>]| {
                let ad_curve = sys.curves[0].to_ad_curve(nodes);
                ad_curve.discount_factor(0.375) * notional
            };

            let (val, dv01, gamma) = sys.try_value_par_dv01_and_gamma(pricer).unwrap();
            let (val_legacy, dv01_legacy, gamma_legacy) = sys.value_par_dv01_and_gamma(pricer);

            assert!((val - exact_holding.val).abs() < 1e-8);
            assert!((val_legacy - val).abs() < 1e-12);
            for i in 0..2 {
                assert!(
                    (dv01[i] - exact_holding.d1[i]).abs() < 1e-7,
                    "raw={raw_cash} scale={scale} dv01[{i}]: {} vs {}",
                    dv01[i],
                    exact_holding.d1[i]
                );
                assert!((dv01_legacy[i] - dv01[i]).abs() < 1e-8);
                for j in 0..2 {
                    assert!(
                        (gamma[(i, j)] - exact_holding.d2[i][j]).abs() < 1e-6,
                        "raw={raw_cash} scale={scale} gamma[({i},{j})]: {} vs {}",
                        gamma[(i, j)],
                        exact_holding.d2[i][j]
                    );
                    assert!((gamma_legacy[(i, j)] - gamma[(i, j)]).abs() < 1e-8);
                }
            }

            let u = [0.35, -1.7];
            let v = [-0.8, 0.45];
            let dir_h = sys.try_directional_quote_hessian(pricer, &u, &v).unwrap();
            let expected_dir = u[0] * gamma[(0, 0)] * v[0]
                + u[0] * gamma[(0, 1)] * v[1]
                + u[1] * gamma[(1, 0)] * v[0]
                + u[1] * gamma[(1, 1)] * v[1];
            assert!((dir_h - expected_dir).abs() < 1e-8);
        }
    }
}

#[test]
fn mixed_and_pure_quote_curvature_cancel_identically_and_live_quote_holding_is_exact() {
    #[derive(Clone, Copy)]
    struct ProductZeroHelper {
        quote: f64,
    }
    impl SingleCurveHelper for ProductZeroHelper {
        fn as_any(&self) -> &dyn Any {
            self
        }
        fn pillar_time(&self, _: Date) -> f64 {
            1.0
        }
        fn quote_value(&self) -> f64 {
            self.quote
        }
        fn residual_curve(&self, c: &DiscountCurve<f64>) -> f64 {
            (1.0 + self.quote) * (c.discounts[0] - self.quote)
        }
        fn residual_curve_jet2(
            &self,
            c: &DiscountCurve<Dual2<2>>,
            quote: Dual2<2>,
        ) -> Option<Dual2<2>> {
            Some((Dual2::one() + quote) * (c.discounts[0] - quote))
        }
        fn boxed_jet2_evaluator(&self) -> Option<SingleCurveJet2Evaluator> {
            Some(Arc::new(|c, quote| {
                (Dual2::one() + quote) * (c.discounts[0] - quote)
            }))
        }
    }

    let q0 = 0.85;
    let h = ProductZeroHelper { quote: q0 };
    let sys = CalibratedCurveSystem::from_single_curve_helpers(Date::EPOCH, &[&h]).unwrap();
    assert!((sys.parameters[0] - q0).abs() < 1e-14);

    // D(q) = q identically: F_Dq = 1 and F_qq = -2 must cancel so d^2 D / dq^2 == 0.
    let (v, g, gamma) = sys.try_value_par_dv01_and_gamma(|p| p[0]).unwrap();
    assert!((v - q0).abs() < 1e-14);
    assert!((g[0] - 1.0).abs() < 1e-13);
    assert!(gamma[(0, 0)].abs() < 1e-13, "gamma={}", gamma[(0, 0)]);

    // Holding that directly reads BOTH the calibrated DF and the live market quote:
    // V(D, q) = D^2 * exp(q) + 3 * D * q^2, with D(q) = q.
    let q_jet = Dual2::<1>::variable(q0, 0);
    let exact_live = q_jet * q_jet * q_jet.exp() + q_jet * (q_jet * q_jet) * 3.0;
    let (v_live, g_live, gamma_live) = sys
        .try_value_par_dv01_and_gamma_with_quotes(|p, qs| {
            p[0] * p[0] * qs[0].exp() + p[0] * qs[0] * qs[0] * 3.0
        })
        .unwrap();
    assert!((v_live - exact_live.val).abs() < 1e-13);
    assert!((g_live[0] - exact_live.d1[0]).abs() < 1e-12);
    assert!((gamma_live[(0, 0)] - exact_live.d2[0][0]).abs() < 1e-12);
}

#[test]
fn strict_checked_api_rejects_cubic_singularity_uninstrumented_helpers_and_noncausal_strips() {
    #[derive(Clone, Copy)]
    struct Cubic {
        center: f64,
    }
    impl SingleCurveHelper for Cubic {
        fn as_any(&self) -> &dyn Any {
            self
        }
        fn pillar_time(&self, _: Date) -> f64 {
            0.25
        }
        fn quote_value(&self) -> f64 {
            0.0
        }
        fn residual_curve(&self, c: &DiscountCurve<f64>) -> f64 {
            (c.discounts[0] - self.center).powi(3)
        }
        fn residual_curve_jet2(
            &self,
            c: &DiscountCurve<Dual2<2>>,
            quote: Dual2<2>,
        ) -> Option<Dual2<2>> {
            let z = c.discounts[0] - self.center;
            Some(z * z * z - quote)
        }
        fn boxed_jet2_evaluator(&self) -> Option<SingleCurveJet2Evaluator> {
            let center = self.center;
            Some(Arc::new(move |c, quote| {
                let z = c.discounts[0] - center;
                z * z * z - quote
            }))
        }
    }

    for center in [1.0, 0.95] {
        let cubic = Cubic { center };
        let sys = CalibratedCurveSystem::from_single_curve_helpers(Date::EPOCH, &[&cubic]).unwrap();
        assert!((sys.parameters[0] - center).abs() < 1e-13);
        assert!(sys.try_value_par_dv01_and_gamma(|n| n[0]).is_err());
        assert!(
            sys.try_value_par_dv01_and_gamma_with_quotes(|n, _| n[0])
                .is_err()
        );
        assert!(
            sys.try_directional_quote_hessian(|n| n[0], &[1.0], &[1.0])
                .is_err()
        );
    }

    // Third-party helper without residual_curve_jet2 / boxed_jet2_evaluator still bootstraps
    // and produces first-order DV01, while checked second-order APIs decline cleanly.
    struct LegacyHelper;
    impl SingleCurveHelper for LegacyHelper {
        fn as_any(&self) -> &dyn Any {
            self
        }
        fn pillar_time(&self, _: Date) -> f64 {
            0.5
        }
        fn quote_value(&self) -> f64 {
            0.04
        }
        fn residual_curve(&self, c: &DiscountCurve<f64>) -> f64 {
            (1.0 / c.discounts[0] - 1.0) / 0.5 - self.quote_value()
        }
    }
    let sys_legacy =
        CalibratedCurveSystem::from_single_curve_helpers(Date::EPOCH, &[&LegacyHelper]).unwrap();
    let (v_leg, dv_leg) = sys_legacy.value_and_par_dv01(|n| n[0] * 1_000_000.0);
    assert!((v_leg - 1_000_000.0 / 1.02).abs() < 1e-9);
    assert!((dv_leg[0] - (-500_000.0 / (1.02 * 1.02))).abs() < 1e-4);
    assert!(sys_legacy.try_value_par_dv01_and_gamma(|n| n[0]).is_err());
    assert!(
        sys_legacy
            .try_directional_quote_hessian(|n| n[0], &[1.0], &[1.0])
            .is_err()
    );

    // Non-causal helper whose first row depends on pillar 1 must fail final residual check.
    struct NonCausalFirst;
    impl SingleCurveHelper for NonCausalFirst {
        fn as_any(&self) -> &dyn Any {
            self
        }
        fn pillar_time(&self, _: Date) -> f64 {
            0.5
        }
        fn quote_value(&self) -> f64 {
            0.95
        }
        fn residual_curve(&self, c: &DiscountCurve<f64>) -> f64 {
            c.discounts[0] * c.discounts[1] - self.quote_value()
        }
    }
    let dep2 = DepositInstrument::new(
        Date::EPOCH,
        Date::EPOCH.add_days(365),
        0.05,
        DayCounter::Act365Fixed,
    );
    assert!(bootstrap_piecewise_curve_helpers(Date::EPOCH, &[&NonCausalFirst, &dep2]).is_err());
}

#[test]
fn wide_strip_over_64_pillars_and_multicurve_cross_block_quote_hessians_match_rebuilds() {
    let ref_date = Date::from_ymd(2025, 1, 2).unwrap();
    let k = 70usize;
    let base_quotes: Vec<f64> = (0..k).map(|i| 0.025 + 0.0002 * (i as f64)).collect();

    let build_wide = |qs: &[f64]| -> CalibratedCurveSystem {
        let dep = DepositInstrument::new(
            ref_date,
            ref_date.add_days(90),
            qs[0],
            DayCounter::Act365Fixed,
        );
        let swaps: Vec<OisSwapInstrument> = (1..k)
            .map(|i| OisSwapInstrument {
                start: ref_date,
                end: ref_date.add_days(90 * (i as i32 + 1)),
                fixed_rate: qs[i],
                frequency: Frequency::Annual,
                day_counter: DayCounter::Act365Fixed,
            })
            .collect();
        let mut refs: Vec<&dyn SingleCurveHelper> = Vec::with_capacity(k);
        refs.push(&dep);
        for s in &swaps {
            refs.push(s);
        }
        CalibratedCurveSystem::from_single_curve_helpers(ref_date, &refs).unwrap()
    };

    let sys70 = build_wide(&base_quotes);
    let times70 = sys70.curves[0].times.clone();
    let hold70 = |params: &[TapeVar<f64>]| {
        let c = DiscountCurve::new(ref_date, times70.clone(), params.to_vec());
        (c.discount_factor(4.12) * 1_500_000.0) + (c.discount_factor(17.1) * 2_500_000.0)
    };
    let hold70_f64 = |sys: &CalibratedCurveSystem| {
        sys.curves[0].discount_factor(4.12) * 1_500_000.0
            + sys.curves[0].discount_factor(17.1) * 2_500_000.0
    };

    let (v70, dv70, g70) = sys70.try_value_par_dv01_and_gamma(hold70).unwrap();
    let (v70_infallible, _, g70_infallible) = sys70.value_par_dv01_and_gamma(hold70);
    assert_eq!(g70.shape(), (70, 70));
    assert!((v70 - hold70_f64(&sys70)).abs() < 1e-9);
    assert!((v70 - v70_infallible).abs() < 1e-12);
    assert!((&g70 - &g70_infallible).norm() < 1e-9);

    // Check spot pair (15, 68) and diagonal (68, 68) via both directional API and full rebuilds.
    let mut e15 = vec![0.0; k];
    let mut e68 = vec![0.0; k];
    e15[15] = 1.0;
    e68[68] = 1.0;
    let dir_15_68 = sys70
        .try_directional_quote_hessian(hold70, &e15, &e68)
        .unwrap();
    assert!((dir_15_68 - g70[(15, 68)]).abs() < 1e-9);

    let h = 1e-4;
    let eval_at = |bumps: &[(usize, f64)]| {
        let mut q = base_quotes.clone();
        for &(idx, delta) in bumps {
            q[idx] += delta;
        }
        hold70_f64(&build_wide(&q))
    };
    let p0 = v70;
    let raw_dv68 = |step: f64| (eval_at(&[(68, step)]) - eval_at(&[(68, -step)])) / (2.0 * step);
    let rich_dv68 = (4.0 * raw_dv68(0.5 * h) - raw_dv68(h)) / 3.0;
    let fd_g68_68 = (eval_at(&[(68, h)]) + eval_at(&[(68, -h)]) - 2.0 * p0) / (h * h);
    let fd_g15_68 = (eval_at(&[(15, h), (68, h)])
        - eval_at(&[(15, h), (68, -h)])
        - eval_at(&[(15, -h), (68, h)])
        + eval_at(&[(15, -h), (68, -h)]))
        / (4.0 * h * h);
    assert!((dv70[68] - rich_dv68).abs() < 1e-4);
    assert!((g70[(68, 68)] - fd_g68_68).abs() / g70[(68, 68)].abs() < 1e-5);
    assert!((g70[(15, 68)] - fd_g15_68).abs() / g70[(15, 68)].abs().max(1.0) < 1e-4);

    // Multicurve OIS + IRS cross-block quote Hessian check (verifying non-block-diagonal OISxIRS terms).
    let ois_q = [0.035, 0.038, 0.041];
    let fwd_q = [0.044, 0.047, 0.051];
    let build_mc = |oq: [f64; 3], fq: [f64; 3]| {
        let d1 = DepositInstrument::new(
            ref_date,
            ref_date.add_days(365),
            oq[0],
            DayCounter::Act365Fixed,
        );
        let o2 = OisSwapInstrument {
            start: ref_date,
            end: ref_date.add_days(365 * 2),
            fixed_rate: oq[1],
            frequency: Frequency::Annual,
            day_counter: DayCounter::Act365Fixed,
        };
        let o3 = OisSwapInstrument {
            start: ref_date,
            end: ref_date.add_days(365 * 3),
            fixed_rate: oq[2],
            frequency: Frequency::Annual,
            day_counter: DayCounter::Act365Fixed,
        };
        let ois_helpers: [&dyn SingleCurveHelper; 3] = [&d1, &o2, &o3];
        let irs: Vec<IrsSwapInstrument> = (0..3)
            .map(|i| IrsSwapInstrument {
                start: ref_date,
                end: ref_date.add_days(365 * (i as i32 + 1)),
                fixed_rate: fq[i],
                frequency: Frequency::Annual,
                day_counter: DayCounter::Act365Fixed,
            })
            .collect();
        CalibratedCurveSystem::from_multicurve_helpers(ref_date, &ois_helpers, &irs).unwrap()
    };

    let mc = build_mc(ois_q, fwd_q);
    let mc_times = mc.curves[0].times.clone();
    let price_mc = |params: &[TapeVar<f64>]| {
        let ois_c = DiscountCurve::new(ref_date, mc_times.clone(), params[0..3].to_vec());
        let fwd_c = DiscountCurve::new(ref_date, mc_times.clone(), params[3..6].to_vec());
        let mut pv = TapeVar::from_f64(0.0);
        for step in 1..=6 {
            let t = 0.5 * (step as f64);
            let t_prev = t - 0.5;
            let df = ois_c.discount_factor(t);
            let fwd = (fwd_c.discount_factor(t_prev) / fwd_c.discount_factor(t) - 1.0) / 0.5;
            pv += (fwd - 0.046) * 0.5 * df * 5_000_000.0;
        }
        pv
    };
    let price_mc_f64 = |s: &CalibratedCurveSystem| {
        let mut pv = 0.0;
        for step in 1..=6 {
            let t = 0.5 * (step as f64);
            let t_prev = t - 0.5;
            let df = s.curves[0].discount_factor(t);
            let fwd =
                (s.curves[1].discount_factor(t_prev) / s.curves[1].discount_factor(t) - 1.0) / 0.5;
            pv += (fwd - 0.046) * 0.5 * df * 5_000_000.0;
        }
        pv
    };

    let (mc_val, mc_dv01, mc_gamma) = mc.try_value_par_dv01_and_gamma(price_mc).unwrap();
    assert!((mc_val - price_mc_f64(&mc)).abs() < 1e-9);
    // OIS-IRS cross-block must be genuinely non-zero.
    assert!(mc_gamma.view((0, 3), (3, 3)).norm() > 1_000.0);

    // Exact 6-variable Dual2<6> closed-form bootstrap oracle (zero root-solver noise!).
    let base6 = [ois_q[0], ois_q[1], ois_q[2], fwd_q[0], fwd_q[1], fwd_q[2]];
    let q6: [Dual2<6>; 6] = std::array::from_fn(|idx| Dual2::variable(base6[idx], idx));
    let do0 = Dual2::one() / (Dual2::one() + q6[0]);
    let do1 = (Dual2::one() - q6[1] * do0) / (Dual2::one() + q6[1]);
    let do2 = (Dual2::one() - q6[2] * (do0 + do1)) / (Dual2::one() + q6[2]);
    let df0 = Dual2::one() / (Dual2::one() + q6[3]);
    let flt0 = (Dual2::one() / df0 - Dual2::one()) * do0;
    let df1 = (df0 * do1) / (q6[4] * (do0 + do1) - flt0 + do1);
    let flt1 = (df0 / df1 - Dual2::one()) * do1;
    let df2 = (df1 * do2) / (q6[5] * (do0 + do1 + do2) - flt0 - flt1 + do2);

    let ois_exact = DiscountCurve::new(ref_date, mc_times.clone(), vec![do0, do1, do2]);
    let fwd_exact = DiscountCurve::new(ref_date, mc_times.clone(), vec![df0, df1, df2]);
    let mut exact_mc = Dual2::<6>::zero();
    for step in 1..=6 {
        let t = 0.5 * (step as f64);
        let t_prev = t - 0.5;
        let df = ois_exact.discount_factor(t);
        let fwd = (fwd_exact.discount_factor(t_prev) / fwd_exact.discount_factor(t) - 1.0) / 0.5;
        exact_mc += (fwd - 0.046) * 0.5 * df * 5_000_000.0;
    }

    assert!((mc_val - exact_mc.val).abs() < 1e-8);
    for i in 0..6 {
        assert!(
            (mc_dv01[i] - exact_mc.d1[i]).abs() < 1e-7,
            "mc_dv01[{i}]: {} vs {}",
            mc_dv01[i],
            exact_mc.d1[i]
        );
        for j in 0..6 {
            assert!(
                (mc_gamma[(i, j)] - exact_mc.d2[i][j]).abs() < 1e-6,
                "mc_gamma[({i},{j})]: exact_ift={} closed_form={}",
                mc_gamma[(i, j)],
                exact_mc.d2[i][j]
            );
        }
    }

    let dir_u = [0.4, -0.7, 1.1, -0.3, 0.9, -0.5];
    let dir_v = [-0.6, 0.8, 0.2, 1.2, -0.4, 0.7];
    let dir_mc = mc
        .try_directional_quote_hessian(price_mc, &dir_u, &dir_v)
        .unwrap();
    let mut expected_mc = 0.0;
    for i in 0..6 {
        for j in 0..6 {
            expected_mc += dir_u[i] * mc_gamma[(i, j)] * dir_v[j];
        }
    }
    assert!((dir_mc - expected_mc).abs() < 1e-7);
}

#[test]
fn rejects_multi_pillar_cubic_inflection_mutated_snapshots_bad_jet2_and_small_scale_non_causal() {
    let ref_date = Date::EPOCH;

    // 1. 2-pillar cubic inflection where row 1 has O(1) dependence on D_0 and O(1e-30) slope on D_1.
    #[derive(Clone, Copy)]
    struct CoupledCubicSecond {
        d0_star: f64,
        center: f64,
    }
    impl SingleCurveHelper for CoupledCubicSecond {
        fn as_any(&self) -> &dyn Any {
            self
        }
        fn pillar_time(&self, _: Date) -> f64 {
            0.5
        }
        fn quote_value(&self) -> f64 {
            0.0
        }
        fn residual_curve(&self, c: &DiscountCurve<f64>) -> f64 {
            let z = c.discounts[1] - self.center;
            (c.discounts[0] - self.d0_star) + z * z * z
        }
        fn residual_curve_dual(&self, c: &DiscountCurve<Dual<1>>) -> Dual<1> {
            let z = c.discounts[1] - self.center;
            (c.discounts[0] - self.d0_star) + z * z * z
        }
        fn residual_curve_jet2(
            &self,
            c: &DiscountCurve<Dual2<2>>,
            quote: Dual2<2>,
        ) -> Option<Dual2<2>> {
            let z = c.discounts[1] - self.center;
            Some((c.discounts[0] - self.d0_star) + z * z * z - quote)
        }
        fn boxed_jet2_evaluator(&self) -> Option<SingleCurveJet2Evaluator> {
            let this = *self;
            Some(Arc::new(move |c, quote| {
                let z = c.discounts[1] - this.center;
                (c.discounts[0] - this.d0_star) + z * z * z - quote
            }))
        }
    }

    let dep0 = DepositInstrument::new(
        ref_date,
        ref_date.add_days(91),
        0.04,
        DayCounter::Act365Fixed,
    );
    let d0_cal = bootstrap_piecewise_curve_helpers(ref_date, &[&dep0])
        .unwrap()
        .discounts[0];
    let cub2 = CoupledCubicSecond {
        d0_star: d0_cal,
        center: 0.93,
    };
    if let Ok(sys_cub) = CalibratedCurveSystem::from_single_curve_helpers(ref_date, &[&dep0, &cub2])
    {
        assert!(
            sys_cub
                .try_value_par_dv01_and_gamma(|p| p[0] + p[1])
                .is_err(),
            "cubic inflection on second pillar must not be masked by column rescaling"
        );
    }

    // 2. Stale/mutated public fields on CalibratedCurveSystem must fail curvature certification.
    let dep1 = DepositInstrument::new(
        ref_date,
        ref_date.add_days(182),
        0.045,
        DayCounter::Act365Fixed,
    );
    let mut sys_mut =
        CalibratedCurveSystem::from_single_curve_helpers(ref_date, &[&dep0, &dep1]).unwrap();
    sys_mut.quotes[0] += 0.005;
    assert!(
        sys_mut
            .try_value_par_dv01_and_gamma(|p| p[0] + p[1])
            .is_err()
    );

    // 3. Custom helper whose boxed_jet2_evaluator disagrees with residual_curve_jet2 must fail.
    #[derive(Clone, Copy)]
    struct MismatchedBoxedHelper;
    impl SingleCurveHelper for MismatchedBoxedHelper {
        fn as_any(&self) -> &dyn Any {
            self
        }
        fn pillar_time(&self, _: Date) -> f64 {
            0.25
        }
        fn quote_value(&self) -> f64 {
            0.04
        }
        fn residual_curve(&self, c: &DiscountCurve<f64>) -> f64 {
            (1.0 / c.discounts[0] - 1.0) * 4.0 - 0.04
        }
        fn residual_curve_dual(&self, c: &DiscountCurve<Dual<1>>) -> Dual<1> {
            (Dual::one() / c.discounts[0] - Dual::one()) * 4.0 - 0.04
        }
        fn residual_curve_jet2(
            &self,
            c: &DiscountCurve<Dual2<2>>,
            quote: Dual2<2>,
        ) -> Option<Dual2<2>> {
            Some((Dual2::one() / c.discounts[0] - Dual2::one()) * 4.0 - quote)
        }
        fn boxed_jet2_evaluator(&self) -> Option<SingleCurveJet2Evaluator> {
            Some(Arc::new(|c, quote| (c.discounts[0] - quote) * 2.0))
        }
    }
    let sys_bad_box =
        CalibratedCurveSystem::from_single_curve_helpers(ref_date, &[&MismatchedBoxedHelper])
            .unwrap();
    assert!(sys_bad_box.try_value_par_dv01_and_gamma(|p| p[0]).is_err());

    // 4. Tiny-scale non-causal helper and step jump with O(1) foreign quote must be rejected.
    struct TinyNonCausalFirst;
    impl SingleCurveHelper for TinyNonCausalFirst {
        fn as_any(&self) -> &dyn Any {
            self
        }
        fn pillar_time(&self, _: Date) -> f64 {
            0.25
        }
        fn quote_value(&self) -> f64 {
            0.95
        }
        fn residual_curve(&self, c: &DiscountCurve<f64>) -> f64 {
            1e-15 * (c.discounts[0] * c.discounts[1] - 0.95)
        }
        fn residual_curve_dual(&self, c: &DiscountCurve<Dual<1>>) -> Dual<1> {
            (c.discounts[0] * c.discounts[1] - 0.95) * 1e-15
        }
    }
    assert!(bootstrap_piecewise_curve_helpers(ref_date, &[&TinyNonCausalFirst, &dep1]).is_err());

    struct TinyStepHelper;
    impl SingleCurveHelper for TinyStepHelper {
        fn as_any(&self) -> &dyn Any {
            self
        }
        fn pillar_time(&self, _: Date) -> f64 {
            0.25
        }
        fn quote_value(&self) -> f64 {
            1.0
        }
        fn residual_curve(&self, c: &DiscountCurve<f64>) -> f64 {
            1e-15 * (c.discounts[0] - 0.95).signum()
        }
        fn residual_curve_dual(&self, _: &DiscountCurve<Dual<1>>) -> Dual<1> {
            Dual::from_value(0.0)
        }
    }
    assert!(bootstrap_piecewise_curve_helpers(ref_date, &[&TinyStepHelper]).is_err());
}

#[test]
fn restored_discount_system_recovers_legacy_and_checked_risk() {
    let mut system = build_financing_system([-0.012, 98.25], true, 1.);
    let price = |x: &[TapeVar]| x[0] * x[1];
    let expected = system.try_value_par_dv01_and_gamma(price).unwrap();
    let original = system.quotes.clone();
    system.quotes.clear();
    assert!(system.try_value_par_dv01_and_gamma(price).is_err());
    let (price_bad, gradient, gamma) = system.value_par_dv01_and_gamma(price);
    assert_eq!(gradient.len(), 2);
    assert_eq!(gamma.shape(), (2, 2));
    assert!(price_bad.is_nan() && gradient.iter().chain(gamma.iter()).all(|v| v.is_nan()));
    assert!(system.vjp(&[1., 2.]).iter().all(|v| v.is_nan()));
    assert!(system.jvp(&[1., 2.]).iter().all(|v| v.is_nan()));
    system.quotes = original;
    assert_eq!(expected, system.value_par_dv01_and_gamma(price));
    assert_eq!(
        expected,
        system.try_value_par_dv01_and_gamma(price).unwrap()
    );
}
