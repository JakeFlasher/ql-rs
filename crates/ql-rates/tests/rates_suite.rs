//! Single integration-test target for ql-rates.

// Tests consolidated from cms_spread_suite.rs.
mod cms_spread_suite {
    use ql_rates::{CmsSpreadSpec, LognormalCmsSpreadPricer};

    fn spec() -> CmsSpreadSpec<f64> {
        CmsSpreadSpec {
            fixing_time: 1.0,
            payment_time: 1.0,
            accrual_factor: 0.5,
            discount_df: 0.98,
            gearing1: 1.0,
            gearing2: 1.0,
            spread: 0.0,
            swap_rate1: 0.04,
            swap_rate2: 0.02,
            vol1: 0.2,
            vol2: 0.25,
            rho: 0.2,
            shift1: 0.0,
            shift2: 0.0,
            mean_reversion: 0.0,
            annuity1: 1.0,
            annuity2: 1.0,
            swap_tenor1: 10.0,
            swap_tenor2: 5.0,
        }
    }

    #[test]
    fn cms_spread_parity_and_collar() {
        let s = spec();
        let k = 0.01;
        let cap = LognormalCmsSpreadPricer::caplet_pv(&s, k);
        let floor = LognormalCmsSpreadPricer::floorlet_pv(&s, k);
        let (f, pv) = LognormalCmsSpreadPricer::coupon_rate_and_pv(&s);
        assert!((cap - floor - 0.98 * 0.5 * (f - k)).abs() < 1e-12);
        let collar = LognormalCmsSpreadPricer::collar_pv(&s, 0.03, 0.0);
        assert!(
            (collar
                - (LognormalCmsSpreadPricer::caplet_pv(&s, 0.03)
                    - LognormalCmsSpreadPricer::floorlet_pv(&s, 0.0)))
            .abs()
                < 1e-12
        );
        assert!(pv > 0.0);
    }
}

// Tests consolidated from rates_suite.rs.
mod rates_suite {
    use ql_ad::{Dual, Real};
    use ql_curves::{DiscountCurve, FlatForwardCurve, YieldTermStructure};
    use ql_models::HullWhite1F;
    use ql_rates::*;
    use ql_time::Date;

    fn curve() -> (DiscountCurve<f64>, DiscountCurve<f64>) {
        let d = ql_time::Date::from_ymd(2024, 1, 1).unwrap();
        let t = vec![0.25, 0.5, 1., 2., 5., 10.];
        let df = t.iter().map(|x| (-0.02 * x).exp()).collect();
        let f = t.iter().map(|x| (-0.025 * x).exp()).collect();
        (
            DiscountCurve::new(d, t.clone(), df),
            DiscountCurve::new(d, t, f),
        )
    }

    #[test]
    fn lmm_clamps_mismatched_tenor_lengths() {
        let model = ForwardMarketModel {
            tenor_times: vec![0.0, 0.5],
            initial_forwards: vec![0.02, 0.025, 0.03],
            initial_df_t0: 1.0,
            displacements: vec![0.0; 3],
            volatilities: vec![0.1; 3],
            corr_decay: 0.1,
            corr_floor: 0.0,
            backward_looking_rfr: false,
        };
        let caplet = model.price_caplet_mc(0, 0.02, 2, 17);
        assert!(caplet.is_finite());
        let spec = CallableRangeAccrualSpec {
            notional: 1.0,
            coupon_rate: 0.01,
            lower_bound: 0.0,
            upper_bound: 1.0,
            call_period_indices: vec![],
            smoothing_eps: 1e-4,
        };
        assert!(
            model
                .price_callable_range_accrual_mc(&spec, 2, 17)
                .is_finite()
        );
    }
    #[test]
    fn caplet_price_and_strip_reprice() {
        let (d, f) = curve();
        let cap = IborCapFloor::from_schedule(1e6, 0.02, &[0.0, 0.25, 0.5, 0.75, 1.0], true);
        let p = cap.price_bachelier(&d, &f, &[0.01; 4]);
        assert!(p > 0.);
        let quotes = (1..=4)
            .map(|m| {
                (
                    IborCapFloor::from_schedule(
                        1e6,
                        0.02,
                        &(0..=m).map(|i| i as f64 * 0.25).collect::<Vec<_>>(),
                        true,
                    ),
                    0.01,
                )
            })
            .collect::<Vec<_>>();
        let strip = CalibratedCapletVolCurve::bootstrap_bachelier(&d, &f, &quotes).unwrap();
        for (c, q) in &quotes {
            let lhs = c.price_bachelier(&d, &f, &strip.caplet_vols);
            let rhs = c.price_bachelier(&d, &f, &vec![*q; c.caplets.len()]);
            assert!((lhs - rhs).abs() <= 1e-11 * rhs.abs().max(1.0));
        }

        // The IFT strip must map a perturbation of a flat par-cap quote to a
        // *positive* change in the corresponding caplet volatility.  This also
        // guards the sign in the lower-triangular Jacobian solve.
        let (_, cs01) = strip.value_and_par_cap_vega(|vols| {
            let cap = &strip.quotes[3].0;
            cap.price_bachelier(
                &d.to_ad_curve(
                    &d.discounts
                        .iter()
                        .map(|&x| ql_ad::TapeVar::from_f64(x))
                        .collect::<Vec<_>>(),
                ),
                &f.to_ad_curve(
                    &f.discounts
                        .iter()
                        .map(|&x| ql_ad::TapeVar::from_f64(x))
                        .collect::<Vec<_>>(),
                ),
                vols,
            )
        });
        assert!(cs01.iter().all(|x| *x >= -1e-8));
        let h = 1e-7;
        for j in 0..strip.quotes.len() {
            let mut up = strip.quotes.clone();
            let mut down = strip.quotes.clone();
            up[j].1 += h;
            down[j].1 -= h;
            let up_curve = CalibratedCapletVolCurve::bootstrap_bachelier(&d, &f, &up).unwrap();
            let down_curve = CalibratedCapletVolCurve::bootstrap_bachelier(&d, &f, &down).unwrap();
            let cap = &strip.quotes[3].0;
            let vp = cap.price_bachelier(&d, &f, &up_curve.caplet_vols);
            let vm = cap.price_bachelier(&d, &f, &down_curve.caplet_vols);
            let fd = (vp - vm) / (2.0 * h);
            assert!((cs01[j] - fd).abs() < 1e-4, "j={j} ift={} fd={fd}", cs01[j]);
        }
    }
    #[test]
    fn swaption_settlement_and_sabr_ad() {
        let (d, f) = curve();
        let s = EuropeanSwaption {
            notional: 1e6,
            strike: 0.025,
            expiry: 1.,
            swap_times: vec![1., 2., 3., 4., 5.],
            is_payer: true,
            settlement: SwaptionSettlement::Physical,
        };
        let p = s.price_bachelier(&d, &f, 0.01);
        let c = EuropeanSwaption {
            settlement: SwaptionSettlement::CashParYield,
            ..s.clone()
        };
        assert!(p > 0. && c.price_bachelier(&d, &f, 0.01) > 0.);
        let da = d.to_ad_curve(
            &d.discounts
                .iter()
                .map(|&x| Dual::<3>::from_value(x))
                .collect::<Vec<_>>(),
        );
        let fa = f.to_ad_curve(
            &f.discounts
                .iter()
                .map(|&x| Dual::<3>::from_value(x))
                .collect::<Vec<_>>(),
        );
        let a = s.price_sabr_bachelier(
            &da,
            &fa,
            Dual::variable(0.01, 0),
            0.5,
            Dual::variable(-0.2, 1),
            Dual::variable(0.5, 2),
        );
        assert!(a.val() > 0. && a.d.iter().any(|x| x.abs() > 0.));
    }
    #[test]
    fn g2_and_cheyette_and_cms() {
        let (d, _) = curve();
        let g = G2PlusPlus {
            a: 0.1,
            sigma: 0.01,
            b: 0.3,
            eta: 0.015,
            rho: -0.7,
        };
        let p = g.discount_bond_option(&d, true, 0.95, 1., 5.);
        assert!(p >= 0.);
        let sw = EuropeanSwaption {
            notional: 1e6,
            strike: 0.02,
            expiry: 1.,
            swap_times: (1..=6).map(|x| x as f64).collect(),
            is_payer: true,
            settlement: SwaptionSettlement::Physical,
        };
        assert!(g.swaption_price(&d, &sw, 16).val() > 0.);
        let v = Cheyette1F::<f64>::explicit_local_variance_third_order(0., 0., 0.04, 0.04, 0., 0.);
        assert!((v - 0.04).abs() < 1e-12);
        let cms = LinearTsrCmsPricer { mean_reversion: 0. };
        let r = cms.cms_swaplet_rate(&d, 1., 1., &[1., 2., 3., 4., 5.], |_| 0.01);
        let ann = (2..=5).map(|i| d.discount_factor(i as f64)).sum::<f64>();
        let forward = (d.discount_factor(1.) - d.discount_factor(5.)) / ann;
        assert!(r > forward);
        let mr = Dual::<1>::variable(0.0, 0);
        let d_ad = d.to_ad_curve(
            &d.discounts
                .iter()
                .map(|&x| Dual::<1>::from_value(x))
                .collect::<Vec<_>>(),
        );
        let ad_rate = LinearTsrCmsPricer { mean_reversion: mr }.cms_swaplet_rate(
            &d_ad,
            1.,
            1.,
            &[1., 2., 3., 4., 5.],
            |_| Dual::from_value(0.01),
        );
        let h = 1e-5;
        let up = LinearTsrCmsPricer { mean_reversion: h }.cms_swaplet_rate(
            &d,
            1.,
            1.,
            &[1., 2., 3., 4., 5.],
            |_| 0.01,
        );
        let down = LinearTsrCmsPricer { mean_reversion: -h }.cms_swaplet_rate(
            &d,
            1.,
            1.,
            &[1., 2., 3., 4., 5.],
            |_| 0.01,
        );
        assert!((ad_rate.d[0] - (up - down) / (2. * h)).abs() < 1e-6);
    }

    #[test]
    fn g2_swaption_dual_parameters_are_live() {
        let (d, _) = curve();
        let sw = EuropeanSwaption {
            notional: 1e6,
            strike: 0.02,
            expiry: 1.0,
            swap_times: (1..=6).map(|x| x as f64).collect(),
            is_payer: true,
            settlement: SwaptionSettlement::Physical,
        };
        let p = G2PlusPlus {
            a: Dual::variable(0.1, 0),
            sigma: Dual::variable(0.01, 1),
            b: Dual::variable(0.3, 2),
            eta: Dual::variable(0.015, 3),
            rho: Dual::variable(-0.7, 4),
        };
        let da = d.to_ad_curve(
            &d.discounts
                .iter()
                .map(|&x| Dual::<5>::from_value(x))
                .collect::<Vec<_>>(),
        );
        let ad = p.swaption_price(&da, &sw, 24);
        assert!(ad.d.iter().all(|x| x.abs() > 1e-10));
        let base = [0.1, 0.01, 0.3, 0.015, -0.7];
        for j in 0..5 {
            let mut up = base;
            let mut down = base;
            let h = 1e-6;
            up[j] += h;
            down[j] -= h;
            let mk = |x: [f64; 5]| G2PlusPlus {
                a: x[0],
                sigma: x[1],
                b: x[2],
                eta: x[3],
                rho: x[4],
            };
            let fd = (mk(up).swaption_price(&d, &sw, 24) - mk(down).swaption_price(&d, &sw, 24))
                / (2.0 * h);
            assert!(
                (ad.d[j] - fd).abs() / fd.abs().max(1.0) < 1e-6,
                "j={j} ad={} fd={fd}",
                ad.d[j]
            );
        }
    }

    #[test]
    fn bermudan_tree_and_fd_are_live_for_payer_and_receiver() {
        let curve = FlatForwardCurve::new(Date(0), 0.02);
        let model = HullWhite1F {
            a: 0.05,
            sigma: 0.01,
        };
        for is_payer in [true, false] {
            let s = BermudanSwaption {
                notional: 1.0,
                strike: 0.02,
                exercise_times: vec![1.0, 2.0],
                swap_times: (0..=5).map(|x| x as f64).collect(),
                is_payer,
                settlement: SwaptionSettlement::Physical,
            };
            let tree =
                HullWhiteBermudanTreeEngine { steps: 60 }.price_single_curve(&model, &curve, &s);
            let fd = Fd1dHullWhiteBermudanEngine {
                time_steps: 60,
                state_points: 101,
            }
            .price_single_curve(&model, &curve, &s);
            assert!(tree.is_finite() && fd.is_finite() && tree >= 0.0 && fd >= 0.0);
        }
    }

    #[test]
    fn g2_fmm_surface_invariants() {
        let (ois, fwd) = curve();
        let model = G2PlusPlus {
            a: 0.1,
            sigma: 0.01,
            b: 0.3,
            eta: 0.015,
            rho: -0.75,
        };
        let berm = BermudanSwaption {
            notional: 1_000_000.0,
            strike: 0.025,
            exercise_times: vec![1.0, 2.0],
            swap_times: vec![0.0, 1.0, 2.0, 3.0],
            is_payer: true,
            settlement: SwaptionSettlement::Physical,
        };
        let engine = G2ppBermudanSwaptionEngine::new(7, 5);
        let g2 = engine.price(&model, &ois, &berm);
        let g2_dual = engine.price_dual_curve(&model, &ois, &fwd, &berm);
        let european = model.swaption_price(
            &ois,
            &EuropeanSwaption {
                notional: berm.notional,
                strike: berm.strike,
                expiry: 1.0,
                swap_times: vec![1.0, 2.0, 3.0],
                is_payer: true,
                settlement: SwaptionSettlement::Physical,
            },
            5,
        );
        assert!(g2.is_finite() && g2_dual.is_finite() && g2 + 1e-8 >= european);
        let fmm = ForwardMarketModel {
            tenor_times: vec![0.0, 0.5, 1.0, 1.5],
            initial_forwards: vec![0.02, 0.021, 0.022],
            initial_df_t0: 1.0,
            displacements: vec![0.0; 3],
            volatilities: vec![0.2; 3],
            corr_decay: 1.0,
            corr_floor: 0.1,
            backward_looking_rfr: false,
        };
        let cap = fmm.price_caplet_mc(1, 0.02, 64, 11);
        let tarn = fmm.price_tarn_mc(
            &TarnSpec {
                notional: 1.0,
                target_coupon: 0.03,
                fixed_rate: 0.03,
                gearing: 1.0,
                coupon_floor: 0.0,
                coupon_cap: 0.05,
                smoothing_eps: 1e-3,
            },
            64,
            11,
        );
        let base = CallableRangeAccrualSpec {
            notional: 1.0,
            coupon_rate: 0.03,
            lower_bound: 0.0,
            upper_bound: 0.05,
            call_period_indices: vec![],
            smoothing_eps: 1e-3,
        };
        let called = CallableRangeAccrualSpec {
            call_period_indices: vec![1],
            ..base.clone()
        };
        let noncall = fmm.price_callable_range_accrual_mc(&base, 64, 11);
        let call = fmm.price_callable_range_accrual_mc(&called, 64, 11);
        assert!(cap.is_finite() && tarn.is_finite() && noncall.is_finite() && call.is_finite());
        assert!(call <= noncall + 1e-10);
    }
}

// Tests consolidated from rfr_suite.rs.
mod rfr_suite {
    use ql_ad::{Dual, Real};
    use ql_curves::FlatForwardCurve;
    use ql_rates::*;
    use ql_time::Date;

    #[test]
    fn willems_effective_params_and_limits() {
        let p = willems_backward_sabr_params(0.5, 1.0, 0.10, 1.0, -0.50, 0.50, 1.0);
        assert!((p.alpha_hat - 0.08203).abs() < 5e-4);
        assert!((p.rho_hat + 0.5030).abs() < 5e-4);
        assert!((p.nu_hat - 0.4112).abs() < 5e-4);
        let left = willems_backward_sabr_params(-1e-12, 1.0, 0.10, 0.5, -0.3, 0.4, 1.0);
        let right = willems_backward_sabr_params(0.0, 1.0, 0.10, 0.5, -0.3, 0.4, 1.0);
        assert!((left.alpha_hat - right.alpha_hat).abs() < 1e-11);
        assert!((left.rho_hat - right.rho_hat).abs() < 1e-11);
        assert!((left.nu_hat - right.nu_hat).abs() < 1e-11);
    }

    #[test]
    fn willems_forward_looking_uses_original_sabr_and_limits() {
        let base = RfrCapletSpec {
            notional: 1.0,
            forward_rate: 0.05,
            strike: 0.05,
            tau_0: 0.5,
            tau_1: 1.0,
            accrual_fraction: 0.5,
            discount_tau_1: 0.98,
            is_caplet: true,
            rate_type: RfrRateType::ForwardLooking,
        };
        let backward = RfrCapletSpec {
            rate_type: RfrRateType::BackwardLooking,
            ..base
        };
        let forward = willems_backward_sabr_caplet_price(&base, 0.10, 1.0, -0.50, 0.50, 1.0);
        let backward_value =
            willems_backward_sabr_caplet_price(&backward, 0.10, 1.0, -0.50, 0.50, 1.0);
        assert!(backward_value > forward);

        let backward_large_q =
            willems_backward_sabr_caplet_price(&backward, 0.10, 1.0, -0.50, 0.50, 100_000.0);
        assert!((backward_large_q - forward).abs() < 1e-5);

        let strikes = [0.03, 0.04, 0.05, 0.06, 0.07];
        let strip =
            willems_backward_sabr_caplet_strip(&base, &strikes, 0.10, 1.0, -0.50, 0.50, 1.0);
        for (&strike, &value) in strikes.iter().zip(&strip) {
            let mut s = base;
            s.strike = strike;
            let direct = willems_backward_sabr_caplet_price(&s, 0.10, 1.0, -0.50, 0.50, 1.0);
            assert!((value - direct).abs() < 1e-12);
        }
    }

    #[test]
    fn rfr_caplet_parity_and_ad() {
        let spec = RfrCapletSpec {
            notional: 1_000_000.0,
            forward_rate: 0.045,
            strike: 0.04,
            tau_0: 0.5,
            tau_1: 1.0,
            accrual_fraction: 0.5,
            discount_tau_1: 0.98,
            is_caplet: true,
            rate_type: RfrRateType::BackwardLooking,
        };
        let cap = price_rfr_caplet_black(&spec, 0.3, 0.0, 1.0);
        let mut floor = spec;
        floor.is_caplet = false;
        let flr = price_rfr_caplet_black(&floor, 0.3, 0.0, 1.0);
        let diff = cap - flr;
        let expected = spec.notional
            * spec.accrual_fraction
            * spec.discount_tau_1
            * (spec.forward_rate - spec.strike);
        assert!((diff - expected).abs() < 1e-8);
        let dspec = RfrCapletSpec {
            notional: Dual::<4>::variable(1_000_000.0, 0),
            forward_rate: Dual::variable(0.045, 1),
            strike: Dual::variable(0.04, 2),
            tau_0: Dual::from_f64(0.5),
            tau_1: Dual::from_f64(1.0),
            accrual_fraction: Dual::from_f64(0.5),
            discount_tau_1: Dual::variable(0.98, 3),
            is_caplet: true,
            rate_type: RfrRateType::BackwardLooking,
        };
        let x = price_rfr_caplet_bachelier(&dspec, Dual::from_f64(0.01), Dual::from_f64(1.0));
        assert!(x.val().is_finite() && x.d.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn hull_white_rfr_and_futures_are_finite() {
        let d = Date::from_ymd(2024, 1, 1).unwrap();
        let c = FlatForwardCurve::new(d, 0.03);
        let x = hw1f_rfr_caplet_price(
            &c,
            0.1,
            0.01,
            0.5,
            1.0,
            0.04,
            1_000_000.0,
            true,
            RfrRateType::BackwardLooking,
        );
        assert!(x.is_finite() && x > 0.0);
        let f = hw1f_sofr_futures_rate_3m(&c, 0.1, 0.01, 0.5, 0.75);
        assert!(f.is_finite());
    }
}
