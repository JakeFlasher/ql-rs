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

mod w12_g2_variance {
    use ql_ad::{Dual, Dual2};
    use ql_curves::DiscountCurve;
    use ql_rates::G2PlusPlus;
    use ql_time::Date;

    fn model<T: ql_ad::Real>(a: T, b: T) -> G2PlusPlus<T> {
        G2PlusPlus {
            a,
            b,
            sigma: T::from_f64(0.2),
            eta: T::from_f64(0.3),
            rho: T::from_f64(-0.25),
        }
    }

    fn max_error(a: Dual2<2>, b: Dual2<2>) -> f64 {
        assert!(a.val.is_finite() && b.val.is_finite());
        assert!(
            a.d1.iter()
                .chain(a.d2.iter().flatten())
                .chain(b.d1.iter())
                .chain(b.d2.iter().flatten())
                .all(|v| v.is_finite()),
            "{a:?} vs {b:?}"
        );
        let mut error = (a.val - b.val).abs();
        for i in 0..2 {
            error = error.max((a.d1[i] - b.d1[i]).abs());
            for j in 0..2 {
                error = error.max((a.d2[i][j] - b.d2[i][j]).abs());
            }
        }
        error
    }

    fn gauss() -> Vec<(f64, f64)> {
        let n = 32;
        (0..n)
            .map(|i| {
                let mut z = (std::f64::consts::PI * (i as f64 + 0.75) / (n as f64 + 0.5)).cos();
                let mut derivative = 0.0;
                for _ in 0..10 {
                    let (mut p0, mut p1) = (1.0, z);
                    for k in 2..=n {
                        (p0, p1) = (
                            p1,
                            ((2 * k - 1) as f64 * z * p1 - (k - 1) as f64 * p0) / k as f64,
                        );
                    }
                    derivative = n as f64 * (z * p1 - p0) / (z * z - 1.0);
                    z -= p1 / derivative;
                }
                (
                    (1.0 + z) * 0.5,
                    1.0 / ((1.0 - z * z) * derivative * derivative),
                )
            })
            .collect()
    }

    // Independent nested time integrals for B, dB/da, d²B/da²;
    // no decay-ratio formula or differentiated quotient.
    fn oracle(a: f64, b: f64, t: f64) -> Dual2<2> {
        let nodes = gauss();
        let mut result = Dual2::from_value(0.0);
        for &(w, weight) in &nodes {
            let s = t * w;
            let moments = |rate: f64| {
                let mut out = [0.0; 3];
                for &(z, wz) in &nodes {
                    let u = s * z;
                    let value = (-rate * u).exp() * s * wz;
                    out[0] += value;
                    out[1] -= u * value;
                    out[2] += u * u * value;
                }
                out
            };
            let aa = moments(a);
            let bb = moments(b);
            let av = Dual2 {
                val: aa[0],
                d1: [aa[1], 0.0],
                d2: [[aa[2], 0.0], [0.0, 0.0]],
            };
            let bv = Dual2 {
                val: bb[0],
                d1: [0.0, bb[1]],
                d2: [[0.0, 0.0], [0.0, bb[2]]],
            };
            result += (av * av * 0.04 + bv * bv * 0.09 - av * bv * 0.03) * (t * weight);
        }
        result
    }

    #[test]
    fn w12_g2_zero_and_all_regimes_match_independent_integrals() {
        let mut residual = 0.0_f64;
        let exact = Dual2 {
            val: 0.26666666666666666,
            d1: [-0.1, -0.3],
            d2: [[0.2346666666666667, -0.048], [-0.048, 0.608]],
        };
        let zero = model(Dual2::variable(0.0, 0), Dual2::variable(0.0, 1)).v_fn(2.0);
        let zero_error = max_error(zero, exact);
        assert!(zero_error < 2e-16, "{zero:?}");
        for (a, b) in [
            (0.0, 0.0),
            (1e-12, -1e-12),
            (0.01, -0.03),
            (0.0, 0.2),
            (0.2, 0.0),
            (0.0, -0.2),
            (0.02, 0.75),
            (0.75, 0.02),
            (0.02, 1.0),
            (0.02, -1.0),
            (0.02, 3.0),
            (0.02, 20.0),
            (0.2, -0.2),
            (-0.2, 0.2),
            (0.8, -0.8),
            (0.2, 0.3),
        ] {
            let want = oracle(a, b, 2.0);
            let got = model(Dual2::variable(a, 0), Dual2::variable(b, 1)).v_fn(2.0);
            let error = max_error(got, want);
            residual = residual.max(error);
            assert!(
                error < 2e-12,
                "a={a}, b={b}, error={error:e}, {got:?} vs {want:?}"
            );
            let first = model(Dual::variable(a, 0), Dual::<2>::variable(b, 1)).v_fn(2.0);
            assert!((first.val - want.val).abs() < 2e-13);
            for i in 0..2 {
                assert!((first.d[i] - want.d1[i]).abs() < 2e-13);
            }
            assert!((model(a, b).v_fn(2.0) - want.val).abs() < 2e-13);
        }
        println!(
            "F06 zero oracle residual={zero_error:.17e}; quadrature jet residual={residual:.17e}"
        );
    }

    #[test]
    fn w12_g2_regime_switches_and_affine_bond_jets() {
        let mut jump = 0.0_f64;
        for boundary in [-0.5_f64, -0.05, 0.05, 0.5] {
            for other in [-1.0, -0.2, -0.01, 0.0, 0.01, 0.2, 0.75, 1.0] {
                for swap in [false, true] {
                    let value = |x| {
                        let (a, b) = if swap { (other, x) } else { (x, other) };
                        model(Dual2::variable(a, 0), Dual2::variable(b, 1)).v_fn(2.0)
                    };
                    let error = max_error(value(boundary.next_down()), value(boundary.next_up()));
                    jump = jump.max(error);
                    assert!(
                        error < 1e-14,
                        "boundary={boundary}, other={other}, swap={swap}, jump={error:e}"
                    );
                }
            }
        }
        for boundary in [-0.75_f64, 0.75, 16.0] {
            let value = |x| model(Dual2::variable(0.02, 0), Dual2::variable(x, 1)).v_fn(2.0);
            let error = max_error(value(boundary.next_down()), value(boundary.next_up()));
            jump = jump.max(error);
            assert!(error < 1e-14, "moment crossover {boundary}: {error:e}");
        }
        // The a+b decay ratio also crosses its small-argument threshold.
        for b in [-0.25_f64, -0.15] {
            let value = |x| model(Dual2::variable(0.2, 0), Dual2::variable(x, 1)).v_fn(2.0);
            let error = max_error(value(b.next_down()), value(b.next_up()));
            jump = jump.max(error);
            assert!(error < 1e-14, "sum crossover {b}: {error:e}");
        }
        let c = Dual2::from_value;
        let curve = DiscountCurve::new(Date(0), vec![1.0, 3.0], vec![c(1.0); 2]);
        let m = model(Dual2::variable(0.0, 0), Dual2::variable(0.2, 1));
        let got = m.discount_bond(&curve, 1.0, 3.0, c(0.0), c(0.0));
        use ql_ad::Real;
        let want =
            ((oracle(0.0, 0.2, 2.0) - oracle(0.0, 0.2, 3.0) + oracle(0.0, 0.2, 1.0)) * 0.5).exp();
        let affine_error = max_error(got, want);
        assert!(affine_error < 2e-12, "{got:?} vs {want:?}");
        println!("F06 maximum crossover jump={jump:.17e}; affine jet residual={affine_error:.17e}");
    }
}

#[test]
fn cash_swaption_stub_annuity_matches_product_oracle_and_guards() {
    use ql_ad::{Dual2, Real};
    use ql_curves::FlatForwardCurve;
    use ql_rates::{EuropeanSwaption, SwaptionSettlement};
    use ql_time::Date;
    let date = Date::from_ymd(2024, 1, 1).unwrap();
    let rate = 0.03_f64;
    let par = ((-rate).exp() - (-2.0 * rate).exp())
        / (0.25 * (-1.25 * rate).exp() + 0.75 * (-2.0 * rate).exp());
    let s = EuropeanSwaption {
        notional: 1e6,
        strike: par,
        expiry: 1.0,
        swap_times: vec![1.0, 1.25, 2.0],
        is_payer: true,
        settlement: SwaptionSettlement::CashParYield,
    };
    let curve = FlatForwardCurve::new(date, rate);
    let price = s.price_bachelier(&curve, &curve, 0.01);
    assert!((price - 3778.430622850719).abs() < 1e-9);
    let r = Dual2::<2>::variable(rate, 0);
    let v = Dual2::<2>::variable(0.01, 1);
    let curve_ad = FlatForwardCurve::new(date, r);
    let got = s.price_bachelier(&curve_ad, &curve_ad, v);
    let forward =
        ((-r).exp() - (-r * 2.0).exp()) / ((-r * 1.25).exp() * 0.25 + (-r * 2.0).exp() * 0.75);
    let d1 = Dual2::one() + forward * 0.25;
    let d2 = Dual2::one() + forward * 0.75;
    let annuity = (-r).exp() * (Dual2::from_value(0.25) / d1 + Dual2::from_value(0.75) / (d1 * d2));
    let d = (forward - par) / v;
    let expected = annuity * ((forward - par) * d.norm_cdf() + v * d.norm_pdf()) * 1e6;
    for (a, b) in got.d1.into_iter().chain(got.d2.into_iter().flatten()).zip(
        expected
            .d1
            .into_iter()
            .chain(expected.d2.into_iter().flatten()),
    ) {
        assert!(
            (a - b).abs() < 1e-8 * b.abs().max(1.0),
            "stub jet {a} != {b}"
        );
    }
    assert!((s.price_sabr_bachelier(&curve, &curve, 0.01, 0.0, 0.0, 0.0) - price).abs() < 1e-9);
    for times in [
        vec![1.0, 1.0, 2.0],
        vec![1.0, 2.0, 1.5],
        vec![1.0, f64::NAN, 2.0],
    ] {
        let bad = EuropeanSwaption {
            swap_times: times,
            ..s.clone()
        };
        assert!(std::panic::catch_unwind(|| bad.price_bachelier(&curve, &curve, 0.01)).is_err());
    }
    let bad = EuropeanSwaption {
        notional: f64::INFINITY,
        ..s.clone()
    };
    assert!(std::panic::catch_unwind(|| bad.price_bachelier(&curve, &curve, 0.01)).is_err());
    let discount = FlatForwardCurve::new(date, 100.0);
    let negative = FlatForwardCurve::new(date, -10.0);
    assert!(std::panic::catch_unwind(|| s.price_bachelier(&discount, &negative, 0.01)).is_err());
    let nonfinite = FlatForwardCurve::new(date, f64::NAN);
    assert!(std::panic::catch_unwind(|| s.price_bachelier(&nonfinite, &curve, 0.01)).is_err());
    println!("irregular cash swaption={price:.15}");
}

#[test]
fn w14_swaption_zero_tiny_and_invalid_volatility_jets() {
    use ql_ad::Dual;
    use ql_ad::Dual2;
    use ql_curves::FlatForwardCurve;
    use ql_rates::{EuropeanSwaption, SwaptionSettlement};
    use ql_time::Date;

    let date = Date::from_ymd(2024, 1, 1).unwrap();
    let curve = FlatForwardCurve::new(date, 0.0);
    let swaption = EuropeanSwaption {
        notional: 1.0,
        strike: 0.0,
        expiry: 1.0,
        swap_times: vec![1.0, 2.0, 3.0],
        is_payer: true,
        settlement: SwaptionSettlement::Physical,
    };
    let right_vega = 2.0 / std::f64::consts::TAU.sqrt();
    let curve_d = FlatForwardCurve::new(date, Dual::<1>::from_value(0.0));
    let zero = swaption.price_bachelier(&curve_d, &curve_d, Dual::<1>::variable(0.0, 0));
    assert_eq!(zero.val, 0.0);
    assert!((zero.d[0] - right_vega).abs() < 1e-15);
    assert!(swaption.price_bachelier(&curve, &curve, 1e-16) > 0.0);
    assert!(swaption.price_bachelier(&curve, &curve, -0.01).is_nan());

    let curve_d2 = FlatForwardCurve::new(date, Dual2::<2>::from_value(0.0));
    let zero2 = swaption.price_bachelier(&curve_d2, &curve_d2, Dual2::<2>::variable(0.0, 0));
    assert_eq!(zero2.val, 0.0);
    assert!((zero2.d1[0] - right_vega).abs() < 1e-15);
    assert!(zero2.d1[1].abs() < 1e-15);
    let zero2_black =
        swaption.price_shifted_black76(&curve_d2, &curve_d2, Dual2::<2>::variable(0.0, 0), 1.0);
    assert_eq!(zero2_black.val, 0.0);
    assert!((zero2_black.d1[0] - right_vega).abs() < 1e-15);
    assert!(zero2_black.d1[1].abs() < 1e-15);

    let ois_const = FlatForwardCurve::new(date, Dual::<1>::from_value(0.0));
    let fwd_seeded = FlatForwardCurve::new(date, Dual::<1>::variable(0.0, 0));
    let kink = swaption.price_bachelier(&ois_const, &fwd_seeded, Dual::<1>::from_value(0.0));
    assert_eq!(kink.val, 0.0);
    assert!(kink.d[0].is_nan());
    let kink_black =
        swaption.price_shifted_black76(&ois_const, &fwd_seeded, Dual::<1>::from_value(0.0), 1.0);
    assert_eq!(kink_black.val, 0.0);
    assert!(kink_black.d[0].is_nan());

    let black =
        swaption.price_shifted_black76(&curve_d, &curve_d, Dual::<1>::variable(0.0, 0), 1.0);
    assert_eq!(black.val, 0.0);
    assert!((black.d[0] - right_vega).abs() < 1e-15);
    assert!(swaption.price_shifted_black76(&curve, &curve, 1e-16, 1.0) > 0.0);
    assert!(
        swaption
            .price_shifted_black76(&curve, &curve, -0.01, 1.0)
            .is_nan()
    );
}

#[test]
fn w14_swaption_atm_tiny_black76_curve_rate_second_order_jets() {
    use ql_ad::Dual2;
    use ql_curves::FlatForwardCurve;
    use ql_rates::{EuropeanSwaption, SwaptionSettlement};
    use ql_time::Date;

    let date = Date::from_ymd(2024, 1, 1).unwrap();
    let rate = 0.03_f64;
    let df0 = (-rate).exp();
    let df1 = (-2.0 * rate).exp();
    // Forward-dual division uses a reciprocal multiply; use the same rounded
    // primal when pinning the strike exactly at ATM.
    let forward = df0 * (1.0 / df1) - 1.0;
    let shift = 1.0;
    let notional = 1e6;
    let c = (2.0 * std::f64::consts::PI).sqrt().recip();
    let s1 = df0 / df1;
    let s2 = s1;
    let a = df1;
    let a1 = -2.0 * a;
    let a2 = 4.0 * a;
    let f = forward + shift;

    let close = |label: &str, got: f64, expected: f64| {
        let tolerance = 2e-11 * expected.abs().max(1.0);
        assert!(
            (got - expected).abs() <= tolerance,
            "{label}: got={got:.17e}, expected={expected:.17e}, error={:.3e}, tolerance={tolerance:.3e}",
            (got - expected).abs()
        );
    };

    for &is_payer in &[true, false] {
        for &vol in &[1e-12, 1e-16] {
            let swaption = EuropeanSwaption {
                notional,
                strike: forward,
                expiry: 1.0,
                swap_times: vec![1.0, 2.0],
                is_payer,
                settlement: SwaptionSettlement::Physical,
            };
            let rate_ad = Dual2::<2>::variable(rate, 0);
            let vol_ad = Dual2::<2>::variable(vol, 1);
            let curve = FlatForwardCurve::new(date, rate_ad);
            let got = swaption.price_shifted_black76(&curve, &curve, vol_ad, shift);

            let st2 = vol * vol;
            let erf_series = 1.0 - st2 / 24.0;
            let om = if is_payer { 1.0 } else { -1.0 };
            let v0 = f * vol * c * erf_series;
            let vs = 0.5 * om + vol * 0.5 * c * erf_series;
            let vss = (-0.125 * st2).exp() * c / (f * vol);
            let vvol = f * c * (1.0 - st2 / 8.0);
            let vsv = 0.5 * c * (1.0 - st2 / 8.0);
            let expected_delta = notional * (a1 * v0 + a * vs * s1);
            let expected_vega = notional * a * vvol;
            let expected_gamma =
                notional * (a2 * v0 + 2.0 * a1 * vs * s1 + a * (vss * s1 * s1 + vs * s2));
            let expected_vanna = notional * (a1 * vvol + a * vsv * s1);
            let side = if is_payer { "payer" } else { "receiver" };
            close(&format!("{side} {vol:e} delta"), got.d1[0], expected_delta);
            close(&format!("{side} {vol:e} vega"), got.d1[1], expected_vega);
            close(
                &format!("{side} {vol:e} gamma"),
                got.d2[0][0],
                expected_gamma,
            );
            close(
                &format!("{side} {vol:e} vanna"),
                got.d2[0][1],
                expected_vanna,
            );
            close(
                &format!("{side} {vol:e} vanna symmetry"),
                got.d2[1][0],
                expected_vanna,
            );
        }
    }
}

#[test]
fn normal_swaption_cube_delegates_to_correct_normal_sabr() {
    use ql_ad::Dual2;
    use ql_rates::{SwaptionSabrCube, SwaptionSabrNode};
    let c = Dual2::<1>::from_value;
    let node = SwaptionSabrNode {
        expiry: 1.0,
        swap_tenor: 5.0,
        forward: c(-0.02),
        alpha: Dual2::variable(0.01, 0),
        beta: 0.0,
        rho: c(-0.3),
        nu: c(0.2),
    };
    let cube = SwaptionSabrCube {
        expiries: vec![1.0],
        swap_tenors: vec![5.0],
        beta: 0.0,
        nodes: vec![vec![node]],
        use_normal_vol: true,
    };
    let got = cube.implied_vol(1.0, 5.0, c(-0.02), c(-0.02));
    let factor = 1.0 + (2.0 - 3.0 * 0.3_f64.powi(2)) * 0.2_f64.powi(2) / 24.0;
    assert!((got.val - 0.01 * factor).abs() < 1e-17);
    assert!((got.d1[0] - factor).abs() < 1e-15);
    assert!(got.d2[0][0].abs() < 1e-15);
}
