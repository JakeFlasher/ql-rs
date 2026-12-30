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

    #[test]
    fn cms_spread_shifted_convexity_normal_vol_and_negative_gearing() {
        use ql_ad::{Dual, Dual2, Real, TapeScope, TapeVar};

        // 1. Shifted zero-rate convexity: swap_rate1 = 0 with shift1 = 0.03 has nonzero convexity
        // matching exact -A'(0)/A(0) = tenor / 2.
        let mut s_zero = spec();
        s_zero.swap_rate1 = 0.0;
        s_zero.shift1 = 0.03;
        s_zero.vol1 = 0.25;
        s_zero.fixing_time = 2.0;
        s_zero.payment_time = 2.0;
        s_zero.swap_tenor1 = 10.0;
        s_zero.gearing2 = 0.0;
        s_zero.mean_reversion = 0.0;
        let (adj_fwd, _) = LognormalCmsSpreadPricer::coupon_rate_and_pv(&s_zero);
        let expected_conv = 0.03_f64.powi(2) * 0.25_f64.powi(2) * 2.0 * 5.0;
        assert!(
            (adj_fwd - expected_conv).abs() < 1e-13,
            "adj_fwd={adj_fwd} expected={expected_conv}"
        );

        // Payment delay (T_p > T_f) reduces CMS convexity adjustment by -Delta t (for a = 0).
        let mut s_delayed = s_zero;
        s_delayed.payment_time = 3.0; // dt = 1.0 -> factor = 5.0 - 1.0 = 4.0
        let (adj_delayed, _) = LognormalCmsSpreadPricer::coupon_rate_and_pv(&s_delayed);
        let expected_delayed = 0.03_f64.powi(2) * 0.25_f64.powi(2) * 2.0 * 4.0;
        assert!(
            (adj_delayed - expected_delayed).abs() < 1e-13,
            "adj_delayed={adj_delayed} expected={expected_delayed}"
        );
        assert!(adj_delayed < adj_fwd);

        // 2. Normal spread option parity & small-vol consistency with shifted-lognormal quadrature.
        let s = spec();
        let (fwd, _) = LognormalCmsSpreadPricer::coupon_rate_and_pv(&s);
        for k in [-0.01, 0.0, 0.01, fwd, 0.03] {
            let bc = LognormalCmsSpreadPricer::bachelier_spread_option_pv(&s, k, true);
            let bf = LognormalCmsSpreadPricer::bachelier_spread_option_pv(&s, k, false);
            assert!(
                (bc - bf - s.discount_df * s.accrual_factor * (fwd - k)).abs() < 1e-13,
                "normal parity failed at k={k}"
            );
        }
        let mut s_small = s;
        s_small.vol1 = 0.05;
        s_small.vol2 = 0.05;
        let (fwd_sm, _) = LognormalCmsSpreadPricer::coupon_rate_and_pv(&s_small);
        let logn_atm = LognormalCmsSpreadPricer::caplet_pv(&s_small, fwd_sm);
        let bach_atm = LognormalCmsSpreadPricer::bachelier_spread_option_pv(&s_small, fwd_sm, true);
        assert!(
            (logn_atm - bach_atm).abs() < 5e-3 * logn_atm,
            "small-vol ATM lognormal={logn_atm} vs bachelier={bach_atm}"
        );

        // 3. Negative gearing1 < 0 maps cleanly to shifted Black put (no NaN) and satisfies
        // exact sign-flip duality: caplet(-g1, -g2, -spread, -K) == floorlet(g1, g2, spread, K).
        let mut s_pos = spec();
        s_pos.shift1 = 0.02;
        s_pos.shift2 = 0.02;
        s_pos.spread = 0.005;
        s_pos.mean_reversion = 0.05;
        let mut s_neg = s_pos;
        s_neg.gearing1 = -s_pos.gearing1;
        s_neg.gearing2 = -s_pos.gearing2;
        s_neg.spread = -s_pos.spread;
        for k in [-0.01, 0.0, 0.015, 0.03] {
            let cap_neg = LognormalCmsSpreadPricer::caplet_pv(&s_neg, -k);
            let flr_pos = LognormalCmsSpreadPricer::floorlet_pv(&s_pos, k);
            assert!(cap_neg.is_finite() && cap_neg >= 0.0);
            assert!(
                (cap_neg - flr_pos).abs() < 1e-12,
                "k={k}: cap_neg={cap_neg} vs flr_pos={flr_pos}"
            );
        }
        // AD Dual/Dual2/TapeVar check for negative gearing1.
        let s_neg_d1 = CmsSpreadSpec {
            fixing_time: Dual::<1>::from_value(s_neg.fixing_time),
            payment_time: Dual::from_value(s_neg.payment_time),
            accrual_factor: Dual::from_value(s_neg.accrual_factor),
            discount_df: Dual::from_value(s_neg.discount_df),
            gearing1: Dual::from_value(s_neg.gearing1),
            gearing2: Dual::from_value(s_neg.gearing2),
            spread: Dual::from_value(s_neg.spread),
            swap_rate1: Dual::variable(s_neg.swap_rate1, 0),
            swap_rate2: Dual::from_value(s_neg.swap_rate2),
            vol1: Dual::from_value(s_neg.vol1),
            vol2: Dual::from_value(s_neg.vol2),
            rho: Dual::from_value(s_neg.rho),
            shift1: Dual::from_value(s_neg.shift1),
            shift2: Dual::from_value(s_neg.shift2),
            mean_reversion: Dual::from_value(s_neg.mean_reversion),
            annuity1: Dual::from_value(s_neg.annuity1),
            annuity2: Dual::from_value(s_neg.annuity2),
            swap_tenor1: s_neg.swap_tenor1,
            swap_tenor2: s_neg.swap_tenor2,
        };
        let ad_cap = LognormalCmsSpreadPricer::caplet_pv(&s_neg_d1, Dual::from_value(-0.015));
        let h = 1e-6;
        let mut s_up = s_neg;
        s_up.swap_rate1 += h;
        let mut s_dn = s_neg;
        s_dn.swap_rate1 -= h;
        let fd = (LognormalCmsSpreadPricer::caplet_pv(&s_up, -0.015)
            - LognormalCmsSpreadPricer::caplet_pv(&s_dn, -0.015))
            / (2.0 * h);
        assert!(ad_cap.all_lanes_finite());
        assert!(
            (ad_cap.d[0] - fd).abs() < 1e-7,
            "AD {} vs FD {fd}",
            ad_cap.d[0]
        );

        let guard = TapeScope::guard();
        let r1_tv = TapeScope::with_active(|t| t.input(s_neg.swap_rate1));
        let s_neg_tv = CmsSpreadSpec {
            fixing_time: TapeVar::from_f64(s_neg.fixing_time),
            payment_time: TapeVar::from_f64(s_neg.payment_time),
            accrual_factor: TapeVar::from_f64(s_neg.accrual_factor),
            discount_df: TapeVar::from_f64(s_neg.discount_df),
            gearing1: TapeVar::from_f64(s_neg.gearing1),
            gearing2: TapeVar::from_f64(s_neg.gearing2),
            spread: TapeVar::from_f64(s_neg.spread),
            swap_rate1: r1_tv,
            swap_rate2: TapeVar::from_f64(s_neg.swap_rate2),
            vol1: TapeVar::from_f64(s_neg.vol1),
            vol2: TapeVar::from_f64(s_neg.vol2),
            rho: TapeVar::from_f64(s_neg.rho),
            shift1: TapeVar::from_f64(s_neg.shift1),
            shift2: TapeVar::from_f64(s_neg.shift2),
            mean_reversion: TapeVar::from_f64(s_neg.mean_reversion),
            annuity1: TapeVar::from_f64(s_neg.annuity1),
            annuity2: TapeVar::from_f64(s_neg.annuity2),
            swap_tenor1: s_neg.swap_tenor1,
            swap_tenor2: s_neg.swap_tenor2,
        };
        let tv_cap = LognormalCmsSpreadPricer::caplet_pv(&s_neg_tv, TapeVar::from_f64(-0.015));
        let g = TapeScope::gradient_from(tv_cap).gradient(r1_tv);
        assert!((g - fd).abs() < 1e-7);
        let _ = guard.stop();

        let _d2_check = LognormalCmsSpreadPricer::caplet_pv(
            &CmsSpreadSpec {
                fixing_time: Dual2::<1>::from_value(s_neg.fixing_time),
                payment_time: Dual2::from_value(s_neg.payment_time),
                accrual_factor: Dual2::from_value(s_neg.accrual_factor),
                discount_df: Dual2::from_value(s_neg.discount_df),
                gearing1: Dual2::from_value(s_neg.gearing1),
                gearing2: Dual2::from_value(s_neg.gearing2),
                spread: Dual2::from_value(s_neg.spread),
                swap_rate1: Dual2::variable(s_neg.swap_rate1, 0),
                swap_rate2: Dual2::from_value(s_neg.swap_rate2),
                vol1: Dual2::from_value(s_neg.vol1),
                vol2: Dual2::from_value(s_neg.vol2),
                rho: Dual2::from_value(s_neg.rho),
                shift1: Dual2::from_value(s_neg.shift1),
                shift2: Dual2::from_value(s_neg.shift2),
                mean_reversion: Dual2::from_value(s_neg.mean_reversion),
                annuity1: Dual2::from_value(s_neg.annuity1),
                annuity2: Dual2::from_value(s_neg.annuity2),
                swap_tenor1: s_neg.swap_tenor1,
                swap_tenor2: s_neg.swap_tenor2,
            },
            Dual2::from_value(-0.015),
        );
        assert!(_d2_check.all_lanes_finite());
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
    fn lmm_positive_reset_and_small_displaced_increments_use_the_same_draws() {
        let rng = ql_mc::PhiloxRng::new(17);
        for (start, vol) in [(1e-14, 0.2), (1., 1e-20)] {
            let model = ForwardMarketModel {
                tenor_times: vec![start, start + 0.5],
                initial_forwards: vec![1e-20],
                initial_df_t0: 1.,
                displacements: vec![1.],
                volatilities: vec![vol],
                corr_decay: 0.,
                corr_floor: 0.,
                backward_looking_rfr: false,
            };
            let f = model.initial_forwards[0];
            let tau = model.tenor_times[1] - start;
            let sd = vol * start.sqrt();
            let expected = (0..16)
                .map(|p| {
                    let z = rng.normal4(p, 0)[0];
                    ((f + 1.) * (sd * z - 0.5 * sd * sd).exp_m1()).max(0.)
                        * tau
                        * model.discount_factor_0(1)
                })
                .sum::<f64>()
                / 16.;
            let price = model.price_caplet_mc(0, f, 16, 17);
            assert!(
                (price / expected - 1.).abs() < 1e-13,
                "{price} vs {expected}"
            );
        }
    }

    #[test]
    fn lmm_perfect_correlation_and_small_positive_deposit_factors() {
        let mut model = ForwardMarketModel {
            tenor_times: vec![1., 2., 3.],
            initial_forwards: vec![0.03, 0.04],
            initial_df_t0: 1.,
            displacements: vec![],
            volatilities: vec![0., 0.2],
            corr_decay: 0.,
            corr_floor: 0.,
            backward_looking_rfr: false,
        };
        let rng = ql_mc::PhiloxRng::new(17);
        let z = rng.normal4(0, 0)[0] + rng.normal4(0, 2)[0];
        let exact = 0.04 * (0.2 * z - 0.04).exp() * model.discount_factor_0(2);
        let p = model.price_caplet_mc(1, 0., 1, 17);
        assert!((p / exact - 1.).abs() < 1e-14, "{p} vs {exact}");
        // The last reset cancels out of the first payment under the terminal measure.
        model.volatilities[1] = 0.;
        model.initial_forwards[1] = -1. + 1e-9;
        let p = model.price_caplet_mc(0, 0., 1, 17);
        assert!((p - 0.03 / 1.03).abs() < 1e-15);
    }

    #[test]
    fn lmm_rfr_caplets_match_forward_and_in_arrears_variances() {
        let (forward, shift, vol, tau) = (0.03, 0.01, 0.25, 0.5);
        for start in [0.0, 1.0] {
            let mut model = ForwardMarketModel {
                tenor_times: vec![start, start + tau],
                initial_forwards: vec![forward],
                initial_df_t0: 0.99,
                displacements: vec![shift],
                volatilities: vec![vol],
                corr_decay: 0.1,
                corr_floor: 0.0,
                backward_looking_rfr: false,
            };
            let exact =
                price_lyashenko_mercurio_fmm_caplet_and_swaption(&LyashenkoMercurioFmmSpec {
                    notional: 1.0,
                    exercise_time_t0: start,
                    period_accruals: vec![tau],
                    forward_rates: vec![forward],
                    discount_factors: vec![model.discount_factor_0(1)],
                    fmm_volatilities: vec![vol],
                    displacement_shift: shift,
                    inter_period_correlation_decay: 0.1,
                    strike: forward,
                    is_payer_or_caplet: true,
                });
            for (in_arrears, expected) in [
                (false, exact.forward_looking_caplet_npv),
                (true, exact.backward_looking_rfr_caplet_npv),
            ] {
                model.backward_looking_rfr = in_arrears;
                let price = model.price_caplet_mc(0, forward, 32_768, 17);
                assert!(
                    (price - expected).abs() <= 0.04 * expected,
                    "{price} vs {expected}"
                );
            }
        }
    }

    #[test]
    fn lmm_rfr_accrual_step_retains_half_the_covariance_with_later_forwards() {
        let (f, g, vol, rho) = (0.02_f64, 0.03_f64, 0.25_f64, 0.5_f64);
        let model = ForwardMarketModel {
            tenor_times: vec![0.0, 1.0, 2.0],
            initial_forwards: vec![f, g],
            initial_df_t0: 1.0,
            displacements: vec![],
            volatilities: vec![vol; 2],
            corr_decay: -rho.ln(),
            corr_floor: 0.0,
            backward_looking_rfr: true,
        };
        // The first annual period has one linearly decaying and one full-volatility rate.
        let rng = ql_mc::PhiloxRng::new(17);
        let [z, _, bridge, _] = rng.normal4(0, 2);
        let zg = rho * z + (1.0 - rho * rho).sqrt() * rng.normal4(0, 3)[0];
        let g1 = g * (vol * zg - 0.5 * vol * vol).exp();
        let drift = -0.25 * rho * vol * vol * (g / (1.0 + g) + g1 / (1.0 + g1));
        let shock = vol * (0.5 * z + bridge / 12.0_f64.sqrt());
        let expected = f * (drift - vol * vol / 6.0 + shock).exp();
        // Taking a ratio cancels the later realized numeraire factor on this path.
        let first = model.price_caplet_mc(0, -1.0, 1, 17);
        let second = model.price_caplet_mc(1, -1.0, 1, 17);
        assert!((first / second - 1.0 - expected).abs() < 1e-14);
    }

    #[test]
    fn lmm_zero_volatility_preserves_displaced_rates_and_deltas() {
        type D = Dual<1>;
        for (rate, shift) in [
            (0.0, 0.0),
            (1e-10, 0.0),
            (-0.01, 0.01),
            (-0.005, 0.0),
            (0.025, 1e16),
        ] {
            let mut model = ForwardMarketModel {
                tenor_times: vec![0.5, 1.0],
                initial_forwards: vec![D::variable(rate, 0)],
                initial_df_t0: D::one(),
                displacements: vec![D::from_value(shift)],
                volatilities: vec![D::zero()],
                corr_decay: 0.1,
                corr_floor: 0.0,
                backward_looking_rfr: false,
            };
            let strike = rate - 0.01;
            let df = 1.0 / (1.0 + 0.5 * rate);
            for in_arrears in [false, true] {
                model.backward_looking_rfr = in_arrears;
                let pv = model.price_caplet_mc(0, D::from_value(strike), 1, 17);
                assert!((pv.val - 0.5 * (rate - strike) * df).abs() < 1e-16);
                assert!((pv.d[0] - 0.5 * (1.0 + 0.5 * strike) * df * df).abs() < 1e-15);
            }
            if rate + shift > 0.0 && shift == 0.0 {
                model.initial_forwards[0] = D::from_value(rate);
                model.volatilities[0] = D::variable(0.0, 0);
                model.backward_looking_rfr = false;
                let price = model.price_caplet_mc(0, D::from_value(strike), 1, 17);
                let z = ql_mc::PhiloxRng::new(17).normal4(0, 0)[0];
                let vega = 0.5 * df * rate * 0.5_f64.sqrt() * z;
                assert!((price.d[0] - vega).abs() < 1e-14 * vega.abs());
            }
        }
    }

    #[test]
    fn lmm_tarn_redeems_once_on_the_first_hit_and_honors_the_width() {
        let mut m = ForwardMarketModel {
            tenor_times: vec![0., 1., 2., 3.],
            initial_forwards: vec![0., 0.625, 0.],
            initial_df_t0: 1.,
            displacements: vec![],
            volatilities: vec![],
            corr_decay: 0.,
            corr_floor: 0.,
            backward_looking_rfr: false,
        };
        let mut spec = TarnSpec {
            notional: 1.,
            target_coupon: 0.25,
            fixed_rate: 0.375,
            gearing: 1.,
            coupon_floor: -1.,
            coupon_cap: 1.,
            smoothing_eps: 0.,
        };
        // At the first date the coupon either overshoots or meets the target.
        // A later negative coupon cannot reactivate the note.
        for first in [0., 0.125] {
            m.initial_forwards[0] = first;
            let pv = price_tarn_lmm(&m, &spec, 1, 17);
            assert!((pv - 0.25 / (1. + first)).abs() < 1e-15, "{pv}");
        }
        m.initial_forwards.fill(0.);
        spec.target_coupon = 1e-8;
        for width in [0., 1e-9] {
            spec.smoothing_eps = width;
            assert_eq!(price_tarn_lmm(&m, &spec, 1, 17), spec.target_coupon);
        }
        // A tiny prior loss leaves the target unmet after a half-unit
        // coupon. The final loss is still owed even if the balance rounds up.
        spec.fixed_rate = 0.;
        spec.target_coupon = 0.5;
        spec.smoothing_eps = 0.;
        m.initial_forwards = vec![2f64.powi(-60), -0.5, 0.25];
        assert!((price_tarn_lmm(&m, &spec, 1, 17) - 0.6).abs() < 1e-15);
        // Ten decimal coupons reach the target before the first loss.
        m.tenor_times = (0..=11).map(f64::from).collect();
        m.initial_forwards = vec![0.; 11];
        m.initial_forwards[10] = 0.2;
        spec.fixed_rate = 0.1;
        spec.target_coupon = 1.;
        assert!((price_tarn_lmm(&m, &spec, 1, 17) - 1.).abs() < 1e-15);
    }

    #[test]
    fn lmm_unsmoothed_range_includes_only_its_lower_endpoint() {
        let mut m = ForwardMarketModel {
            tenor_times: vec![0., 1.],
            initial_forwards: vec![0.],
            initial_df_t0: 1.,
            displacements: vec![],
            volatilities: vec![],
            corr_decay: 0.,
            corr_floor: 0.,
            backward_looking_rfr: false,
        };
        let mut spec = CallableRangeAccrualSpec {
            notional: 1.,
            coupon_rate: 1.,
            lower_bound: 0.,
            upper_bound: 1e-8,
            call_period_indices: vec![],
            smoothing_eps: 0.,
        };
        for (rate, width, earned) in [
            (0., 0., 1.),
            (1e-8, 0., 0.),
            (5e-9, 1e-9, 1.),
            (0., 1e-9, 0.5),
        ] {
            m.initial_forwards[0] = rate;
            spec.smoothing_eps = width;
            let pv = price_callable_range_accrual_lmm(&m, &spec, 1, 17);
            assert_eq!(pv, earned / (1. + rate));
        }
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
        assert_eq!(strip.caplet_vols[0], 1e-6);
        assert!(strip.ift_jacobian.iter().all(|row| row[0] == 0.));
        assert!(CalibratedCapletVolCurve::try_bootstrap_bachelier(&d, &f, &quotes).is_err());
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
    fn caplet_strip_preserves_short_expiries() {
        let c = DiscountCurve::new(Date::EPOCH, vec![1.], vec![1.]);
        let cap = IborCapFloor::from_schedule(1e6, 0., &[1e-6, 0.25], true);
        assert_eq!(cap.caplets[0].fixing_time, 1e-6);
        for vol in [0.01, 1e-14] {
            let atm = 1e6 * (0.25 - 1e-6) * vol * 1e-3 / std::f64::consts::TAU.sqrt();
            assert!((cap.price_bachelier(&c, &c, &[vol]) / atm - 1.).abs() < 1e-14);
            let strip =
                CalibratedCapletVolCurve::try_bootstrap_bachelier(&c, &c, &[(cap.clone(), vol)])
                    .unwrap();
            assert!((strip.caplet_vols[0] / vol - 1.).abs() < 1e-10);
        }
    }

    #[test]
    fn caplet_strip_rejects_unidentifiable_additions_and_overflowing_quote_risk() {
        let c = DiscountCurve::new(Date::EPOCH, vec![1.], vec![1.]);
        let first = (IborCapFloor::from_schedule(1e6, 0., &[0.5, 1.], true), 0.01);
        let mut next = IborCapFloor::from_schedule(1e6, 0., &[0.5, 1., 1.5], true);
        next.caplets[1].fixing_time = 0.;
        assert!(
            CalibratedCapletVolCurve::bootstrap_bachelier_typed(
                &c,
                &c,
                &[first.clone(), (next.clone(), 0.02)],
            )
            .is_err()
        );
        next.caplets[1].fixing_time = 1.;
        next.caplets[1].notional = 1e-306;
        assert!(
            CalibratedCapletVolCurve::bootstrap_bachelier_typed(&c, &c, &[first, (next, 0.01)],)
                .is_err()
        );
    }

    #[test]
    fn shifted_black_caplets_keep_tiny_prices_and_right_volatility_risk() {
        let unit = Dual::<1>::from_value(1.);
        let curve = DiscountCurve::new(Date::EPOCH, vec![1.], vec![unit]);
        for is_cap in [true, false] {
            let leg = IborCapFloor::from_schedule(1e6, 0., &[0.5, 1.], is_cap);
            for sigma in [0., 1e-14, 0.2] {
                let price =
                    leg.price_shifted_black76(&curve, &curve, &[Dual::variable(sigma, 0)], 1.);
                let h = 0.5 * sigma * 0.5_f64.sqrt();
                let expected = 5e5
                    * if sigma < 1e-12 {
                        2. * h * 0_f64.norm_pdf()
                    } else {
                        2. * h.norm_cdf() - 1.
                    };
                assert!((price.val - expected).abs() <= 1e-13 * expected);
                assert!((price.d[0] - 5e5 * 0.5_f64.sqrt() * h.norm_pdf()).abs() < 1e-8);
            }
        }
    }

    #[test]
    fn caplet_strip_recovers_a_premium_below_one_ulp_of_the_prefix() {
        let c = DiscountCurve::new(Date::EPOCH, vec![1.], vec![1.]);
        for strike in [0., -0.06] {
            let first = IborCapFloor::from_schedule(1e6, strike, &[0.5, 1.], true);
            let mut next = IborCapFloor::from_schedule(1e6, strike, &[0.5, 1., 1.5], true);
            next.caplets[1].notional = 1e-12;
            next.caplets[1].strike = 0.;
            let quotes = [(first, 0.01), (next, 0.01)];
            let strip = CalibratedCapletVolCurve::try_bootstrap_bachelier(&c, &c, &quotes).unwrap();
            assert!(strip.caplet_vols.iter().all(|v| (v - 0.01).abs() < 1e-12));
        }
    }

    #[test]
    fn caplet_strip_respects_small_accruals_and_nearly_equal_term_quotes() {
        let c = DiscountCurve::new(Date::EPOCH, vec![1.], vec![1.]);
        let fit = |quotes: &[_]| CalibratedCapletVolCurve::try_bootstrap_bachelier(&c, &c, quotes);
        let short = IborCapFloor::from_schedule(1., 0., &[1., 1_f64.next_up()], true);
        assert_eq!(short.caplets[0].accrual, f64::EPSILON);
        let pv = short.price_bachelier(&c, &c, &[1.]);
        assert_eq!(pv, f64::EPSILON * 0_f64.norm_pdf());
        let disc = DiscountCurve::new(Date::EPOCH, vec![1.], vec![(-600_f64).exp()]);
        let mut tiny = IborCapFloor::from_schedule(1e300, 0., &[0.5, 1.], true);
        tiny.caplets[0].accrual = 1e-200;
        let expected = 1e100 * 0.01 * (-600_f64).exp() * 0.5_f64.sqrt() * 0_f64.norm_pdf();
        let pv = tiny.price_bachelier(&disc, &c, &[0.01]);
        assert!((pv / expected - 1.).abs() < 5e-14);
        let fit_tiny =
            CalibratedCapletVolCurve::try_bootstrap_bachelier(&disc, &c, &[(tiny, 0.01)]).unwrap();
        assert_eq!(fit_tiny.caplet_vols, [0.01]);
        for vol in [1.3e-12, 2e-12, 1e-10, 0.01] {
            let first = IborCapFloor::from_schedule(1., vol, &[1., 2.], true);
            let fit = fit(&[(first, vol)]).unwrap();
            assert_eq!(fit.caplet_vols, [vol]);
            assert_eq!(fit.ift_jacobian, [[1.]]);
        }
        let q = 0.01_f64;
        for weight in [1e15, 1e300] {
            let first = IborCapFloor::from_schedule(weight, 0., &[1., 2.], false);
            let mut last = IborCapFloor::from_schedule(weight, 0., &[1., 2., 3.], false);
            last.caplets[1].notional = 1.;
            for r in [q.next_down(), q.next_up(), 0.01001] {
                let result = fit(&[(first.clone(), q), (last.clone(), r)]);
                // ATM normal prices are linear in volatility with slope Nδ√T φ(0).
                let ratio = weight / 2_f64.sqrt();
                let expected = r + ratio * (r - q);
                if expected < 0. {
                    assert!(result.is_err());
                } else {
                    let result = result.unwrap();
                    assert!((result.caplet_vols[1] / expected - 1.).abs() < 5e-14);
                    assert!((result.ift_jacobian[1][0] / ratio + 1.).abs() < 5e-15);
                    assert!((result.ift_jacobian[1][1] / (1. + ratio) - 1.).abs() < 5e-15);
                }
            }
        }
    }

    #[test]
    fn nested_floor_strip_has_only_adjacent_quote_risk() {
        let (d, f) = curve();
        let times = [0.25, 0.5, 1., 1.5, 2.];
        let mut quotes: Vec<_> = [0.01, 0.0105, 0.011, 0.012]
            .into_iter()
            .enumerate()
            .map(|(i, vol)| {
                (
                    IborCapFloor::from_schedule(1e6, 0.02, &times[..i + 2], false),
                    vol,
                )
            })
            .collect();
        let fit = |quotes: &[_]| {
            CalibratedCapletVolCurve::try_bootstrap_bachelier(&d, &f, quotes).unwrap()
        };
        let strip = fit(&quotes);
        for (i, (floor, quote)) in quotes.iter().enumerate() {
            let pv = floor.price_bachelier(&d, &f, &strip.caplet_vols);
            let target = floor.price_bachelier(&d, &f, &[*quote; 4]);
            assert!((pv - target).abs() < 1e-9 * target);
            assert!(
                strip.ift_jacobian[i][..i.saturating_sub(1)]
                    .iter()
                    .all(|&x| x == 0.)
            );
        }
        let h = 1e-7;
        for j in 0..quotes.len() {
            let flat = quotes[j].1;
            quotes[j].1 = flat + h;
            let up = fit(&quotes);
            quotes[j].1 = flat - h;
            let down = fit(&quotes);
            quotes[j].1 = flat;
            for i in 0..quotes.len() {
                let fd = (up.caplet_vols[i] - down.caplet_vols[i]) / (2. * h);
                assert!((strip.ift_jacobian[i][j] - fd).abs() < 1e-6);
            }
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
            let tree = HullWhiteBermudanTreeEngine { steps: 60 };
            let fd = Fd1dHullWhiteBermudanEngine {
                time_steps: 60,
                state_points: 101,
            };
            let prices = |s| {
                [
                    tree.price_single_curve(&model, &curve, s),
                    fd.price_single_curve(&model, &curve, s),
                ]
            };
            let long = prices(&s);
            assert!(long.iter().all(|v| v.is_finite() && *v > 0.));
            let short = BermudanSwaption {
                notional: -1.,
                ..s.clone()
            };
            assert_eq!(long, prices(&short).map(|p| -p));
        }
    }

    #[test]
    fn bermudan_immediate_and_tiny_exercise_keep_the_underlying_swap() {
        let curve = FlatForwardCurve::new(Date(0), 0.02);
        let model = HullWhite1F {
            a: 0.05,
            sigma: 0.01,
        };
        let tree = HullWhiteBermudanTreeEngine { steps: 6 };
        let fd = Fd1dHullWhiteBermudanEngine {
            time_steps: 6,
            state_points: 51,
        };
        for expiry in [0., 1e-14] {
            let s = BermudanSwaption {
                notional: 100.,
                strike: 0.,
                exercise_times: vec![expiry],
                swap_times: vec![expiry, 1.],
                is_payer: true,
                settlement: SwaptionSettlement::Physical,
            };
            let expected = 100. * ((-0.02_f64 * expiry).exp() - (-0.02_f64).exp());
            for value in [
                tree.price_single_curve(&model, &curve, &s),
                fd.price_single_curve(&model, &curve, &s),
            ] {
                assert!(
                    (value - expected).abs() < 1e-11,
                    "{expiry}: {value} vs {expected}"
                );
            }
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
    use ql_ad::{Dual, Dual2, Real};
    use ql_curves::FlatForwardCurve;
    use ql_rates::*;
    use ql_time::Date;

    #[test]
    fn gaussian_caplets_keep_tiny_diffusions_zero_vol_vega_and_negative_strikes() {
        let c = Dual::<1>::from_value;
        let curve = FlatForwardCurve::new(Date::EPOCH, c(0.));
        let dt = 0.25_f64;
        let unit = (dt.powi(3) / 3.).sqrt() / std::f64::consts::TAU.sqrt();
        for sigma in [0., 1e-16, 1e-200] {
            for cap in [true, false] {
                let pv = hw1f_rfr_caplet_price(
                    &curve,
                    c(0.),
                    Dual::variable(sigma, 0),
                    0.,
                    dt,
                    c(0.),
                    c(1.),
                    cap,
                    RfrRateType::BackwardLooking,
                );
                assert!((pv.val - unit * sigma).abs() <= 1e-14 * unit * sigma);
                assert!((pv.d[0] - unit).abs() < 2e-15);
            }
        }
        let price = |strike: f64, cap| {
            hw1f_rfr_caplet_price(
                &curve,
                c(0.1),
                c(0.01),
                0.,
                dt,
                c(strike),
                c(1.),
                cap,
                RfrRateType::BackwardLooking,
            )
            .val
        };
        // A nonpositive gross strike is always exercised. Tiny additive strikes
        // also survive conversion to the corresponding gross compounded return.
        assert_eq!(price(-5., true), 1.25);
        assert_eq!(price(-5., false), 0.);
        let deterministic = hw1f_rfr_caplet_price(
            &curve,
            c(0.),
            c(0.),
            0.,
            dt,
            c(-1e-18),
            c(1e18),
            true,
            RfrRateType::ForwardLooking,
        );
        assert_eq!(deterministic.val, 0.25);
    }

    #[test]
    fn compounded_sofr_keeps_sub_ulp_covariance_on_a_flat_zero_curve() {
        let c = Dual2::<1>::from_value;
        let curve = FlatForwardCurve::new(Date::EPOCH, c(0.));
        let sigma = Dual2::variable(1e-10, 0);
        let price = hw1f_sofr_futures_rate_3m(&curve, c(0.), sigma, 0., 0.25);
        let coefficient = 0.25_f64.powi(2) / 3.;
        assert!((price.val / 1e-20 - coefficient).abs() < 1e-16);
        assert!((price.d1[0] / 1e-10 - 2. * coefficient).abs() < 1e-16);
        assert!((price.d2[0][0] - 2. * coefficient).abs() < 1e-16);
    }

    #[test]
    fn time_basis_reprices_in_any_cash_units_and_telescopes_discounted_forwards() {
        let discount = FlatForwardCurve::new(Date::EPOCH, 0.03);
        let short = FlatForwardCurve::new(Date::EPOCH, -0.01);
        let long = FlatForwardCurve::new(Date::EPOCH, 0.04);
        let mut spec = TenorBasisSwapSpec {
            notional: 1.,
            short_leg_times: vec![0.25, 0.5, 0.75, 1.],
            long_leg_times: vec![0.5, 1.],
            short_leg_basis_spread: 0.,
            pay_short_leg: true,
        };
        let r = price_tenor_basis_swap(&spec, &discount, &short, &long);
        spec.short_leg_basis_spread = r.fair_short_basis_spread;
        for n in [1., 1e-17] {
            spec.notional = n;
            let fit = price_tenor_basis_swap(&spec, &discount, &short, &long);
            assert!((fit.fair_short_basis_spread - r.fair_short_basis_spread).abs() < 2e-16);
            assert!(fit.npv.abs() < 2e-16 * n);
        }
        spec.notional = 1.;
        spec.short_leg_times = vec![5e-9];
        spec.long_leg_times = vec![5e-9];
        let tiny = price_tenor_basis_swap(&spec, &discount, &discount, &discount);
        assert!((tiny.long_leg_pv - 1.5e-10).abs() < 1e-16);
        spec.short_leg_times = vec![40., 80.];
        spec.long_leg_times = vec![80.];
        let high = FlatForwardCurve::new(Date::EPOCH, 0.4);
        let longdated = price_tenor_basis_swap(&spec, &high, &high, &high);
        assert!((longdated.long_leg_pv - (1. - (-32_f64).exp())).abs() < 3e-16);
        assert!(longdated.fair_short_basis_spread.abs() < 1e-10);
    }

    #[test]
    fn fmm_rebonato_is_invariant_to_positive_discount_scaling() {
        let calc = |df| {
            price_lyashenko_mercurio_fmm_caplet_and_swaption(&LyashenkoMercurioFmmSpec {
                notional: 1. / df,
                exercise_time_t0: 1.,
                period_accruals: vec![0.5; 2],
                forward_rates: vec![-0.005; 2],
                discount_factors: vec![df; 2],
                fmm_volatilities: vec![0.2; 2],
                displacement_shift: 0.03,
                inter_period_correlation_decay: 0.,
                strike: -0.005,
                is_payer_or_caplet: true,
            })
        };
        let r = calc(1.);
        for df in [1., 2_f64.powi(-64)] {
            let fit = calc(df);
            assert_eq!(fit.fmm_par_swap_rate, -0.005);
            assert!((fit.fmm_swaption_effective_black_vol - 0.2).abs() < 1e-15);
            assert_eq!(fit.fmm_rfr_swaption_npv, r.fmm_rfr_swaption_npv);
        }
    }

    #[test]
    fn fmm_preserves_small_shifted_convexity_and_fixed_sabr_limits() {
        let report = price_lyashenko_mercurio_fmm_caplet_and_swaption(&LyashenkoMercurioFmmSpec {
            notional: 1.0,
            exercise_time_t0: 0.5,
            period_accruals: vec![0.25],
            forward_rates: vec![0.0],
            discount_factors: vec![1.0],
            fmm_volatilities: vec![1e-10],
            displacement_shift: 1.0,
            inter_period_correlation_decay: 0.1,
            strike: 0.0,
            is_payer_or_caplet: true,
        });
        assert!((report.in_arrears_convexity_adjusted_forward / 1e-20 - 0.125).abs() < 1e-15);
        let smile = evaluate_turfus_willems_rfr_in_arrears_caplet_smile(
            &TurfusWillemsRfrInArrearsSmileSpec {
                accrual_start_t1: -0.25,
                accrual_end_t2: 0.0,
                forward_rfr_rate: 0.04,
                strike_rate: 0.04,
                discount_factor_t2: 1.,
                sabr_alpha: 0.2,
                sabr_beta: 1.,
                sabr_rho: 0.,
                sabr_nu: 0.4,
                hull_white_mean_reversion: 0.03,
                notional: 1e6,
            },
        );
        assert_eq!(smile.willems_effective_maturity, 0.0);
        assert_eq!(smile.in_arrears_caplet_pv, 0.0);
    }

    #[test]
    fn fmm_caplet_integrates_only_the_remaining_accrual_variance() {
        let mut spec = LyashenkoMercurioFmmSpec {
            notional: 1.0,
            exercise_time_t0: -0.125,
            period_accruals: vec![0.25],
            forward_rates: vec![0.04],
            discount_factors: vec![0.99],
            fmm_volatilities: vec![0.25],
            displacement_shift: 0.01,
            inter_period_correlation_decay: 0.1,
            strike: 0.04,
            is_payer_or_caplet: true,
        };
        // Integrate ((0.125-t)/0.25)^2 over the remaining 1/8 year.
        let price = price_lyashenko_mercurio_fmm_caplet_and_swaption(&spec);
        let expected = 0.25 * ql_vol::black76_price(0.05, 0.05, 0.25, 1. / 96., 0.99, true);
        assert!((price.backward_looking_rfr_caplet_npv - expected).abs() < 1e-16);
        assert_eq!(price.forward_looking_caplet_npv, 0.0);
        spec.exercise_time_t0 = -0.25;
        let fixed = price_lyashenko_mercurio_fmm_caplet_and_swaption(&spec);
        assert_eq!(fixed.backward_looking_rfr_caplet_npv, 0.0);
    }

    #[test]
    fn fmm_and_willems_retain_the_atm_right_vega_at_zero_volatility() {
        let c = Dual::<1>::from_value;
        let vol = Dual::variable(0.0, 0);
        let fmm = price_lyashenko_mercurio_fmm_caplet_and_swaption(&LyashenkoMercurioFmmSpec {
            notional: c(1.0),
            exercise_time_t0: c(1.0),
            period_accruals: vec![c(0.25)],
            forward_rates: vec![c(0.04)],
            discount_factors: vec![c(0.99)],
            fmm_volatilities: vec![vol],
            displacement_shift: c(0.0),
            inter_period_correlation_decay: c(0.1),
            strike: c(0.04),
            is_payer_or_caplet: true,
        });
        let spec = RfrCapletSpec {
            notional: c(1.0),
            forward_rate: c(0.04),
            strike: c(0.04),
            tau_0: c(1.0),
            tau_1: c(1.25),
            accrual_fraction: c(0.25),
            discount_tau_1: c(0.99),
            is_caplet: true,
            rate_type: RfrRateType::BackwardLooking,
        };
        let sabr = willems_backward_sabr_caplet_price(&spec, vol, c(1.), c(0.), c(0.), c(1.));
        let vega = 0.04 * 0.25 * 0.99 / std::f64::consts::TAU.sqrt();
        for p in [fmm.forward_looking_caplet_npv, fmm.fmm_rfr_swaption_npv] {
            assert!((p.d[0] - vega).abs() < 1e-15, "{p:?}");
        }
        for p in [sabr, fmm.backward_looking_rfr_caplet_npv] {
            assert!(
                (p.d[0] - vega * (1.0 + 0.25_f64 / 3.).sqrt()).abs() < 1e-15,
                "{p:?}"
            );
        }
    }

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
    fn willems_in_accrual_smile_matches_hagan_wings_and_fixed_forward() {
        // Willems (2020), Theorem 4.1 and Appendix B. Strike derivatives from
        // central differences of the published formula at 80-digit precision.
        let c = Dual2::<1>::from_value;
        let vol = willems_backward_sabr_implied_vol(
            c(0.04),
            Dual2::variable(0.01, 0),
            c(-0.15),
            c(0.10),
            c(0.07),
            c(0.5),
            c(-0.35),
            c(0.45),
            c(1.0),
        );
        assert!((vol.val - 0.22844706752577756).abs() < 1e-14, "{vol:?}");
        assert!((vol.d1[0] + 10.468230496541944).abs() < 1e-11);
        assert!((vol.d2[0][0] - 973.1475274726349).abs() < 1e-9);

        let smile = TurfusWillemsRfrInArrearsSmileSpec {
            accrual_start_t1: -0.15,
            accrual_end_t2: 0.10,
            forward_rfr_rate: 0.04,
            strike_rate: 0.01,
            discount_factor_t2: 0.99,
            sabr_alpha: 0.07,
            sabr_beta: 0.5,
            sabr_rho: -0.35,
            sabr_nu: 0.45,
            hull_white_mean_reversion: 0.0,
            notional: 1_000_000.0,
        };
        let report = evaluate_turfus_willems_rfr_in_arrears_caplet_smile(&smile);
        assert!((report.in_arrears_implied_vol - vol.val).abs() < 1e-14);
        assert!((report.willems_effective_maturity - 0.1 * 0.4_f64.powi(2) / 3.).abs() < 1e-15);
        let atm = TurfusWillemsRfrInArrearsSmileSpec {
            strike_rate: 0.04,
            ..smile
        };
        let report = evaluate_turfus_willems_rfr_in_arrears_caplet_smile(&atm);
        assert_eq!(report.forward_looking_caplet_pv, 0.0);
        assert!(report.in_arrears_caplet_pv > 0.0);
        let deterministic = evaluate_turfus_willems_rfr_in_arrears_caplet_smile(
            &TurfusWillemsRfrInArrearsSmileSpec {
                sabr_alpha: 0.0,
                ..atm
            },
        );
        assert_eq!(deterministic.in_arrears_caplet_pv, 0.0);
    }

    #[test]
    fn rfr_decay_and_option_values_keep_small_positive_variance() {
        let backward = RfrRateType::BackwardLooking;
        for dt in [0.25, 2.0] {
            let t = rfr_effective_variance_time(0.5, 0.5 + dt, 100_000.0, backward);
            assert!((t - (0.5 + dt / 200_001.0)).abs() < 1e-15, "{t}");
        }
        let spec = RfrCapletSpec {
            notional: 1.0,
            forward_rate: 0.04,
            strike: 0.04,
            tau_0: 0.75,
            tau_1: 1.5,
            accrual_fraction: 0.75,
            discount_tau_1: 0.99,
            is_caplet: true,
            rate_type: backward,
        };
        let normal = price_rfr_caplet_bachelier(&spec, 1e-16, 1.0);
        assert!((normal / 1e-16 - 0.75 * 0.99 / std::f64::consts::TAU.sqrt()).abs() < 1e-15);
        for rate_type in [backward, RfrRateType::ForwardLooking] {
            let spec = RfrCapletSpec { rate_type, ..spec };
            let strikes = [0.0, 0.035, 0.05];
            let strip =
                willems_backward_sabr_caplet_strip(&spec, &strikes, 0.07, 0.5, -0.35, 0.45, 1.);
            assert!((strip[0] - 0.75 * 0.99 * 0.04).abs() < 1e-15);
            for (&strike, &value) in strikes.iter().zip(&strip) {
                let direct = willems_backward_sabr_caplet_price(
                    &RfrCapletSpec { strike, ..spec },
                    0.07,
                    0.5,
                    -0.35,
                    0.45,
                    1.,
                );
                assert_eq!(value, direct);
            }
        }
    }

    #[test]
    fn cirpp_deterministic_convexity_is_zero_and_positive_moments_can_explode() {
        let curve = FlatForwardCurve::new(Date::EPOCH, 0.03);
        let spec = CirppSofrFuturesSpec {
            start_time: 30.,
            end_time: 30.25,
            x0: 0.02,
            b_drift: 0.005,
            beta_mean_reversion: 0.25,
            sigma: 0.,
        };
        let zero = price_cirpp_sofr_futures(&spec, &curve);
        assert_eq!(zero.convexity_adjustment_1m, 0.);
        assert_eq!(zero.convexity_adjustment_3m, 0.);
        assert_eq!(zero.futures_rate_3m_compounded, zero.ois_forward_rate);
        // The positive Riccati flow has crossed its first pole by year four.
        let exploded = price_cirpp_sofr_futures(
            &CirppSofrFuturesSpec {
                start_time: 0.,
                end_time: 4.,
                sigma: 1.,
                ..spec
            },
            &curve,
        );
        assert!(!exploded.futures_rate_3m_compounded.is_finite());
        assert!(exploded.futures_rate_1m_arithmetic.is_finite());
    }

    #[test]
    fn cirpp_sofr_futures_preserve_shift_and_volatility_jets() {
        // Independent Riccati power-series integration of B' = v - beta B
        // + sigma^2 B^2/2, A' = b B (Fontana, 2023, sections 5–6).
        let c = Dual2::<1>::from_value;
        let curve = FlatForwardCurve::new(Date::EPOCH, c(0.03));
        for (sigma, shift, f1, f3, delta, gamma) in [
            (
                0.,
                0.0025,
                0.03,
                0.030112781778135755,
                0.,
                0.009305210123002398,
            ),
            (
                1e-8,
                0.0025,
                0.03,
                0.030112781778135755,
                9.305210123002398e-11,
                0.009305210123002398,
            ),
            (
                0.25 / 2_f64.sqrt(),
                0.0025262988746117604,
                0.030105195498447042,
                0.030257836188840582,
                0.001637281085248595,
                0.009175796054244843,
            ),
            (
                0.5,
                0.002704685684994672,
                0.03081874273997869,
                0.031254933018423366,
                0.004487868270105815,
                0.008355382610341711,
            ),
        ] {
            let v = price_cirpp_sofr_futures(
                &CirppSofrFuturesSpec {
                    start_time: 0.5,
                    end_time: 0.75,
                    x0: c(0.02),
                    b_drift: c(0.005),
                    beta_mean_reversion: c(0.25),
                    sigma: Dual2::variable(sigma, 0),
                },
                &curve,
            );
            assert!(
                (v.shift_integral_l.val - shift).abs() < 2e-15,
                "{sigma}: {v:?}"
            );
            assert!((v.futures_rate_1m_arithmetic.val - f1).abs() < 5e-15);
            let price = v.futures_rate_3m_compounded;
            assert!((price.val - f3).abs() < 5e-15);
            assert!((price.d1[0] - delta).abs() < 1e-13, "{sigma}: {price:?}");
            assert!((price.d2[0][0] - gamma).abs() < 1e-12, "{sigma}: {price:?}");
        }
    }

    #[test]
    fn turfus_willems_rfr_in_arrears_smile_matches_willems_shrinkage_skew_and_ad() {
        use ql_ad::{Dual, Dual2, Real, TapeScope, TapeVar};

        // 1. Exact Willems (2020) vol-of-vol shrinkage at t1 = 0, rho = 0: nu_hat = sqrt(3/7) * nu.
        let nu = 0.50;
        let spec0 = TurfusWillemsRfrInArrearsSmileSpec {
            accrual_start_t1: 0.0,
            accrual_end_t2: 0.25,
            forward_rfr_rate: 0.04,
            strike_rate: 0.04,
            discount_factor_t2: 0.99,
            sabr_alpha: 0.05,
            sabr_beta: 1.0,
            sabr_rho: 0.0,
            sabr_nu: nu,
            hull_white_mean_reversion: 0.0,
            notional: 1_000_000.0,
        };
        let rep0 = evaluate_turfus_willems_rfr_in_arrears_caplet_smile(&spec0);
        let expected_nu_hat = (3.0_f64 / 7.0).sqrt() * nu;
        assert!(
            (rep0.willems_effective_vol_of_vol - expected_nu_hat).abs() < 1e-13,
            "nu_hat={} expected={expected_nu_hat}",
            rep0.willems_effective_vol_of_vol
        );
        assert!(rep0.willems_effective_vol_of_vol < nu);

        // 2. At kappa = 0 and ATM, matches willems_backward_sabr_implied_vol identically;
        // ATM skew includes both Willems rho_hat/nu_hat shrinkage and CEV backbone.
        let spec_cev = TurfusWillemsRfrInArrearsSmileSpec {
            accrual_start_t1: 0.5,
            accrual_end_t2: 1.0,
            forward_rfr_rate: 0.04,
            strike_rate: 0.04,
            discount_factor_t2: 0.96,
            sabr_alpha: 0.04,
            sabr_beta: 0.5,
            sabr_rho: -0.35,
            sabr_nu: 0.45,
            hull_white_mean_reversion: 0.0,
            notional: 1_000_000.0,
        };
        let rep_cev = evaluate_turfus_willems_rfr_in_arrears_caplet_smile(&spec_cev);
        let ref_vol =
            willems_backward_sabr_implied_vol(0.04, 0.04, 0.5, 1.0, 0.04, 0.5, -0.35, 0.45, 1.0);
        assert!(
            (rep_cev.in_arrears_implied_vol - ref_vol).abs() < 1e-12,
            "in_vol={} ref_vol={ref_vol}",
            rep_cev.in_arrears_implied_vol
        );
        // Verify CEV backbone contribution: with rho = 0, beta = 0.5, atm_skew is strictly negative
        // and matches finite-difference d(sigma)/dK at small expiry.
        let spec_backbone = TurfusWillemsRfrInArrearsSmileSpec {
            accrual_start_t1: 0.0,
            accrual_end_t2: 0.01,
            sabr_rho: -0.3,
            ..spec_cev
        };
        let rep_bb = evaluate_turfus_willems_rfr_in_arrears_caplet_smile(&spec_backbone);
        let hk = 1e-6;
        let v_up = evaluate_turfus_willems_rfr_in_arrears_caplet_smile(
            &TurfusWillemsRfrInArrearsSmileSpec {
                strike_rate: spec_backbone.strike_rate + hk,
                ..spec_backbone
            },
        )
        .in_arrears_implied_vol;
        let v_dn = evaluate_turfus_willems_rfr_in_arrears_caplet_smile(
            &TurfusWillemsRfrInArrearsSmileSpec {
                strike_rate: spec_backbone.strike_rate - hk,
                ..spec_backbone
            },
        )
        .in_arrears_implied_vol;
        let fd_skew = (v_up - v_dn) / (2.0 * hk);
        assert!(
            (rep_bb.in_arrears_atm_skew - fd_skew).abs() < 2e-3 * fd_skew.abs().max(1.0),
            "atm_skew={} vs fd_skew={fd_skew}",
            rep_bb.in_arrears_atm_skew
        );

        // 3. Dual / Dual2 / TapeVar AD parity wrt sabr_nu and forward_rfr_rate.
        let base = TurfusWillemsRfrInArrearsSmileSpec {
            accrual_start_t1: 0.25,
            accrual_end_t2: 0.75,
            forward_rfr_rate: 0.035,
            strike_rate: 0.03,
            discount_factor_t2: 0.97,
            sabr_alpha: 0.035,
            sabr_beta: 0.5,
            sabr_rho: -0.25,
            sabr_nu: 0.40,
            hull_white_mean_reversion: 0.08,
            notional: 1_000_000.0,
        };
        let rep_d2 = evaluate_turfus_willems_rfr_in_arrears_caplet_smile(
            &TurfusWillemsRfrInArrearsSmileSpec {
                accrual_start_t1: Dual2::<2>::from_value(base.accrual_start_t1),
                accrual_end_t2: Dual2::from_value(base.accrual_end_t2),
                forward_rfr_rate: Dual2::variable(base.forward_rfr_rate, 0),
                strike_rate: Dual2::from_value(base.strike_rate),
                discount_factor_t2: Dual2::from_value(base.discount_factor_t2),
                sabr_alpha: Dual2::from_value(base.sabr_alpha),
                sabr_beta: Dual2::from_value(base.sabr_beta),
                sabr_rho: Dual2::from_value(base.sabr_rho),
                sabr_nu: Dual2::variable(base.sabr_nu, 1),
                hull_white_mean_reversion: Dual2::from_value(base.hull_white_mean_reversion),
                notional: Dual2::from_value(base.notional),
            },
        );
        let hf = 1e-6;
        let hn = 1e-5;
        let pv_f_up = evaluate_turfus_willems_rfr_in_arrears_caplet_smile(
            &TurfusWillemsRfrInArrearsSmileSpec {
                forward_rfr_rate: base.forward_rfr_rate + hf,
                ..base
            },
        )
        .in_arrears_caplet_pv;
        let pv_f_dn = evaluate_turfus_willems_rfr_in_arrears_caplet_smile(
            &TurfusWillemsRfrInArrearsSmileSpec {
                forward_rfr_rate: base.forward_rfr_rate - hf,
                ..base
            },
        )
        .in_arrears_caplet_pv;
        let pv_n_up = evaluate_turfus_willems_rfr_in_arrears_caplet_smile(
            &TurfusWillemsRfrInArrearsSmileSpec {
                sabr_nu: base.sabr_nu + hn,
                ..base
            },
        )
        .in_arrears_caplet_pv;
        let pv_n_dn = evaluate_turfus_willems_rfr_in_arrears_caplet_smile(
            &TurfusWillemsRfrInArrearsSmileSpec {
                sabr_nu: base.sabr_nu - hn,
                ..base
            },
        )
        .in_arrears_caplet_pv;
        let fd_f = (pv_f_up - pv_f_dn) / (2.0 * hf);
        let fd_n = (pv_n_up - pv_n_dn) / (2.0 * hn);
        assert!(
            (rep_d2.in_arrears_caplet_pv.d1[0] - fd_f).abs() < 1e-4 * fd_f.abs().max(1.0),
            "dPV/dF ad={} fd={fd_f}",
            rep_d2.in_arrears_caplet_pv.d1[0]
        );
        assert!(
            (rep_d2.in_arrears_caplet_pv.d1[1] - fd_n).abs() < 1e-4 * fd_n.abs().max(1.0),
            "dPV/dnu ad={} fd={fd_n}",
            rep_d2.in_arrears_caplet_pv.d1[1]
        );
        assert!(rep_d2.in_arrears_caplet_pv.all_lanes_finite());

        let rep_d1 = evaluate_turfus_willems_rfr_in_arrears_caplet_smile(
            &TurfusWillemsRfrInArrearsSmileSpec {
                accrual_start_t1: Dual::<1>::from_value(base.accrual_start_t1),
                accrual_end_t2: Dual::from_value(base.accrual_end_t2),
                forward_rfr_rate: Dual::variable(base.forward_rfr_rate, 0),
                strike_rate: Dual::from_value(base.strike_rate),
                discount_factor_t2: Dual::from_value(base.discount_factor_t2),
                sabr_alpha: Dual::from_value(base.sabr_alpha),
                sabr_beta: Dual::from_value(base.sabr_beta),
                sabr_rho: Dual::from_value(base.sabr_rho),
                sabr_nu: Dual::from_value(base.sabr_nu),
                hull_white_mean_reversion: Dual::from_value(base.hull_white_mean_reversion),
                notional: Dual::from_value(base.notional),
            },
        );
        assert!(
            (rep_d1.in_arrears_caplet_pv.d[0] - rep_d2.in_arrears_caplet_pv.d1[0]).abs() < 1e-9
        );

        let guard = TapeScope::guard();
        let [f_tv, n_tv] =
            TapeScope::with_active(|t| [t.input(base.forward_rfr_rate), t.input(base.sabr_nu)]);
        let rep_tv = evaluate_turfus_willems_rfr_in_arrears_caplet_smile(
            &TurfusWillemsRfrInArrearsSmileSpec {
                accrual_start_t1: TapeVar::from_f64(base.accrual_start_t1),
                accrual_end_t2: TapeVar::from_f64(base.accrual_end_t2),
                forward_rfr_rate: f_tv,
                strike_rate: TapeVar::from_f64(base.strike_rate),
                discount_factor_t2: TapeVar::from_f64(base.discount_factor_t2),
                sabr_alpha: TapeVar::from_f64(base.sabr_alpha),
                sabr_beta: TapeVar::from_f64(base.sabr_beta),
                sabr_rho: TapeVar::from_f64(base.sabr_rho),
                sabr_nu: n_tv,
                hull_white_mean_reversion: TapeVar::from_f64(base.hull_white_mean_reversion),
                notional: TapeVar::from_f64(base.notional),
            },
        );
        let grad = TapeScope::gradient_from(rep_tv.in_arrears_caplet_pv);
        assert!((grad.gradient(f_tv) - rep_d2.in_arrears_caplet_pv.d1[0]).abs() < 1e-8);
        assert!((grad.gradient(n_tv) - rep_d2.in_arrears_caplet_pv.d1[1]).abs() < 1e-8);
        let _ = guard.stop();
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

mod g2_variance {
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
    fn g2_zero_and_all_regimes_match_independent_integrals() {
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
        println!("zero oracle residual={zero_error:.17e}; quadrature jet residual={residual:.17e}");
    }

    #[test]
    fn g2_regime_switches_and_affine_bond_jets() {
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
        println!("maximum crossover jump={jump:.17e}; affine jet residual={affine_error:.17e}");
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
fn swaption_zero_tiny_and_invalid_volatility_jets() {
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
fn swaption_atm_tiny_black76_curve_rate_second_order_jets() {
    use ql_ad::Dual2;
    use ql_curves::FlatForwardCurve;
    use ql_rates::{EuropeanSwaption, SwaptionSettlement};
    use ql_time::Date;

    let date = Date::from_ymd(2024, 1, 1).unwrap();
    let rate = 0.03_f64;
    let df0 = (-rate).exp();
    let df1 = (-2.0 * rate).exp();
    let s1 = df0 / df1;
    let forward = s1 - 1.0;
    let scalar_curve = FlatForwardCurve::new(date, rate);
    let shift = 1.0;
    let notional = 1e6;
    let c = (2.0 * std::f64::consts::PI).sqrt().recip();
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
            assert_eq!(
                got.val,
                swaption.price_shifted_black76(&scalar_curve, &scalar_curve, vol, shift)
            );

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
fn shifted_one_period_swaption_preserves_the_unshifted_rate_gap() {
    use ql_curves::FlatForwardCurve;
    use ql_rates::{EuropeanSwaption, IborCapFloor, SwaptionSettlement};
    use ql_time::Date;
    let curve = FlatForwardCurve::new(Date::EPOCH, 0.);
    let shift = 1e16;
    let vol = 0.01 / shift;
    let price = |is_payer| {
        let s = EuropeanSwaption {
            notional: 1.,
            strike: 0.01,
            expiry: 1.,
            swap_times: vec![1., 2.],
            is_payer,
            settlement: SwaptionSettlement::Physical,
        };
        let p = s
            .try_price_shifted_black76(&curve, &curve, vol, shift)
            .unwrap();
        let cap = IborCapFloor::from_schedule(1., s.strike, &s.swap_times, is_payer);
        assert!(p > 0.);
        assert_eq!(p, cap.price_shifted_black76(&curve, &curve, &[vol], shift));
        assert_eq!(p, s.price_shifted_black76(&curve, &curve, vol, shift));
        p
    };
    assert!((price(true) - price(false) + 0.01).abs() < 1e-16);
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

mod checked_rates {
    use ql_ad::{Dual, Dual2, Real};
    use ql_curves::{FlatForwardCurve, YieldTermStructure};
    use ql_models::HullWhite1F;
    use ql_rates::*;
    use ql_time::Date;

    fn ratchet_spec<T: Real>(kind: PathDependentCapFloorKind) -> StickyRatchetCapFloorSpec<T> {
        StickyRatchetCapFloorSpec {
            notional: T::from_f64(10_000.0),
            period_times: vec![0.0, 0.5, 1.0, 1.75, 2.5],
            initial_coupon: T::from_f64(if kind == PathDependentCapFloorKind::StickyFloor {
                0.032
            } else {
                0.018
            }),
            spread: T::from_f64(0.002),
            max_step_up: T::from_f64(0.01),
            max_step_down: T::from_f64(0.01),
            smoothing_eps: 1e-4,
            kind,
        }
    }

    #[test]
    fn ratchet_deflator_uses_the_full_variance_of_the_short_rate_integral() {
        // With inactive bounds, the coupon's spread derivative is fixed cash.
        // Isolate the last coupon on the same antithetic paths. Their geometric
        // mean removes the centered Gaussian shocks exactly.
        let c = Dual::<1>::from_value;
        let curve = FlatForwardCurve::new(Date::EPOCH, c(0.03));
        let sigma = 0.08;
        let model = HullWhite1F {
            a: c(0.),
            sigma: c(sigma),
        };
        let mut spec = ratchet_spec(PathDependentCapFloorKind::Ratchet);
        spec.notional = c(1.);
        spec.period_times = vec![1., 2., 3.];
        spec.spread = Dual::variable(0., 0);
        spec.max_step_down = c(10.);
        spec.max_step_up = c(10.);
        let paths = |spec: &StickyRatchetCapFloorSpec<Dual<1>>| {
            price_sticky_ratchet_capfloor_hw1f(spec, &model, &curve, &curve, 2, 19).1
        };
        let full = paths(&spec);
        spec.period_times.pop();
        let prefix = paths(&spec);
        let last = |i: usize| full[i].d[0] - prefix[i].d[0];
        // At a=0, Var[int_0^2 sigma*(3-u) dW_u] = sigma² * (3³ - 1³) / 3.
        let expected = (-0.09 - sigma * sigma * 26. / 6.).exp();
        assert!(((last(0) * last(1)).sqrt() - expected).abs() < 1e-13);
    }

    #[test]
    fn zero_sigma_ou_paths_are_exact_and_have_smooth_pathwise_vega() {
        let date = Date::from_ymd(2024, 1, 1).unwrap();
        let ois = FlatForwardCurve::new(date, 0.02);
        let fwd = FlatForwardCurve::new(date, 0.025);
        let ad_ois = FlatForwardCurve::new(date, Dual::<1>::from_value(0.02));
        let ad_fwd = FlatForwardCurve::new(date, Dual::<1>::from_value(0.025));
        for kind in [
            PathDependentCapFloorKind::Ratchet,
            PathDependentCapFloorKind::StickyCap,
            PathDependentCapFloorKind::StickyFloor,
        ] {
            let spec = ratchet_spec::<f64>(kind);
            let ad_spec = ratchet_spec::<Dual<1>>(kind);
            let eps = spec.smoothing_eps;
            let positive = |x: f64| (x + (x * x + eps * eps).sqrt() - eps).max(0.0) * 0.5;
            let mut coupon = spec.initial_coupon;
            let mut deterministic = 0.0;
            for times in spec.period_times.windows(2) {
                let tau = times[1] - times[0];
                let forward =
                    (fwd.discount_factor(times[0]) / fwd.discount_factor(times[1]) - 1.0) / tau;
                let cashflow = match kind {
                    PathDependentCapFloorKind::Ratchet => {
                        let lower = coupon - spec.max_step_down;
                        let upper = coupon + spec.max_step_up;
                        let floored =
                            forward + spec.spread + positive(lower - forward - spec.spread);
                        coupon = floored - positive(floored - upper);
                        spec.notional * tau * coupon
                    }
                    PathDependentCapFloorKind::StickyCap => {
                        let strike = coupon + spec.spread;
                        let payoff = spec.notional * tau * positive(forward - strike);
                        coupon = forward - positive(forward - strike);
                        payoff
                    }
                    PathDependentCapFloorKind::StickyFloor => {
                        let strike = coupon - spec.spread;
                        let payoff = spec.notional * tau * positive(strike - forward);
                        coupon = forward + positive(strike - forward);
                        payoff
                    }
                };
                deterministic += ois.discount_factor(times[1]) * cashflow;
            }
            for a in [0.0, 1e-9, 0.1, 4.0] {
                let price = |sigma| {
                    price_sticky_ratchet_capfloor_hw1f(
                        &spec,
                        &HullWhite1F { a, sigma },
                        &ois,
                        &fwd,
                        8,
                        19,
                    )
                };
                let (zero, zero_paths) = price(0.0);
                assert!(
                    (zero - deterministic).abs() < 1e-10,
                    "{kind:?} a={a}: {zero} vs {deterministic}"
                );
                assert!(zero_paths.iter().all(|&x| x == zero_paths[0]));
                let ad_price = |sigma| {
                    price_sticky_ratchet_capfloor_hw1f(
                        &ad_spec,
                        &HullWhite1F {
                            a: Dual::from_value(a),
                            sigma: Dual::variable(sigma, 0),
                        },
                        &ad_ois,
                        &ad_fwd,
                        8,
                        19,
                    )
                };
                let (ad_zero, paths) = ad_price(0.0);
                assert_eq!(ad_zero.val, zero);
                assert!(ad_zero.all_lanes_finite() && ad_zero.d[0].abs() < 1e-10);
                assert!(paths.iter().any(|x| x.d[0].abs() > 1.0));
                let (_, tiny_paths) = ad_price(1e-10);
                let (_, plus) = price(1e-7);
                let (_, minus) = price(-1e-7);
                for i in 0..paths.len() {
                    assert_eq!(paths[i].val, zero_paths[i]);
                    assert!(paths[i].all_lanes_finite() && tiny_paths[i].all_lanes_finite());
                    let fd = (plus[i] - minus[i]) / 2e-7;
                    assert!((paths[i].d[0] - fd).abs() < 1e-5 * (1.0 + fd.abs()));
                    assert!(
                        (paths[i].d[0] - tiny_paths[i].d[0]).abs()
                            < 1e-5 * (1.0 + paths[i].d[0].abs())
                    );
                }
            }
        }
    }

    fn twist_spec<T: Real>(
        strike: T,
        payment_times: &[f64],
    ) -> BrigoMercurioG2TwistSwaptionSpec<T> {
        BrigoMercurioG2TwistSwaptionSpec {
            a: T::from_f64(0.1),
            sigma: T::from_f64(0.01),
            b: T::from_f64(0.3),
            eta: T::from_f64(0.015),
            rho: T::from_f64(-0.4),
            flat_zero_rate: T::from_f64(0.025),
            option_expiry: T::one(),
            swap_payment_times: payment_times.iter().copied().map(T::from_f64).collect(),
            fixed_strike: strike,
            notional: T::one(),
        }
    }

    fn critical_residual<T: Real>(s: &BrigoMercurioG2TwistSwaptionSpec<T>, y: T) -> T {
        let model = G2PlusPlus {
            a: s.a,
            sigma: s.sigma,
            b: s.b,
            eta: s.eta,
            rho: s.rho,
        };
        let t0 = s.option_expiry.val();
        let b = G2PlusPlus::<T>::b_fn;
        let mux = -s.sigma * s.sigma / s.a * (b(s.a, t0) - b(s.a * 2.0, t0))
            - s.rho * s.sigma * s.eta / s.b * (b(s.a, t0) - b(s.a + s.b, t0));
        let mut residual = -T::one();
        let mut previous = t0;
        for (i, ti) in s.swap_payment_times.iter().enumerate() {
            let tau = ti.val() - t0;
            let coupon = s.fixed_strike * (ti.val() - previous)
                + if i + 1 == s.swap_payment_times.len() {
                    T::one()
                } else {
                    T::zero()
                };
            let affine = (-s.flat_zero_rate * (ti.val() - t0)
                + (model.v_fn(tau) - model.v_fn(ti.val()) + model.v_fn(t0)) * 0.5)
                .exp();
            residual += coupon * affine * (-b(s.a, tau) * mux - b(s.b, tau) * y).exp();
            previous = ti.val();
        }
        residual
    }

    #[test]
    fn checked_g2_analytical_brackets_and_ift_roots() {
        for (strike, payment_times) in [
            (0.005, &[2.0, 3.0, 4.0, 5.0][..]),
            (0.08, &[2.0, 3.0, 4.0, 5.0][..]),
            (0.03, &[1.0, 2.0, 3.0, 4.0, 5.0][..]),
        ] {
            let s = twist_spec(strike, payment_times);
            let report = try_price_brigo_mercurio_g2_twist_and_swaption(&s).unwrap();
            assert_eq!(report, price_brigo_mercurio_g2_twist_and_swaption(&s));
            assert!(critical_residual(&s, report.critical_y_star_at_mean).abs() <= 1e-11);
            assert_eq!(report.critical_y_star_at_mean > 0.0, strike > 0.025);
            assert!(report.payer_receiver_parity_error < 1e-10);
        }
        for strike in [1e8, -999_900.0] {
            let s = twist_spec(strike, &[1.0 + 1e-8]);
            let report = try_price_brigo_mercurio_g2_twist_and_swaption(&s).unwrap();
            assert!(report.critical_y_star_at_mean.abs() > 1e6);
            assert!(critical_residual(&s, report.critical_y_star_at_mean).abs() <= 1e-11);
        }
        for k in [-0.01, 0.03] {
            let s = twist_spec(Dual2::<1>::variable(k, 0), &[2.0, 3.0, 4.0]);
            let root = try_price_brigo_mercurio_g2_twist_and_swaption(&s)
                .unwrap()
                .critical_y_star_at_mean;
            let residual = critical_residual(&s, root);
            assert!(root.all_lanes_finite() && residual.all_lanes_finite());
            assert!(root.d1[0].abs() > 1.0);
            assert!(residual.val.abs() <= 1e-11);
            assert!(residual.d1[0].abs() < 1e-10);
            assert!(residual.d2[0][0].abs() < 1e-9);
        }
        for s in [
            twist_spec(0.02, &[]),
            twist_spec(-2.0, &[2.0]),
            twist_spec(0.02, &[3.0, 2.0]),
            twist_spec(f64::NAN, &[2.0]),
        ] {
            assert!(try_price_brigo_mercurio_g2_twist_and_swaption(&s).is_err());
        }
    }
    #[test]
    fn g2_twist_preserves_physical_dates_and_the_terminal_signed_coupon() {
        for strike in [-0.01, 0.03] {
            let mut s = twist_spec(strike, &[1., 2., 3., 4., 5.]);
            s.sigma = 0.15;
            s.eta = 0.12;
            s.flat_zero_rate = strike;
            let with_marker = price_brigo_mercurio_g2_twist_and_swaption(&s);
            assert!(critical_residual(&s, with_marker.critical_y_star_at_mean).abs() < 1e-12);
            s.swap_payment_times.remove(0);
            let live = try_price_brigo_mercurio_g2_twist_and_swaption(&s).unwrap();
            let underlying = (-strike).exp()
                - (-5. * strike).exp()
                - strike * (2..=5).map(|t| (-strike * t as f64).exp()).sum::<f64>();
            assert!((live.underlying_swap_pv - underlying).abs() < 2e-15);
            assert!(
                (live.payer_swaption_pv - live.receiver_swaption_pv - underlying).abs() < 2e-14
            );
            assert!(live.payer_swaption_pv > 0. && live.receiver_swaption_pv > 0.);
            assert_eq!(live.payer_swaption_pv, with_marker.payer_swaption_pv);
            assert_eq!(live.receiver_swaption_pv, with_marker.receiver_swaption_pv);
            assert_eq!(
                live.critical_y_star_at_mean,
                with_marker.critical_y_star_at_mean
            );
            assert_eq!(
                live.zero_rate_2y_10y_correlation,
                with_marker.zero_rate_2y_10y_correlation
            );
        }
        let mut s = twist_spec(0.03, &[1.]);
        assert!(try_price_brigo_mercurio_g2_twist_and_swaption(&s).is_err());
        s.swap_payment_times = vec![2.];
        for rho in [1.01, -1.01] {
            s.rho = rho;
            assert!(try_price_brigo_mercurio_g2_twist_and_swaption(&s).is_err());
        }
    }

    #[test]
    fn g2_twist_zero_and_correlated_limits_follow_exact_bond_options() {
        use ql_ad::Real;
        let mut s = twist_spec(0., &[2.]);
        s.flat_zero_rate = 0.;
        s.a = 0.;
        s.b = 0.;
        for (t, sigma, eta, rho) in [
            (0., 0.01, 0.015, -0.4),
            (1., 0., 0., -0.4),
            (1., 0.01, 0.01, -1.),
            (1., 0.01, 0.015, -0.999999),
            (1., 0.01, 0.015, 0.999999),
            (1., 0., 0.01, 1.),
            (1., 1e-200, 1e-200, 1.),
            (1e-14, 0.01, 0., 0.),
        ] {
            s.option_expiry = t;
            s.swap_payment_times = vec![1. + t];
            s.sigma = sigma;
            s.eta = eta;
            s.rho = rho;
            let q = try_price_brigo_mercurio_g2_twist_and_swaption(&s).unwrap();
            let width =
                t.sqrt() * (eta + rho * sigma).hypot(sigma * ((1. - rho) * (1. + rho)).sqrt());
            let expected = if width < 1e-7 {
                width * 0_f64.norm_pdf()
            } else {
                2. * (width * 0.5).norm_cdf() - 1.
            };
            for pv in [q.payer_swaption_pv, q.receiver_swaption_pv] {
                if width == 0. {
                    assert_eq!(pv, 0.);
                } else {
                    assert!(
                        (pv / expected - 1.).abs() < 1e-12,
                        "{t} {sigma} {eta} {rho}: {pv} vs {expected}"
                    );
                }
            }
            assert_eq!(q.sigma_x_expiry, sigma * t.sqrt());
            assert_eq!(q.sigma_y_expiry, eta * t.sqrt());
            assert_eq!(
                q.corr_xy_expiry,
                if t == 0. || sigma == 0. || eta == 0. {
                    0.
                } else {
                    rho
                }
            );
            assert_eq!(q.yield_twist_correlation, if width == 0. { 0. } else { 1. });
        }
    }

    #[test]
    fn g2_twist_reports_fixed_and_schedule_tenor_correlations_separately() {
        let s = twist_spec(0.03, &[2., 3.]);
        let r = try_price_brigo_mercurio_g2_twist_and_swaption(&s).unwrap();
        let b = |k: f64, t: f64| -(-k * t).exp_m1() / k;
        let cov = |u: f64, v: f64| {
            let (x, y) = (s.sigma * b(s.a, u), s.eta * b(s.b, u));
            let (z, w) = (s.sigma * b(s.a, v), s.eta * b(s.b, v));
            x * z * b(2. * s.a, 1.)
                + y * w * b(2. * s.b, 1.)
                + s.rho * (x * w + y * z) * b(s.a + s.b, 1.)
        };
        let corr = |u, v| cov(u, v) / (cov(u, u) * cov(v, v)).sqrt();
        assert!((r.zero_rate_2y_10y_correlation - corr(2., 10.)).abs() < 2e-15);
        assert!((r.yield_twist_correlation - corr(2., 3.)).abs() < 2e-15);
        let mut tiny = s;
        tiny.sigma *= 1e-150;
        tiny.eta *= 1e-150;
        let q = try_price_brigo_mercurio_g2_twist_and_swaption(&tiny).unwrap();
        assert!((r.zero_rate_2y_10y_correlation - q.zero_rate_2y_10y_correlation).abs() < 2e-15);
    }
}

mod analytic_calibration_regressions {
    use ql_ad::{Dual, Dual2, Real, TapeScope};
    use ql_curves::FlatForwardCurve;
    use ql_rates::{
        EuropeanSwaption, SwaptionSabrCube, SwaptionSettlement, calibrate_cheyette_coterminal_ad,
    };
    use ql_time::Date;

    fn loading_oracle<T: Real>(mu: T, rate: T, dates: &[f64]) -> T {
        let bond = |t: f64| (-rate * (t - 1.0)).exp();
        let g = |t: f64| -(-mu * (t - 1.0)).exp_m1() / mu;
        let start = dates[0];
        let end = *dates.last().unwrap();
        let numerator = bond(start) - bond(end);
        let numerator_prime = g(end) * bond(end) - g(start) * bond(start);
        let (annuity, annuity_prime) =
            dates.windows(2).fold((T::zero(), T::zero()), |(a, da), w| {
                let coupon = bond(w[1]) * (w[1] - w[0]);
                (a + coupon, da - g(w[1]) * coupon)
            });
        numerator_prime / annuity - numerator * annuity_prime / (annuity * annuity)
    }

    fn sigma_oracle<T: Real>(mu: T, rate: T, market: T, dates: &[f64]) -> T {
        let segment = -(-mu * 2.0).exp_m1() / (mu * 2.0);
        market / (loading_oracle(mu, rate, dates) * segment.sqrt())
    }

    fn calibrated_sigma<T: Real>(mu: T, rate: T, market: T, dates: &[f64]) -> T {
        let curve = FlatForwardCurve::new(Date::from_ymd(2024, 1, 1).unwrap(), rate);
        let swaption = EuropeanSwaption {
            notional: 1.0,
            strike: 0.02,
            expiry: 1.0,
            swap_times: dates.to_vec(),
            is_payer: true,
            settlement: SwaptionSettlement::Physical,
        };
        let calibrated =
            calibrate_cheyette_coterminal_ad(&curve, mu, &[swaption], &[market]).unwrap();
        assert!((calibrated.model_normal_vols[0].val() - market.val()).abs() < 1e-16);
        calibrated.piecewise_sigmas[0]
    }

    #[test]
    fn cheyette_multi_payment_loading_and_calibration_jets() {
        let dates = [1.0, 2.0, 3.0];
        let sigma = calibrated_sigma(0.1, 0.02, 0.01, &dates);
        let segment = -(-0.2_f64).exp_m1() / 0.2;
        let loading = 0.01 / (sigma * segment.sqrt());
        assert!((loading - 0.925117570613175).abs() < 2e-15);
        let mut residual = 0.0_f64;
        for dates in [&dates[..], &[1.5, 2.25, 3.5], &[1.0, 1.25, 2.0, 3.0]] {
            let [mu, rate, market] =
                std::array::from_fn(|i| Dual2::<3>::variable([0.1, 0.02, 0.01][i], i));
            let expected = sigma_oracle(mu, rate, market, dates);
            let actual = calibrated_sigma(mu, rate, market, dates);
            let [mu, rate, market] =
                std::array::from_fn(|i| Dual::<3>::variable([0.1, 0.02, 0.01][i], i));
            let first = calibrated_sigma(mu, rate, market, dates);
            assert!((actual.val - expected.val).abs() < 2e-15);
            assert!((first.val - expected.val).abs() < 2e-15);
            for i in 0..3 {
                assert!((first.d[i] - expected.d1[i]).abs() < 2e-13);
                assert!((actual.d1[i] - expected.d1[i]).abs() < 2e-13);
                for j in 0..3 {
                    residual = residual.max((actual.d2[i][j] - expected.d2[i][j]).abs());
                    assert!((actual.d2[i][j] - expected.d2[i][j]).abs() < 2e-12);
                }
            }
        }
        println!("Cheyette calibration maximum Hessian residual={residual:e}");
    }

    // The ATM Hagan polynomial, independent of either production smile evaluator.
    fn atm_polynomial<T: Real>(forward: T, alpha: T, beta: f64, rho: T, nu: T, normal: bool) -> T {
        let z = forward.powf(beta - 1.0);
        let scale = if normal { forward.powf(beta) } else { z };
        let c = if normal {
            -beta * (2.0 - beta)
        } else {
            (1.0 - beta).powi(2)
        } / 24.0;
        alpha
            * scale
            * (T::one()
                + alpha * alpha * z * z * c
                + rho * nu * alpha * z * (beta / 4.0)
                + (T::from_f64(2.0) - rho * rho * 3.0) * nu * nu / 24.0)
    }

    fn implicit_alpha_jet(alpha: f64, params: [f64; 4], beta: f64, normal: bool) -> Dual2<4> {
        let [atm, rho, nu, forward] =
            std::array::from_fn(|i| Dual2::<5>::variable(params[i], i + 1));
        let residual =
            atm_polynomial(forward, Dual2::variable(alpha, 0), beta, rho, nu, normal) - atm;
        let slope = residual.d1[0];
        let gradient: [f64; 4] = std::array::from_fn(|i| -residual.d1[i + 1] / slope);
        let hessian = std::array::from_fn(|i| {
            std::array::from_fn(|j| {
                -(residual.d2[i + 1][j + 1]
                    + residual.d2[0][i + 1] * gradient[j]
                    + residual.d2[0][j + 1] * gradient[i]
                    + residual.d2[0][0] * gradient[i] * gradient[j])
                    / slope
            })
        });
        Dual2 {
            val: alpha,
            d1: gradient,
            d2: hessian,
        }
    }

    #[test]
    fn sabr_atm_inversion_preserves_all_mixed_hessians() {
        let mut residual = 0.0_f64;
        for normal in [false, true] {
            for (forward, alpha, beta) in [(1.0, 0.2, 1.0), (0.03, 0.02, 0.5)] {
                let atm = atm_polynomial(forward, alpha, beta, -0.3, 0.5, normal);
                let params = [atm, -0.3, 0.5, forward];
                let expected = implicit_alpha_jet(alpha, params, beta, normal);
                if !normal && beta == 1.0 {
                    assert!((atm - 0.20210416666666667).abs() < 3e-17);
                    assert!((expected.d2[0][1] + 0.0689868484708757).abs() < 1e-15);
                }
                let [atm, rho, nu, forward] =
                    std::array::from_fn(|i| Dual2::<4>::variable(params[i], i));
                let second =
                    SwaptionSabrCube::alpha_from_atm_vol(forward, 1.0, atm, beta, rho, nu, normal);
                let [atm, rho, nu, forward] =
                    std::array::from_fn(|i| Dual::<4>::variable(params[i], i));
                let first =
                    SwaptionSabrCube::alpha_from_atm_vol(forward, 1.0, atm, beta, rho, nu, normal);
                let guard = TapeScope::guard_with_hessian();
                let inputs = TapeScope::with_active(|t| params.map(|x| t.input(x)));
                let [atm, rho, nu, forward] = inputs;
                let output =
                    SwaptionSabrCube::alpha_from_atm_vol(forward, 1.0, atm, beta, rho, nu, normal);
                let (value, gradient, hessian) = guard
                    .stop()
                    .unwrap()
                    .value_grad_and_hessian(&output, &inputs);
                for actual in [value, first.val, second.val] {
                    assert!((actual - alpha).abs() < 1e-15);
                }
                for i in 0..4 {
                    for actual in [gradient[i], first.d[i], second.d1[i]] {
                        assert!((actual - expected.d1[i]).abs() < 1e-12);
                    }
                    for (j, &tape_entry) in hessian[i].iter().enumerate() {
                        for actual in [tape_entry, second.d2[i][j]] {
                            residual = residual.max((actual - expected.d2[i][j]).abs());
                            assert!(
                                (actual - expected.d2[i][j]).abs() < 1e-11,
                                "normal={normal}, beta={beta}, Hessian[{i},{j}]={actual} vs {}",
                                expected.d2[i][j]
                            );
                        }
                    }
                }
            }
        }
        println!("SABR implicit maximum Hessian residual={residual:e}");
    }
}

#[test]
fn sinh_ou_sigma_zz_subnormal_rational_hessian_midpoints_and_ties_to_even() {
    use ql_ad::{ArenaTape, Dual, Dual2, Real, TapeScope, TapeVar};
    use ql_rates::sinh_ou_sigma_zz;

    fn single_lane(value: u64, gradient: u64, hessian: u64, lane: usize) -> [u64; 13] {
        let mut bits = [0; 13];
        bits[0] = value;
        bits[1 + lane] = gradient;
        bits[4 + 4 * lane] = hessian;
        bits
    }

    fn check(
        p: [f64; 3],
        interval: [f64; 2],
        a: [[f64; 3]; 3],
        b: [[f64; 3]; 3],
        expected: [u64; 13],
        errors: &mut Vec<String>,
    ) {
        let [t, v] = interval;
        // b stores the diagonal upstream curvatures; mixed seeds are zero.
        let first: [Dual<3>; 3] = std::array::from_fn(|k| Dual { val: p[k], d: a[k] });
        let first = sinh_ou_sigma_zz(first[0], first[1], first[2], t, v);
        let second: [Dual2<3>; 3] = std::array::from_fn(|k| Dual2 {
            val: p[k],
            d1: a[k],
            d2: [
                [b[k][0], 0.0, 0.0],
                [0.0, b[k][1], 0.0],
                [0.0, 0.0, b[k][2]],
            ],
        });
        let second = sinh_ou_sigma_zz(second[0], second[1], second[2], t, v);

        let guard = TapeScope::guard_with_hessian();
        let roots = TapeScope::with_active(|tape| {
            let roots = [tape.input(0.0), tape.input(0.0), tape.input(0.0)];
            tape.set_mark();
            roots
        });
        let input: [TapeVar; 3] = std::array::from_fn(|k| {
            let mut input = TapeVar::from_f64(p[k]);
            for (i, &root) in roots.iter().enumerate() {
                if a[k][i] != 0.0 {
                    input += root * a[k][i];
                }
                if b[k][i] != 0.0 {
                    input += root * (0.5 * b[k][i]) * root;
                }
            }
            input
        });
        let result = sinh_ou_sigma_zz(input[0], input[1], input[2], t, v);
        let mut tape: ArenaTape = guard.stop().unwrap();
        let adjoints = tape.gradient_from(result);
        let mut split = vec![0.0; tape.len()];
        split[result.idx as usize] = 1.0;
        tape.propagate_to_mark(&mut split);
        tape.propagate_mark_to_start(&mut split);
        let (value, gradient, hessian) = tape.value_grad_and_hessian(&result, &roots);
        tape.clear();
        assert!(tape.is_empty());

        let mut check_bits = |backend: &str, lane: usize, actual: f64| {
            if actual.to_bits() != expected[lane] {
                let name = match lane {
                    0 => "V".to_owned(),
                    1..=3 => format!("J{}", lane - 1),
                    _ => format!("H{}{}", (lane - 4) / 3, (lane - 4) % 3),
                };
                errors.push(format!(
                    "p={p:?}, interval={interval:?}, A={a:?}, Bdiag={b:?}: {backend} {name}: {:#018x} != {:#018x}",
                    actual.to_bits(), expected[lane],
                ));
            }
        };
        for (backend, actual) in [
            ("f64", sinh_ou_sigma_zz(p[0], p[1], p[2], t, v)),
            ("Dual", first.val),
            ("Dual2", second.val),
            ("TapeVar", result.val),
            ("value_grad_and_hessian", value),
        ] {
            check_bits(backend, 0, actual);
        }
        for i in 0..3 {
            for (backend, actual) in [
                ("Dual", first.d[i]),
                ("Dual2", second.d1[i]),
                ("gradient_from", adjoints.gradient(roots[i])),
                ("split checkpoint", split[roots[i].idx as usize]),
                ("value_grad_and_hessian", gradient[i]),
            ] {
                check_bits(backend, 1 + i, actual);
            }
            for j in 0..3 {
                check_bits("Dual2", 4 + 3 * i + j, second.d2[i][j]);
                check_bits("value_grad_and_hessian", 4 + 3 * i + j, hessian[i][j]);
            }
        }
    }

    let started = std::time::Instant::now();
    let mut errors = Vec::new();
    // With eps = 2^-1074, sigma² L³ = (k²/4) eps. The first case is corpus 6303.
    for k in [3.0_f64, -3.0, 9.0, -9.0, 6.0, -6.0] {
        let (value, gradient, curved_hessian) = match k.abs() {
            3.0 => (1, 2, 8),
            9.0 => (7, 14, 68),
            _ => (3, 6, 30),
        };
        for (t, v, e) in [(0.0, 1.0, -538), (-0.125, 0.125, -535), (-2.0, 2.0, -541)] {
            let s = k * 2.0_f64.powi(e);
            for curved in [false, true] {
                check(
                    [0.0, s, 0.0],
                    [t, v],
                    [[0.0; 3], [s, 0.0, 0.0], [0.0; 3]],
                    [
                        [0.0; 3],
                        [if curved { 4.0 * s } else { 0.0 }, 0.0, 0.0],
                        [0.0; 3],
                    ],
                    single_lane(
                        value,
                        gradient,
                        if curved { curved_hessian } else { gradient },
                        0,
                    ),
                    &mut errors,
                );
            }
        }
    }

    let unit = 2.0_f64.powi(-538);
    let s = 3.0 * unit;
    let sign = 0x8000_0000_0000_0000;
    // Corpus 6301: active alpha gives J0=-9/16 eps, H00=21/40 eps,
    // H01=H10=-9/8 eps; these are not unseeded zero lanes.
    let mut expected = single_lane(1, 2, 2, 1);
    expected[1] = sign | 1;
    expected[4] = 1;
    expected[5] = sign | 1;
    expected[7] = sign | 1;
    check(
        [0.0, s, 0.0],
        [0.0, 1.0],
        [[1.0, 0.0, 0.0], [0.0, s, 0.0], [0.0, 0.0, 1.0]],
        [[0.0; 3]; 3],
        expected,
        &mut errors,
    );

    // H00=(2/3)(a²+s*b): +eps/2, +5eps/2, -3eps/2, -eps, -eps/2.
    for (a, b, gradient, hessian) in [
        (s, -2.0 * unit, 2, 0),
        (s, 2.0 * unit, 2, 2),
        (s, -6.0 * unit, 2, sign | 2),
        (0.0, -2.0 * unit, 0, sign | 1),
        (s, -4.0 * unit, 2, sign),
    ] {
        check(
            [0.0, s, 0.0],
            [0.0, 1.0],
            [[0.0; 3], [a, 0.0, 0.0], [0.0; 3]],
            [[0.0; 3], [b, 0.0, 0.0], [0.0; 3]],
            single_lane(1, gradient, hessian, 0),
            &mut errors,
        );
    }

    // At gamma=0 only smile order 1 contributes to H22=(5/12)*sigma^4*a_g².
    // sigma=2^-268 gives sigma^4=4eps and V=2^-536/3 (a normal binary64).
    for (a_g, hessian) in [(0.75, 1), (1.5, 4), (0.5, 0), (1.0, 2)] {
        check(
            [0.0, 2.0_f64.powi(-268), 0.0],
            [0.0, 1.0],
            [[0.0; 3], [0.0; 3], [0.0, 0.0, a_g]],
            [[0.0; 3]; 3],
            single_lane(0x1e55_5555_5555_5555, 0, hessian, 2),
            &mut errors,
        );
    }
    let elapsed = started.elapsed();
    assert!(
        errors.is_empty(),
        "46 fixtures in {elapsed:?}; {} bit mismatches:\n{}",
        errors.len(),
        errors.join("\n"),
    );
}

mod ou_variance_tests {
    use ql_ad::{Dual, Dual2, Real, TapeScope, TapeVar};
    use ql_rates::sinh_ou_sigma_zz;

    // Independent GL32 on [0, 1], also used for the covariance's alpha moments.
    fn integrate<T: Real>(f: impl Fn(f64) -> T) -> T {
        [
            (0.04830766568773832, 0.0965400885147278),
            (0.1444719615827965, 0.09563872007927486),
            (0.23928736225213706, 0.09384439908080457),
            (0.33186860228212767, 0.09117387869576389),
            (0.42135127613063533, 0.08765209300440381),
            (0.5068999089322294, 0.08331192422694676),
            (0.5877157572407623, 0.07819389578707031),
            (0.6630442669302152, 0.0723457941088485),
            (0.7321821187402897, 0.06582222277636185),
            (0.7944837959679424, 0.05868409347853555),
            (0.84936761373257, 0.050998059262376175),
            (0.8963211557660521, 0.04283589802222668),
            (0.9349060759377397, 0.03427386291302143),
            (0.9647622555875064, 0.02539206530926206),
            (0.9856115115452684, 0.01627439473090567),
            (0.9972638618494816, 0.007018610009470097),
        ]
        .into_iter()
        .fold(T::zero(), |sum, (z, w)| {
            sum + (f((1.0 - z) * 0.5) + f((1.0 + z) * 0.5)) * (w * 0.5)
        })
    }

    fn covariance_jet(alpha: f64, sigma: f64, tau: f64) -> Dual2<3> {
        // R = sigma² int_0^tau exp(-2 alpha s) ds; no production decay ratios.
        let [r, dr, ddr]: [f64; 3] = std::array::from_fn(|order| {
            integrate(|z| {
                let s = tau * z;
                tau * (-2.0 * alpha * s).exp() * [1.0, -2.0 * s, 4.0 * s * s][order]
            })
        });
        Dual2 {
            val: sigma * sigma * r,
            d1: [sigma * sigma * dr, 2.0 * sigma * r, 0.0],
            d2: [
                [sigma * sigma * ddr, 2.0 * sigma * dr, 0.0],
                [2.0 * sigma * dr, 2.0 * r, 0.0],
                [0.0; 3],
            ],
        }
    }

    fn oracle([alpha, sigma, gamma]: [f64; 3], length: f64) -> Dual2<3> {
        let a = Dual2::variable(alpha, 0);
        let g = Dual2::variable(gamma, 2);
        // Differentiate the original double integral, not its gamma expansion.
        integrate(|u| {
            let u = length * u;
            let ru = covariance_jet(alpha, sigma, u);
            integrate(|w| {
                let w = u * w;
                let rw = covariance_jet(alpha, sigma, w);
                ((ru + rw) * g * g * 0.5 - a * (u - w)).exp() * rw * (2.0 * length * u)
            })
        })
    }

    fn forward_jet(params: [f64; 3], length: f64) -> Dual2<3> {
        let [a, s, g] = std::array::from_fn(|i| Dual2::<3>::variable(params[i], i));
        sinh_ou_sigma_zz(a, s, g, 0.0, length)
    }

    fn reverse_jet(params: [f64; 3], length: f64) -> Dual2<3> {
        let guard = TapeScope::guard_with_hessian();
        let inputs = TapeScope::with_active(|t| params.map(|x| t.input(x)));
        let [a, s, g] = inputs;
        let result = sinh_ou_sigma_zz(a, s, g, 0.0, length);
        let (val, gradient, hessian) = guard
            .stop()
            .unwrap()
            .value_grad_and_hessian(&result, &inputs);
        Dual2 {
            val,
            d1: std::array::from_fn(|i| gradient[i]),
            d2: std::array::from_fn(|i| std::array::from_fn(|j| hessian[i][j])),
        }
    }

    fn jet_error(actual: Dual2<3>, expected: Dual2<3>) -> f64 {
        assert!(actual.all_lanes_finite() && expected.all_lanes_finite());
        let mut error = (actual.val - expected.val).abs();
        for i in 0..3 {
            error = error.max((actual.d1[i] - expected.d1[i]).abs());
            for j in 0..3 {
                error = error.max((actual.d2[i][j] - expected.d2[i][j]).abs());
            }
        }
        error
    }

    fn check_backends(params: [f64; 3], length: f64, tolerance: f64) -> Dual2<3> {
        let expected = oracle(params, length);
        let second = forward_jet(params, length);
        let reverse = reverse_jet(params, length);
        let [a, s, g] = std::array::from_fn(|i| Dual::<3>::variable(params[i], i));
        let first = sinh_ou_sigma_zz(a, s, g, 0.0, length);
        let [a, s, g] = params;
        let scalar = sinh_ou_sigma_zz(a, s, g, 0.0, length);
        assert!((scalar - expected.val).abs() < tolerance);
        if g == 0.0 {
            let c = Dual::<3>::from_value;
            assert_eq!(
                first.val,
                sinh_ou_sigma_zz(c(a), c(s), c(g), 0.0, length).val
            );
            assert_eq!(first.d[2], 0.0);
        }
        for result in [second, reverse] {
            let error = jet_error(result, expected);
            assert!(
                error < tolerance,
                "params={params:?}, L={length}, error={error:e}: {result:?} vs {expected:?}"
            );
            assert!((result.val - scalar).abs() < 1e-15);
        }
        assert!((first.val - scalar).abs() < 1e-15);
        for i in 0..3 {
            assert!((first.d[i] - expected.d1[i]).abs() < tolerance);
        }
        second
    }

    fn variance_jet(alpha: f64) -> [f64; 3] {
        std::array::from_fn(|order| {
            integrate(|u| {
                let b = integrate(|z| u * (-alpha * u * z).exp());
                let db = integrate(|z| -u * u * z * (-alpha * u * z).exp());
                let ddb = integrate(|z| u * u * u * z * z * (-alpha * u * z).exp());
                [b * b, 2.0 * b * db, 2.0 * (db * db + b * ddb)][order]
            })
        })
    }

    #[test]
    fn sinh_ou_elementary_variance_and_c2_cutoffs() {
        let expected = variance_jet(1.0)[0];
        assert!((expected - 0.16809124072457832).abs() < 2e-16);
        assert!((sinh_ou_sigma_zz(1.0, 1.0, 0.0, 2.0, 3.0) - expected).abs() < 2e-16);
        let mut residual = 0.0_f64;
        for boundary in [0.0_f64, -1e-5, 1e-5, -1e-4, 1e-4, -0.5, 0.5, 1.0] {
            let mut previous: Option<[f64; 3]> = None;
            for alpha in [boundary.next_down(), boundary, boundary.next_up()] {
                let expected = variance_jet(alpha);
                let second = sinh_ou_sigma_zz(
                    Dual2::<1>::variable(alpha, 0),
                    Dual2::from_value(1.0),
                    Dual2::from_value(0.0),
                    0.0,
                    1.0,
                );
                let first = sinh_ou_sigma_zz(
                    Dual::<1>::variable(alpha, 0),
                    Dual::from_value(1.0),
                    Dual::from_value(0.0),
                    0.0,
                    1.0,
                );
                let jet = [second.val, second.d1[0], second.d2[0][0]];
                for j in 0..3 {
                    residual = residual.max((jet[j] - expected[j]).abs());
                    assert!(
                        (jet[j] - expected[j]).abs() < 1e-14,
                        "alpha={alpha}, order={j}: {} vs {}",
                        jet[j],
                        expected[j]
                    );
                    if let Some(prev) = previous {
                        assert!(
                            (jet[j] - prev[j]).abs() < 2e-14,
                            "alpha={alpha}, order={j}, jump={:e}",
                            (jet[j] - prev[j]).abs()
                        );
                    }
                }
                assert!((first.val - expected[0]).abs() < 1e-15);
                assert!((first.d[0] - expected[1]).abs() < 1e-14);
                assert!((sinh_ou_sigma_zz(alpha, 1.0, 0.0, 0.0, 1.0) - expected[0]).abs() < 1e-15);
                previous = Some(jet);
            }
        }
        println!("OU variance maximum jet residual={residual:e}");
    }

    #[test]
    fn sinh_ou_active_zero_gamma_retains_curvature() {
        for alpha in [
            0.0,
            (-0.5_f64).next_down(),
            -0.5,
            (-0.5_f64).next_up(),
            0.5_f64.next_down(),
            0.5,
            0.5_f64.next_up(),
            1.0,
            10.0,
        ] {
            let params = [alpha, 1.0, 0.0];
            let result = check_backends(params, 1.0, 2e-13);
            let c = Dual2::<3>::from_value;
            let inactive = sinh_ou_sigma_zz(c(alpha), c(1.0), c(0.0), 0.0, 1.0);
            assert_eq!(result.val, inactive.val);
            for actual in [result, reverse_jet(params, 1.0)] {
                assert_eq!(actual.d1[2], 0.0);
                for i in 0..2 {
                    assert_eq!(actual.d2[i][2], 0.0);
                    assert_eq!(actual.d2[2][i], 0.0);
                }
                let (value, curvature) = match alpha {
                    0.0 => (1.0 / 3.0, 5.0 / 12.0),
                    1.0 => (0.16809124072457832, 0.11050797147389345),
                    10.0 => (0.00850009079882895, 0.000_833_343_926_547_217),
                    _ => {
                        let exact = oracle(params, 1.0);
                        (exact.val, exact.d2[2][2])
                    }
                };
                assert!((actual.val - value).abs() < 1e-15);
                assert!(
                    (actual.d2[2][2] - curvature).abs() < 1e-15,
                    "alpha={alpha}: curvature {} vs {curvature}",
                    actual.d2[2][2]
                );
            }
        }
        let result = check_backends([0.0, 0.2, 0.0], 1.5, 2e-15);
        assert!((result.val - 0.2_f64.powi(2) * 1.5_f64.powi(3) / 3.0).abs() < 2e-17);
        assert!((result.d2[2][2] - (5.0 / 12.0) * 0.2_f64.powi(4) * 1.5_f64.powi(4)).abs() < 2e-18);
    }

    #[test]
    fn sinh_ou_zero_gamma_with_nonzero_input_hessian() {
        for alpha in [-0.5, 0.0, 1.0, 10.0] {
            let c = Dual2::<3>::from_value;
            let base = forward_jet([alpha, 1.0, 0.0], 1.0);
            for d1 in [[0.0; 3], [2.0, -3.0, 1.0]] {
                let gamma = Dual2 {
                    val: 0.0,
                    d1,
                    d2: [[1.0, 2.0, 3.0], [2.0, -4.0, 5.0], [3.0, 5.0, 6.0]],
                };
                let actual = sinh_ou_sigma_zz(c(alpha), c(1.0), gamma, 0.0, 1.0);
                assert_eq!(actual.val, base.val);
                assert_eq!(actual.d1, [0.0; 3]);
                for i in 0..3 {
                    for j in 0..3 {
                        let expected = base.d2[2][2] * d1[i] * d1[j];
                        assert!((actual.d2[i][j] - expected).abs() < 2e-15);
                    }
                }
            }
            for slope in [0.0, 2.0] {
                let guard = TapeScope::guard_with_hessian();
                let root = TapeScope::with_active(|t| t.input(0.0));
                let gamma = root * root + root * slope;
                let result = sinh_ou_sigma_zz(
                    TapeVar::from_f64(alpha),
                    TapeVar::from_f64(1.0),
                    gamma,
                    0.0,
                    1.0,
                );
                let (value, gradient, hessian) = guard
                    .stop()
                    .unwrap()
                    .value_grad_and_hessian(&result, &[root]);
                assert!((value - base.val).abs() < 1e-15);
                assert_eq!(gradient[0], 0.0);
                assert!((hessian[0][0] - slope * slope * base.d2[2][2]).abs() < 2e-15);
            }
        }
    }

    fn check_small_gamma(alpha: f64) {
        let zero = forward_jet([alpha, 1.0, 0.0], 1.0);
        let curvature = zero.d2[2][2];
        for gamma in [1e-6, 1e-4, 1e-2] {
            let result = check_backends([alpha, 1.0, gamma], 1.0, 1e-12);
            let scale = curvature * gamma * gamma;
            assert!((result.val - zero.val - 0.5 * scale).abs() < scale * gamma * gamma + 1e-15);
            assert!((result.d1[2] / gamma - curvature).abs() < 2.0 * scale + 1e-15);
            assert!((result.d2[2][2] - curvature).abs() < 6.0 * scale + 1e-15);
            let negative = forward_jet([alpha, 1.0, -gamma], 1.0);
            assert_eq!(result.val, negative.val);
            assert_eq!(result.d1[2], -negative.d1[2]);
            assert_eq!(result.d2[2][2], negative.d2[2][2]);
        }
    }

    fn check_nonzero_gamma(alpha: f64) {
        let mut residual = 0.0_f64;
        for gamma in [0.05, 0.3, 1.0] {
            let result = check_backends([alpha, 1.0, gamma], 1.0, 1e-12);
            residual = residual.max(jet_error(result, oracle([alpha, 1.0, gamma], 1.0)));
            if alpha == 10.0 {
                // Independent original-integral fixtures from RA-01N.
                if gamma == 0.3 {
                    assert!((result.val - 0.008537674481178039).abs() < 1e-15);
                    assert!((result.d1[2] - 0.00025111340889848546).abs() < 1e-15);
                    assert!((result.d2[0][2] + 0.00007042452340501986).abs() < 1e-15);
                    assert!((result.d2[2][2] - 0.0008444626922593813).abs() < 1e-15);
                } else if gamma == 1.0 {
                    assert!((result.val - 0.00892719076676144).abs() < 1e-15);
                }
            }
        }
        println!("OU alpha={alpha}, nonzero-gamma maximum GL32 jet residual={residual:e}");
    }

    #[test]
    fn sinh_ou_nonzero_and_small_gamma_alphas() {
        for alpha in [-1.0, -0.5, 0.0, 0.5, 2.0, 10.0] {
            check_nonzero_gamma(alpha);
        }
        for alpha in [-0.5, 0.0, 0.5, 1.0, 10.0] {
            check_small_gamma(alpha);
        }
    }

    #[test]
    fn sinh_ou_nonzero_gamma_scaled_inputs() {
        for (params, length) in [
            ([-0.5, 0.7, 0.3], 1.25),
            ([0.5, 0.8, 0.4], 1.0),
            ([1.0, 1.0, 0.5], 1.0),
        ] {
            check_backends(params, length, 1e-12);
        }
    }

    fn check_alpha_cutoffs(boundaries: &[f64]) {
        let mut jump = 0.0_f64;
        for &boundary in boundaries {
            let expected = oracle([boundary, 1.0, 0.3], 1.0);
            for evaluate in [forward_jet, reverse_jet] {
                let low = evaluate([boundary.next_down(), 1.0, 0.3], 1.0);
                let high = evaluate([boundary.next_up(), 1.0, 0.3], 1.0);
                let error = jet_error(low, high);
                jump = jump.max(error);
                assert!(error < 1e-14, "alpha cutoff={boundary}, C2 jump={error:e}");
                assert!(
                    jet_error(low, expected) < 2e-12,
                    "boundary={boundary}: {low:?} vs {expected:?}"
                );
            }
        }
        println!("OU maximum alpha C2 cutoff jump={jump:e}");
    }

    #[test]
    fn sinh_ou_nonzero_gamma_c2_alpha_cutoffs() {
        check_alpha_cutoffs(&[-0.5, 0.5, -1e-8, 0.0, 1e-8]);
    }

    #[test]
    fn sinh_ou_nonzero_gamma_c2_covariance_cutoffs() {
        // Covariance series cutoffs at GL8 nodes, with P=2, and nearby points.
        let node = 0.5 * (1.0 + 0.960_289_856_497_536_3);
        check_alpha_cutoffs(&[
            -0.25 / node,
            0.25 / node,
            -0.25 / (node * node),
            0.25 / (node * node),
        ]);
    }

    #[test]
    fn sinh_ou_remainder_c2_cutoffs() {
        let mut jump = 0.0_f64;
        let node = 0.5 * (1.0 + 0.960_289_856_497_536_3);
        // E2(a) crosses 0.5 at an outer node in the second of two panels.
        let u = 0.5 * (1.0 + node);
        for scale in [u, 1.0] {
            let gamma = (1.0 / scale).sqrt();
            let argument = |g: f64| g * g * scale * 0.5;
            assert!(argument(gamma.next_down()) <= 0.5);
            assert!(argument(gamma.next_up()) > 0.5);
            let expected = oracle([0.0, 1.0, gamma], 1.0);
            for evaluate in [forward_jet, reverse_jet] {
                let low = evaluate([0.0, 1.0, gamma.next_down()], 1.0);
                let at = evaluate([0.0, 1.0, gamma], 1.0);
                let high = evaluate([0.0, 1.0, gamma.next_up()], 1.0);
                let error = jet_error(low, at).max(jet_error(at, high));
                assert!(error < 1e-14, "remainder cutoff C2 jump={error:e}");
                assert!(jet_error(at, expected) < 1e-12);
                jump = jump.max(error);
            }
        }
        println!("OU maximum C2 cutoff jump={jump:e}");
    }

    #[test]
    fn sinh_ou_decay_panel_count_c2_cutoffs() {
        let mut jump = 0.0_f64;
        // Adjacent floats spanning the adaptive P=3->4 and P=10->11 changes.
        for alpha in [1.485_630_932_465_129_8_f64, 4.995_496_149_213_886] {
            for evaluate in [forward_jet, reverse_jet] {
                let low = evaluate([alpha, 1.0, 0.3], 1.0);
                let high = evaluate([alpha.next_up(), 1.0, 0.3], 1.0);
                let error = jet_error(low, high);
                assert!(error < 1e-14, "alpha={alpha}, panel C2 jump={error:e}");
                jump = jump.max(error);
            }
        }
        println!("OU maximum decay panel-count C2 jump={jump:e}");
    }

    fn lanes(jet: Dual2<3>) -> [f64; 13] {
        let mut result = [0.0; 13];
        result[0] = jet.val;
        result[1..4].copy_from_slice(&jet.d1);
        for (row, entries) in jet.d2.iter().enumerate() {
            result[4 + 3 * row..7 + 3 * row].copy_from_slice(entries);
        }
        result
    }

    fn check_stationary_fixture(params: [f64; 3], expected: [f64; 13]) {
        // Original-integral jets from independent 90-digit GL24/GL32 quadrature.
        // Parameter order: alpha, sigma, gamma; Hessian is row-major.
        let [a, s, g] = params;
        let scalar = sinh_ou_sigma_zz(a, s, g, 0.0, 1.0);
        let [a, s, g] = std::array::from_fn(|i| Dual::<3>::variable(params[i], i));
        let first = sinh_ou_sigma_zz(a, s, g, 0.0, 1.0);
        assert!((scalar / expected[0] - 1.0).abs() < 1e-13);
        assert_eq!(scalar, first.val);
        for (actual, expected) in first.d.into_iter().zip(&expected[1..4]) {
            assert!((actual / expected - 1.0).abs() < 1e-13);
        }
        let result = forward_jet(params, 1.0);
        assert!(result.all_lanes_finite());
        assert_eq!(scalar, result.val);
        for (i, (actual, expected)) in lanes(result).into_iter().zip(expected).enumerate() {
            assert!(
                (actual / expected - 1.0).abs() < 1e-13,
                "params={params:?}, lane={i}: {actual:e} vs {expected:e}"
            );
        }
    }

    #[test]
    fn sinh_ou_stationary_alpha_1000() {
        check_stationary_fixture(
            [1000.0, 1.0, 100.0],
            [
                0.00014811127960310852,
                -1.036425016977256e-06,
                0.0017772312337472314,
                1.4810086745410143e-05,
                9.029054132897335e-09,
                -1.3917342391367207e-05,
                -1.1844492357412695e-07,
                -1.3917342391367207e-05,
                0.022510444432460096,
                0.00020733213198712865,
                -1.1844492357412695e-07,
                0.00020733213198712865,
                1.6290187175089821e-06,
            ],
        );
    }

    #[test]
    fn sinh_ou_stationary_alpha_1000_scaled_sigma() {
        check_stationary_fixture(
            [1000.0, 100.0, 1.0],
            [
                1.4811127960310853,
                -0.01036425016977256,
                0.17772312337472315,
                14.810086745410144,
                9.029054132897336e-05,
                -0.0013917342391367208,
                -0.11844492357412695,
                -0.0013917342391367208,
                0.022510444432460096,
                2.0733213198712863,
                -0.11844492357412695,
                2.0733213198712863,
                162.9018717508982,
            ],
        );
    }

    #[test]
    fn sinh_ou_stationary_alpha_10000() {
        check_stationary_fixture(
            [10000.0, 1.0, 100.0],
            [
                1.6484609782428665e-08,
                -4.120879880123793e-12,
                4.945358388676375e-08,
                1.648436432190642e-10,
                1.524633288395301e-15,
                -1.4010992840663906e-11,
                -5.769233080416322e-14,
                -1.4010992840663906e-11,
                1.3187521362146705e-07,
                8.242162973470331e-10,
                -5.769233080416322e-14,
                8.242162973470331e-10,
                3.2968536768984055e-12,
            ],
        );
    }

    #[test]
    fn sinh_ou_scaled_remainder_near_overflow() {
        // The integral and sigma jet are finite, even when unscaled E2 jets are not.
        let scalar = sinh_ou_sigma_zz(1000.0, 1.0, 1187.4342087037917, 0.0, 1.0);
        let result = sinh_ou_sigma_zz(
            Dual2::<1>::from_value(1000.0),
            Dual2::variable(1.0, 0),
            Dual2::from_value(1187.4342087037917),
            0.0,
            1.0,
        );
        assert_eq!(scalar, result.val);
        assert!(result.all_lanes_finite());
        for (actual, expected) in [result.val, result.d1[0], result.d2[0][0]]
            .into_iter()
            .zip([
                1.4986996283179012e+300,
                2.116162373284869e+303,
                2.9901293209672884e+306,
            ])
        {
            assert!((actual / expected - 1.0).abs() < 1e-13);
        }
    }

    #[test]
    fn sinh_ou_tiny_interval_above_exp_overflow() {
        // The integral and sigma jet are finite, even when unscaled E2 jets are not.
        let scalar = sinh_ou_sigma_zz(0.0, 1.0, 19748417.6581315, 0.0, 2e-12);
        let result = sinh_ou_sigma_zz(
            Dual2::<1>::from_value(0.0),
            Dual2::variable(1.0, 0),
            Dual2::from_value(19748417.6581315),
            0.0,
            2e-12,
        );
        assert_eq!(scalar, result.val);
        assert!(result.all_lanes_finite());
        for (actual, expected) in [result.val, result.d1[0], result.d2[0][0]]
            .into_iter()
            .zip([
                2.9443068786474733e+298,
                4.587252852893216e+301,
                7.151574306570583e+304,
            ])
        {
            assert!((actual / expected - 1.0).abs() < 1e-13);
        }
    }

    fn check_stationary_c2(evaluate: fn([f64; 3], f64) -> Dual2<3>, boundary: f64) {
        let low = lanes(evaluate([boundary.next_down(), 1.0, 20.0], 1.0));
        let high = lanes(evaluate([boundary.next_up(), 1.0, 20.0], 1.0));
        for (i, (low, high)) in low.into_iter().zip(high).enumerate() {
            let jump = (high - low).abs() / low.abs().max(high.abs()).max(1.0);
            assert!(jump < 1e-14, "alpha={boundary}, lane={i}, C2 jump={jump:e}");
        }
    }

    #[test]
    fn sinh_ou_stationary_split_and_phi_c2_scalar_dual() {
        for boundary in [54.0_f64, 54.5] {
            let mut results = Vec::new();
            for alpha in [boundary.next_down(), boundary.next_up()] {
                let scalar = sinh_ou_sigma_zz(alpha, 1.0, 20.0, 0.0, 1.0);
                let first = sinh_ou_sigma_zz(
                    Dual::<3>::variable(alpha, 0),
                    Dual::variable(1.0, 1),
                    Dual::variable(20.0, 2),
                    0.0,
                    1.0,
                );
                assert_eq!(first.val, scalar);
                results.push([scalar, first.d[0], first.d[1], first.d[2]]);
            }
            for (low, high) in results[0].into_iter().zip(results[1]) {
                assert!((high - low).abs() < 1e-14 * low.abs().max(high.abs()).max(1.0));
            }
        }
    }

    #[test]
    fn sinh_ou_stationary_split_and_phi_c2_dual2() {
        check_stationary_c2(forward_jet, 54.0);
        check_stationary_c2(forward_jet, 54.5);
    }

    #[test]
    fn sinh_ou_stationary_split_c2_tape() {
        check_stationary_c2(reverse_jet, 54.0);
    }

    #[test]
    fn sinh_ou_stationary_phi_c2_tape() {
        check_stationary_c2(reverse_jet, 54.5);
    }

    #[test]
    fn sinh_ou_genuine_overflow_does_not_refine_forever() {
        // Cover both the positive-kernel lower bound and overflowing final
        // head/tail scales whose local lower bound remains below f64::MAX.
        for (params, length) in [
            ([-50.0, 0.01, 10.0], 1.0),
            ([0.0, 1.0, 750.0_f64.sqrt()], 1.0),
            ([1e300, 1e-10, 6.6332495807108e161], 2e-12),
        ] {
            let [a, s, g] = params;
            assert_eq!(sinh_ou_sigma_zz(a, s, g, 0.0, length), f64::INFINITY);
        }
    }

    #[test]
    fn sinh_ou_smile_panel_count_c2_cutoff() {
        // A half-span panel first subdivides at gamma² R(L)=2; alpha=0 gives R(L)=L.
        let length = 0.25;
        let gamma = 8.0_f64.sqrt();
        assert!(gamma.next_down().powi(2) * length <= 2.0);
        assert!(gamma.next_up().powi(2) * length > 2.0);
        let expected = oracle([0.0, 1.0, gamma], length);
        let mut jump = 0.0_f64;
        for evaluate in [forward_jet, reverse_jet] {
            let low = evaluate([0.0, 1.0, gamma.next_down()], length);
            let at = evaluate([0.0, 1.0, gamma], length);
            let high = evaluate([0.0, 1.0, gamma.next_up()], length);
            let error = jet_error(low, at).max(jet_error(at, high));
            assert!(error < 1e-14, "gamma panel C2 jump={error:e}");
            assert!(jet_error(at, expected) < 1e-12);
            jump = jump.max(error);
        }
        println!("OU maximum smile panel-count C2 jump={jump:e}");
    }

    // Independent 90-digit original-kernel GL24/GL32 jets, in alpha/sigma/gamma
    // order. The large-positive-alpha oracle uses a stationary split at 96.
    const EXTREME_FIXTURES: [([f64; 4], [f64; 13]); 4] = [
        (
            [1e+300, 1e-10, 6.48074069840786e+161, 2e-12],
            [
                2.0866134021467097e+280,
                -4.3860613713123834e-17,
                8.767949515820473e+293,
                1.3522800397135468e+122,
                9.228268952e-314,
                -0.001843899365854365,
                -2.843844923517589e-175,
                -0.001843899365854365,
                3.6851683468539843e+307,
                5.684985286955751e+135,
                -2.843844923517589e-175,
                5.684985286955751e+135,
                8.765862902418326e-37,
            ],
        ),
        (
            [-300.0, 1e-130, 12.610463638592304, 1.0],
            [
                9.977010254611257e-08,
                -2.741880098756387e-07,
                2.75311997221315e+123,
                6.00864443216841e-09,
                9.237252089521275e-07,
                -9.270945399600796e+123,
                -3.003208534298413e-08,
                -9.270945399600796e+123,
                6.551687573111274e+253,
                3.012234688400526e+122,
                -3.003208534298413e-08,
                3.012234688400526e+122,
                9.592362290693972e-10,
            ],
        ),
        (
            [1e+22, 1.0, 4049691346263.3174, 2e-12],
            [
                2.6454841034926255e+300,
                -2.174587933070286e+281,
                4.3438848979347586e+303,
                1.071339408059093e+291,
                1.7918551658811728e+262,
                -3.575011980031029e+284,
                -8.817123328323695e+271,
                -3.575011980031029e+284,
                7.136992305370178e+306,
                1.7612819868490954e+294,
                -8.817123328323695e+271,
                1.7612819868490954e+294,
                4.3412394138311345e+281,
            ],
        ),
        (
            [-300.0, 1.0, 32.30577186625829, 0.01],
            [
                1.5392827579814972e+293,
                -1.797593545194467e+294,
                2.151908491616269e+296,
                6.651535629596419e+294,
                2.102372173610738e+295,
                -2.5166278791418758e+297,
                -7.7788969180340795e+295,
                -2.5166278791418758e+297,
                3.010513864244821e+299,
                9.312150064723521e+297,
                -7.7788969180340795e+295,
                9.312150064723521e+297,
                2.8763267122368156e+296,
            ],
        ),
    ];

    fn check_scaled(actual: f64, expected: f64) {
        if expected.is_infinite() {
            assert_eq!(actual, expected);
            return;
        }
        assert!(
            actual.is_finite(),
            "nonfinite result: {actual} vs {expected}"
        );
        let error = (actual - expected).abs() / expected.abs().max(1.0);
        assert!(
            error < 1e-13,
            "scaled error={error:e}: {actual:e} vs {expected:e}"
        );
    }

    fn check_extreme_first(case: usize) {
        let ([a, s, g, length], expected) = EXTREME_FIXTURES[case];
        let scalar = sinh_ou_sigma_zz(a, s, g, 0.0, length);
        let [a, s, g] = std::array::from_fn(|i| Dual::<3>::variable([a, s, g][i], i));
        let first = sinh_ou_sigma_zz(a, s, g, 0.0, length);
        check_scaled(scalar, expected[0]);
        check_scaled(first.val, expected[0]);
        for (value, expected) in first.d.into_iter().zip(&expected[1..4]) {
            check_scaled(value, *expected);
        }
    }

    fn check_extreme_curvature(case: usize, reverse: bool) {
        let ([a, s, g, length], expected) = EXTREME_FIXTURES[case];
        let result = if reverse {
            reverse_jet([a, s, g], length)
        } else {
            forward_jet([a, s, g], length)
        };
        for (actual, expected) in lanes(result).into_iter().zip(expected) {
            check_scaled(actual, expected);
        }
    }

    #[test]
    fn sinh_ou_extreme_fixtures() {
        for case in 0..EXTREME_FIXTURES.len() {
            check_extreme_first(case);
            check_extreme_curvature(case, false);
            check_extreme_curvature(case, true);
        }
    }

    #[test]
    fn sinh_ou_zero_sigma_finite_and_overflow_curvature() {
        // 90-digit I0 coefficients; the smile terms vanish through order two.
        for (alpha, curvature) in [
            (-400.0, f64::INFINITY),
            (-300.0, 1.3974149262703481e253),
            (0.0, 2.0 / 3.0),
            (1.0, 0.33618248144915663),
        ] {
            let params = [alpha, 0.0, 1e205];
            assert_eq!(sinh_ou_sigma_zz(alpha, 0.0, 1e205, 0.0, 1.0), 0.0);
            let c = Dual2::<3>::from_value;
            let inactive = sinh_ou_sigma_zz(c(alpha), c(0.0), c(1e205), 0.0, 1.0);
            assert_eq!(lanes(inactive), [0.0; 13]);
            let first = sinh_ou_sigma_zz(
                Dual::<3>::variable(alpha, 0),
                Dual::variable(0.0, 1),
                Dual::variable(1e205, 2),
                0.0,
                1.0,
            );
            assert_eq!(first.val, 0.0);
            assert_eq!(first.d, [0.0; 3]);
            for result in [forward_jet(params, 1.0), reverse_jet(params, 1.0)] {
                assert_eq!(result.val, 0.0);
                assert_eq!(result.d1, [0.0; 3]);
                for (i, row) in result.d2.iter().enumerate() {
                    for (j, &actual) in row.iter().enumerate() {
                        let expected = if i == 1 && j == 1 { curvature } else { 0.0 };
                        check_scaled(actual, expected);
                    }
                }
            }
            for slopes in [[0.0; 3], [2.0, -3.0, 1.0]] {
                let sigma = Dual2 {
                    val: 0.0,
                    d1: slopes,
                    d2: [[1.0, 2.0, 3.0], [2.0, -4.0, 5.0], [3.0, 5.0, 6.0]],
                };
                let result = sinh_ou_sigma_zz(c(alpha), sigma, c(1e205), 0.0, 1.0);
                assert_eq!(result.val, 0.0);
                assert_eq!(result.d1, [0.0; 3]);
                for (i, row) in result.d2.iter().enumerate() {
                    for (j, &actual) in row.iter().enumerate() {
                        let expected = if slopes[i] == 0.0 || slopes[j] == 0.0 {
                            0.0
                        } else {
                            curvature * slopes[i] * slopes[j]
                        };
                        check_scaled(actual, expected);
                    }
                }
            }
            for slope in [0.0, 2.0] {
                let guard = TapeScope::guard_with_hessian();
                let root = TapeScope::with_active(|t| t.input(0.0));
                let sigma = root * root + root * slope;
                let result = sinh_ou_sigma_zz(
                    TapeVar::from_f64(alpha),
                    sigma,
                    TapeVar::from_f64(1e205),
                    0.0,
                    1.0,
                );
                let (value, gradient, hessian) = guard
                    .stop()
                    .unwrap()
                    .value_grad_and_hessian(&result, &[root]);
                assert_eq!(value, 0.0);
                assert_eq!(gradient, [0.0]);
                let expected = if slope == 0.0 {
                    0.0
                } else {
                    curvature * slope * slope
                };
                check_scaled(hessian[0][0], expected);
            }
        }
    }

    fn check_c2_all_backends(params: [f64; 3], length: f64, axis: usize) {
        let mut low = params;
        let mut high = params;
        low[axis] = params[axis].next_down();
        high[axis] = params[axis].next_up();
        for evaluate in [forward_jet, reverse_jet] {
            let low_jet = lanes(evaluate(low, length));
            let high_jet = lanes(evaluate(high, length));
            for (i, (lo, hi)) in low_jet.into_iter().zip(high_jet).enumerate() {
                assert!(lo.is_finite() && hi.is_finite());
                let jump = (lo - hi).abs() / lo.abs().max(hi.abs()).max(1.0);
                assert!(
                    jump < 1e-14,
                    "params={params:?}, L={length}, lane={i}, jump={jump:e}"
                );
            }
        }
        let first = |p: [f64; 3]| {
            let [a, s, g] = std::array::from_fn(|i| Dual::<3>::variable(p[i], i));
            let result = sinh_ou_sigma_zz(a, s, g, 0.0, length);
            let scalar = sinh_ou_sigma_zz(p[0], p[1], p[2], 0.0, length);
            assert!((result.val - scalar).abs() < 1e-15 * scalar.abs().max(1.0));
            let [a, s, g] = p.map(Dual::<3>::from_value);
            assert_eq!(result.val, sinh_ou_sigma_zz(a, s, g, 0.0, length).val);
            [scalar, result.d[0], result.d[1], result.d[2]]
        };
        for (lo, hi) in first(low).into_iter().zip(first(high)) {
            assert!(lo.is_finite() && hi.is_finite());
            assert!((lo - hi).abs() < 1e-14 * lo.abs().max(hi.abs()).max(1.0));
        }
    }

    #[test]
    fn sinh_ou_leading_positive_asymptote_c2() {
        check_c2_all_backends([64.0, 1.0, 20.0], 1.0, 0);
    }

    #[test]
    fn sinh_ou_leading_negative_rescale_c2() {
        check_c2_all_backends([-44.0 / 2e-12, 1e-20, 0.3], 2e-12, 0);
    }

    #[test]
    fn sinh_ou_covariance_negative_rescale_c2() {
        check_c2_all_backends([-20.0 / 1e-6, 1e-10, 0.3], 1e-6, 0);
    }

    #[test]
    fn sinh_ou_tail_asymptote_c2() {
        check_c2_all_backends([118.0, 1.0, 20.0], 1.0, 0);
    }

    #[test]
    fn sinh_ou_head_shift_c2() {
        check_c2_all_backends([0.0, 1.0, 4e6], 2e-12, 2);
    }
    #[test]
    fn sinh_ou_tail_shift_c2() {
        check_c2_all_backends([1e22, 1.0, 8e11], 2e-12, 2);
    }
    // Rounded 90-digit binary-input references from the independent positive-kernel
    // audit. Unlike a unit-floor norm, this checks tiny normal lanes relatively.
    const RELATIVE_FIXTURES: [([f64; 4], [f64; 13]); 8] = [
        // SUBNORMAL_SIGMA
        (
            [1.0, 1e-310, 0.0, 1e+307],
            [
                1e-313,
                -2e-313,
                0.001999999999999994,
                0.0,
                6e-313,
                -0.003999999999999988,
                0.0,
                -0.003999999999999988,
                2e+307,
                0.0,
                0.0,
                0.0,
                0.0,
            ],
        ),
        // TINY_SIGMA
        (
            [1e+22, 1e-200, 0.0, 1e+200],
            [
                1e-244,
                -2e-266,
                2e-44,
                0.0,
                5.999999999999999e-288,
                -4e-66,
                0.0,
                -4e-66,
                2e+156,
                0.0,
                0.0,
                0.0,
                0.0,
            ],
        ),
        // GROWING_TINY_SIGMA
        (
            [-300.0, 1e-200, 0.0, 1.0],
            [
                6.98707463135174e-148,
                -1.3904278516389963e-147,
                1.397414926270348e+53,
                0.0,
                2.766974715010374e-147,
                -2.7808557032779924e+53,
                0.0,
                -2.7808557032779924e+53,
                1.3974149262703481e+253,
                0.0,
                0.0,
                0.0,
                2.929152714244743e-290,
            ],
        ),
        // ALPHA_ZERO_NONZERO
        (
            [0.0, 1e-200, 1e+150, 1e+100],
            [
                6.332857035296884e-101,
                -0.8031023699784324,
                2.1001428894109346e+100,
                8.335714823515576e-251,
                1.5106585373858725e+100,
                -3.365106208599295e+200,
                -1.75890146864243e-150,
                -3.365106208599295e+200,
                6.612254477088e+300,
                4.512111587677066e-50,
                -1.75890146864243e-150,
                4.512111587677066e-50,
                0.0,
            ],
        ),
        // TINY_GAMMA
        (
            [1e+150, 1e+150, 1e-300, 1.0],
            [
                1.0, -2e-150, 2e-150, 1e-150, 6e-300, -4e-300, -3e-300, -4e-300, 2e-300, 4e-300,
                -3e-300, 4e-300, 1e+150,
            ],
        ),
        // SUBNORMAL_GAMMA
        (
            [1e+150, 1e+150, 5e-324, 1.0],
            [
                1.0,
                -2e-150,
                2e-150,
                4.940656458412465e-174,
                6e-300,
                -4e-300,
                -1.5e-323,
                -4e-300,
                2e-300,
                2e-323,
                -1.5e-323,
                2e-323,
                1e+150,
            ],
        ),
        // LARGE_SIGMA
        (
            [1e+150, 1e+170, 0.0, 1.0],
            [
                1.0000000000000002e+40,
                -2.0000000000000004e-110,
                2e-130,
                0.0,
                6.000000000000001e-260,
                -4.0000000000000003e-280,
                0.0,
                -4.0000000000000003e-280,
                2e-300,
                0.0,
                0.0,
                0.0,
                1e+230,
            ],
        ),
        // CUTOFF
        (
            [0.0, 1e+150, 0.0, 1e-150],
            [
                3.3333333333333334e-151,
                -2.5e-301,
                6.666666666666667e-301,
                0.0,
                0.0,
                -0.0,
                0.0,
                -0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.41666666666666663,
            ],
        ),
    ];

    fn relative_lane(actual: f64, expected: f64) {
        assert!(actual.is_finite(), "nonfinite {actual} vs {expected:e}");
        let tolerance = (2e-14 * expected.abs()).max(f64::from_bits(1));
        assert!(
            (actual - expected).abs() <= tolerance,
            "relative lane: {actual:e} vs {expected:e}"
        );
        if expected != 0.0 {
            assert_ne!(actual, 0.0, "false zero: {expected:e}");
        }
    }

    #[test]
    fn sinh_ou_relative_fixtures() {
        for ([a, s, g, length], expected) in RELATIVE_FIXTURES {
            let p = [a, s, g];
            relative_lane(sinh_ou_sigma_zz(a, s, g, 0.0, length), expected[0]);
            let [a, s, g] = std::array::from_fn(|i| Dual::<3>::variable(p[i], i));
            let first = sinh_ou_sigma_zz(a, s, g, 0.0, length);
            for (v, r) in [first.val, first.d[0], first.d[1], first.d[2]]
                .into_iter()
                .zip(expected)
            {
                relative_lane(v, r);
            }
            for evaluate in [forward_jet, reverse_jet] {
                let actual = evaluate(p, length);
                for (v, r) in lanes(actual).into_iter().zip(expected) {
                    relative_lane(v, r);
                }
                for i in 0..3 {
                    for j in 0..3 {
                        assert_eq!(actual.d2[i][j], actual.d2[j][i]);
                    }
                }
            }
        }
    }

    fn composed_jet(
        p: [f64; 3],
        length: f64,
        a: [[f64; 3]; 3],
        b: [[[f64; 3]; 3]; 3],
        reverse: bool,
    ) -> Dual2<3> {
        if !reverse {
            let [alpha, sigma, gamma] = std::array::from_fn(|k| Dual2 {
                val: p[k],
                d1: a[k],
                d2: b[k],
            });
            return sinh_ou_sigma_zz(alpha, sigma, gamma, 0.0, length);
        }
        let guard = TapeScope::guard_with_hessian();
        let roots = TapeScope::with_active(|t| [t.input(0.0), t.input(0.0), t.input(0.0)]);
        let input: [TapeVar; 3] = std::array::from_fn(|k| {
            let mut z = TapeVar::from_f64(p[k]);
            for i in 0..3 {
                if a[k][i] != 0.0 {
                    z += roots[i] * a[k][i];
                }
                for j in 0..3 {
                    if b[k][i][j] != 0.0 {
                        z += (roots[i] * roots[j]) * (0.5 * b[k][i][j]);
                    }
                }
            }
            z
        });
        let before = TapeScope::with_active(|t| t.ops.len());
        let result = sinh_ou_sigma_zz(input[0], input[1], input[2], 0.0, length);
        let active = a
            .iter()
            .flatten()
            .chain(b.iter().flatten().flatten())
            .any(|x| *x != 0.0);
        assert_eq!(
            TapeScope::with_active(|t| t.ops.len()) - before,
            usize::from(active)
        );
        let tape = guard.stop().unwrap();
        let (val, g, h) = tape.value_grad_and_hessian(&result, &roots);
        let first = tape.gradient_from(result);
        for i in 0..3 {
            assert_eq!(first.gradient(roots[i]), g[i]);
        }
        Dual2 {
            val,
            d1: std::array::from_fn(|i| g[i]),
            d2: std::array::from_fn(|i| std::array::from_fn(|j| h[i][j])),
        }
    }

    fn closure_seeds(p: [f64; 3], mode: usize) -> ([[f64; 3]; 3], [[[f64; 3]; 3]; 3]) {
        let mut a = [[0.0; 3]; 3];
        let mut b = [[[0.0; 3]; 3]; 3];
        if mode == 2 || mode == 3 {
            if mode == 2 {
                a = [[2.0, -0.75, 0.25], [0.5, -1.5, 0.25], [-0.25, 0.5, 1.25]];
            }
            b = std::array::from_fn(|k| {
                std::array::from_fn(|i| {
                    std::array::from_fn(|j| ((k + 1) * (i + 1) * (j + 1)) as f64 / 8.0)
                })
            });
        } else {
            for k in 0..3 {
                let q = if p[k] == 0.0 { 1.0 } else { p[k] };
                a[k][k] = q;
                if mode == 5 {
                    b[k][k][k] = q * 0.5;
                }
            }
        }
        (a, b)
    }

    fn check_composed_lanes(
        p: [f64; 3],
        length: f64,
        a: [[f64; 3]; 3],
        b: [[[f64; 3]; 3]; 3],
        expected: [f64; 13],
    ) {
        relative_lane(sinh_ou_sigma_zz(p[0], p[1], p[2], 0.0, length), expected[0]);
        let input: [Dual<3>; 3] = std::array::from_fn(|k| Dual { val: p[k], d: a[k] });
        let first = sinh_ou_sigma_zz(input[0], input[1], input[2], 0.0, length);
        for (v, r) in [first.val, first.d[0], first.d[1], first.d[2]]
            .into_iter()
            .zip(expected)
        {
            relative_lane(v, r);
        }
        for reverse in [false, true] {
            let result = composed_jet(p, length, a, b, reverse);
            for (v, r) in lanes(result).into_iter().zip(expected) {
                relative_lane(v, r);
            }
            for i in 0..3 {
                for j in 0..3 {
                    assert_eq!(result.d2[i][j], result.d2[j][i]);
                }
            }
        }
    }

    fn check_near_null_direction(
        p: [f64; 3],
        length: f64,
        a0: [f64; 3],
        expected: [f64; 2],
        curvatures: &[([f64; 3], f64)],
        errors: &mut Vec<String>,
    ) {
        let a = a0.map(|slope| [slope, 0.0, 0.0]);
        let input: [Dual<3>; 3] = std::array::from_fn(|k| Dual { val: p[k], d: a[k] });
        let first = sinh_ou_sigma_zz(input[0], input[1], input[2], 0.0, length);

        // Independent zero-valued roots let the curvature cases share one
        // primitive. Each three-root extraction fixes the other case at zero.
        let count = curvatures.len();
        let guard = TapeScope::guard_with_hessian();
        let roots: Vec<_> =
            TapeScope::with_active(|t| (0..count + 2).map(|_| t.input(0.0)).collect());
        let mut z = roots[0];
        for &root in &roots[1..count] {
            z += root;
        }
        let before = TapeScope::with_active(|t| t.len());
        for _ in 0..257 {
            z = z + 0.0;
        }
        assert_eq!(TapeScope::with_active(|t| t.len()) - before, 257);
        let input: [TapeVar; 3] = std::array::from_fn(|k| {
            let mut input = TapeVar::from_f64(p[k]);
            if a0[k] != 0.0 {
                input += z * a0[k];
            }
            for (&root, (b0, _)) in roots.iter().zip(curvatures) {
                if b0[k] != 0.0 {
                    input += root * root * (0.5 * b0[k]);
                }
            }
            input
        });
        TapeScope::set_mark();
        let result = sinh_ou_sigma_zz(input[0], input[1], input[2], 0.0, length);
        let mut tape = guard.stop().unwrap();
        assert_eq!(tape.len() - tape.mark(), 1);
        let (value, gradient, hessian) = tape.value_grad_and_hessian(&result, &roots);
        let adjoints = tape.gradient_from(result);
        let mut full = vec![0.0; tape.len()];
        full[result.idx as usize] = 1.0;
        tape.propagate_range(&mut full, tape.len(), 0);
        let mut split = vec![0.0; tape.len()];
        split[result.idx as usize] = 1.0;
        tape.propagate_to_mark(&mut split);
        tape.propagate_mark_to_start(&mut split);
        tape.clear();
        assert!(tape.is_empty());

        for (case, &(b0, expected_hessian)) in curvatures.iter().enumerate() {
            let b = b0.map(|curvature| [[curvature, 0.0, 0.0], [0.0; 3], [0.0; 3]]);
            let input: [Dual2<3>; 3] = std::array::from_fn(|k| Dual2 {
                val: p[k],
                d1: a[k],
                d2: b[k],
            });
            let second = sinh_ou_sigma_zz(input[0], input[1], input[2], 0.0, length);
            for primal in [second.val, result.val, value] {
                assert_eq!(primal.to_bits(), first.val.to_bits());
            }
            // Exercise every witness/path before failing on an unrepaired kernel.
            let mut check = |backend: &str, lane: usize, actual: f64, expected: f64| {
                let relative = ((actual - expected) / expected).abs();
                let valid = if lane == 0 || expected == 0.0 {
                    actual.to_bits() == expected.to_bits()
                } else {
                    relative < 1e-12
                };
                if !actual.is_finite() || !valid {
                    errors.push(format!(
                        "p={p:?}, L={length}, B00={b0:?}: {backend} lane {lane}: {actual:.17e} vs {expected:.17e}, relative error {relative:.12e}",
                    ));
                }
            };
            check("Dual", 0, first.val, expected[0]);
            let columns = [case, count, count + 1];
            for (i, k) in columns.into_iter().enumerate() {
                for (backend, actual) in [
                    ("Dual", first.d[i]),
                    ("Dual2", second.d1[i]),
                    ("value_grad_and_hessian", gradient[k]),
                    ("gradient_from", adjoints.gradient(roots[k])),
                    ("propagate_range", full[roots[k].idx as usize]),
                    ("split checkpoint", split[roots[k].idx as usize]),
                ] {
                    assert_eq!(actual.to_bits(), gradient[k].to_bits(), "{backend}");
                    check(
                        backend,
                        1 + i,
                        actual,
                        if i == 0 { expected[1] } else { 0.0 },
                    );
                }
                for (j, l) in columns.into_iter().enumerate() {
                    for (backend, actual) in [
                        ("Dual2", second.d2[i][j]),
                        ("value_grad_and_hessian", hessian[k][l]),
                    ] {
                        check(
                            backend,
                            4 + 3 * i + j,
                            actual,
                            if i == 0 && j == 0 {
                                expected_hessian
                            } else {
                                0.0
                            },
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn sinh_ou_near_null_composed_directional_gradients() {
        // Original double-integral jets: mpmath at 180 digits, exact Fraction
        // binary64 inputs/seeds, independent GL48/GL64 agreement below 1e-50.
        // a10 rounds -V_alpha/V_sigma; only J0 and H00 are nonzero.
        let mut errors = Vec::new();
        for (p, a10, b00, expected) in [
            // E2: c > 0.5, x < 2; the original 56-bit cancellation witness.
            (
                [1.9999999999999998, 1.0, 1.4273453403880745],
                0.23853026140338277,
                0.0,
                [
                    0.14631432848386014,
                    -1.0464026984546772e-18,
                    -0.0020881716994190025,
                ],
            ),
            // E9: c < 0.5, retained_smile, x < 2.
            (
                [1.9999999999999998, 1.0, 1.4273453403880745_f64.next_down()],
                0.23853026140338277,
                0.0,
                [
                    0.1463143284838601,
                    -2.8877882992026276e-18,
                    -0.0020881716994190025,
                ],
            ),
            // E2: c > 0.5, x > 2.
            (
                [2.0_f64.next_up(), 1.0, 1.4273453403880747],
                0.23853026140338274,
                0.0,
                [
                    0.14631432848386008,
                    1.7750489964698187e-18,
                    -0.002088171699419001,
                ],
            ),
            // Stationary: x > 54, c_inf >= 0.5, B[0][0][0] = 0.5.
            (
                [60.0, 10.0, 1.2],
                0.12016821484378681,
                0.5,
                [
                    0.08964990442598697,
                    -1.5911455126909312e-19,
                    -0.0023400563606608966,
                ],
            ),
        ] {
            let expected: [f64; 3] = expected;
            let scalar = sinh_ou_sigma_zz(p[0], p[1], p[2], 0.0, 1.0);
            assert_eq!(scalar.to_bits(), expected[0].to_bits());
            check_near_null_direction(
                p,
                1.0,
                [1.0, a10, 0.0],
                [expected[0], expected[1]],
                &[([b00, 0.0, 0.0], expected[2])],
                &mut errors,
            );
        }
        assert!(errors.is_empty(), "{}", errors.join("\n"));
    }

    #[test]
    fn sinh_ou_near_null_half_alpha_and_long_horizon_composed_gradients() {
        // Original double-integral exponential series, analytically differentiated
        // at 180 mpmath digits with Fraction-exact binary64 inputs and seeds.
        // References: V, J0, straight H00, curved H00; only column zero is seeded.
        let mut errors = Vec::new();
        for (p, a0, [value, gradient, straight_hessian, curved_hessian]) in [
            // A: E2, c > 0.5; 57.86-bit cancellation.
            (
                [0.5000000000000008, 1.0, 0.8893752601881076],
                [1.0, 0.0, 1.1424710443045472],
                [
                    0.3311789762159602,
                    -1.158760754278322e-18,
                    0.1238501016507394,
                    -0.07340707370801033,
                ],
            ),
            // B: E9, c < 0.5; 57.51-bit cancellation.
            (
                [0.500000000000002, 1.0, 0.889375260188106],
                [1.0, 0.3368550537018126, 0.0],
                [
                    0.3311789762159594,
                    1.4742982894821723e-18,
                    -0.030900199744351816,
                    -0.22815737510310088,
                ],
            ),
            // C: E9; largest relative error in the half-alpha witnesses.
            (
                [0.500000000000002, 1.0, 0.8893752601881072],
                [1.0, 0.0, 1.1424710443045478],
                [
                    0.3311789762159597,
                    -5.535465248956689e-19,
                    0.1238501016507396,
                    -0.07340707370800975,
                ],
            ),
            // D: E2; largest ULP error in the half-alpha witnesses.
            (
                [0.5000000000000008, 1.0, 0.889375260188108],
                [1.0, 0.0, 1.142471044304547],
                [
                    0.33117897621596026,
                    -7.266104544851825e-19,
                    0.12385010165073926,
                    -0.07340707370801054,
                ],
            ),
        ] {
            check_near_null_direction(
                p,
                1.0,
                a0,
                [value, gradient],
                &[
                    ([0.0; 3], straight_hessian),
                    ([0.5, -0.125, 0.25], curved_hessian),
                ],
                &mut errors,
            );
        }
        // E2, c > 0.5, x = alpha L > 2, 1/alpha ~ 4; 55.05-bit cancellation.
        // The binary64 sigma seed rounds the independent oracle's -V_alpha/V_sigma.
        check_near_null_direction(
            [0.2500000000000004, 0.5, 1.0033860946347153],
            10.0,
            [1.0, 1.0733757213301054, 0.0],
            [28.98071036039594, 4.841480651854202e-15],
            &[([0.5, -0.125, 0.25], -117.15042592795007)],
            &mut errors,
        );
        assert!(errors.is_empty(), "{}", errors.join("\n"));
    }

    #[test]
    fn sinh_ou_composed_subnormal_relative_curvature() {
        let p = [1.0, 1e-310, 0.0];
        for mode in [4, 5] {
            let (a, b) = closure_seeds(p, mode);
            let (aa, ss) = if mode == 4 {
                (6e-313, 2e-313)
            } else {
                (5e-313, 3e-313)
            };
            check_composed_lanes(
                p,
                1e307,
                a,
                b,
                [
                    1e-313, -2e-313, 2e-313, 0.0, aa, -4e-313, 0.0, -4e-313, ss, 0.0, 0.0, 0.0, 0.0,
                ],
            );
        }
    }

    #[test]
    fn sinh_ou_composed_large_alpha_relative_curvature() {
        let p = [1e300, 1e150, 0.0];
        for mode in [4, 5] {
            let (a, b) = closure_seeds(p, mode);
            let (aa, ss) = if mode == 4 {
                (6e-300, 2e-300)
            } else {
                (5e-300, 3e-300)
            };
            check_composed_lanes(
                p,
                1.0,
                a,
                b,
                [
                    1e-300, -2e-300, 2e-300, 0.0, aa, -4e-300, 0.0, -4e-300, ss, 0.0, 0.0, 0.0,
                    1e-300,
                ],
            );
        }
    }

    #[test]
    fn sinh_ou_composed_short_interval_mixed_symmetry() {
        let p = [0.0, 1e150, 0.0];
        for mode in [4, 5] {
            let (a, b) = closure_seeds(p, mode);
            let (aa, ss) = if mode == 4 {
                (0.0, 6.666666666666667e-151)
            } else {
                (-1.25e-301, 1e-150)
            };
            check_composed_lanes(
                p,
                1e-150,
                a,
                b,
                [
                    3.3333333333333334e-151,
                    -2.5e-301,
                    6.666666666666667e-151,
                    0.0,
                    aa,
                    -5e-301,
                    0.0,
                    -5e-301,
                    ss,
                    0.0,
                    0.0,
                    0.0,
                    0.41666666666666663,
                ],
            );
        }
    }

    #[test]
    fn sinh_ou_composed_curvature_only_subnormal_rounding() {
        let tiny = f64::from_bits(1);
        let p = [0.0, tiny, 0.0];
        let (a, b) = closure_seeds(p, 3);
        // H11 = (2/3)*min_subnormal, rounded only after seed composition.
        check_composed_lanes(
            p,
            1.0,
            a,
            b,
            [
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, tiny, tiny, 0.0, tiny, tiny,
            ],
        );
    }

    fn dense_stationary_residual(gamma: f64, direction: Option<[f64; 3]>, reverse: bool) {
        // Analytic stationary/endpoint jets composed at 800 decimal digits.
        let p = [1e150, 1e150, gamma];
        let gradient = if gamma == 0.0 {
            3.75e-301
        } else {
            gamma.signum() * 6.175820573015582e-174
        };
        let expected = [
            1.0,
            -3e-150,
            -1.5e-150,
            gradient,
            6.25e148,
            -1.25e149,
            -3.125e149,
            -1.25e149,
            2.5e149,
            6.25e149,
            -3.125e149,
            6.25e149,
            1.5624999999999999e150,
        ];
        let (a, b) = closure_seeds(p, 2);
        if let Some(v) = direction {
            // Six exact directional contractions recover the full symmetric
            // Hessian, without one long three-root reverse sweep per test.
            let mut slopes = [[0.0; 3]; 3];
            let mut curvatures = [[[0.0; 3]; 3]; 3];
            let mut grad = 0.0;
            let mut hess = 0.0;
            for i in 0..3 {
                grad += v[i] * expected[1 + i];
                for j in 0..3 {
                    hess += v[i] * v[j] * expected[4 + 3 * i + j];
                }
                for k in 0..3 {
                    slopes[k][0] += a[k][i] * v[i];
                    for j in 0..3 {
                        curvatures[k][0][0] += b[k][i][j] * v[i] * v[j];
                    }
                }
            }
            if !reverse {
                let first: [Dual<3>; 3] = std::array::from_fn(|k| Dual {
                    val: p[k],
                    d: slopes[k],
                });
                let first = sinh_ou_sigma_zz(first[0], first[1], first[2], 0.0, 1.0);
                relative_lane(first.d[0], grad);
                assert_eq!(first.val, sinh_ou_sigma_zz(p[0], p[1], p[2], 0.0, 1.0));
            }
            let result = composed_jet(p, 1.0, slopes, curvatures, reverse);
            relative_lane(result.val, expected[0]);
            relative_lane(result.d1[0], grad);
            relative_lane(result.d2[0][0], hess);
        } else {
            check_composed_lanes(p, 1.0, a, b, expected);
        }
    }

    #[test]
    fn sinh_ou_dense_stationary_residuals() {
        dense_stationary_residual(0.0, None, false);
        for sign in [1.0, -1.0] {
            for reverse in [false, true] {
                for direction in [
                    [1.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0],
                    [0.0, 0.0, 1.0],
                    [1.0, 1.0, 0.0],
                    [1.0, 0.0, 1.0],
                    [0.0, 1.0, 1.0],
                ] {
                    dense_stationary_residual(sign * f64::from_bits(1), Some(direction), reverse);
                }
            }
        }
    }

    #[test]
    fn sinh_ou_stationary_homogeneous_second_order() {
        // Along alpha == sigma the stationary term is exactly constant;
        // the surviving derivatives come solely from -3/(2*alpha).
        check_composed_lanes(
            [1e100, 1e100, 0.0],
            1.0,
            [[1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0; 3]],
            [[[0.0; 3]; 3]; 3],
            [
                1.0, 1.5e-200, 0.0, 0.0, -3e-300, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            ],
        );
    }

    #[test]
    fn sinh_ou_tiny_alpha_halfway_rounding() {
        let tiny = f64::from_bits(1);
        // Exact rational Taylor coefficients decide the side of each midpoint.
        for (p, mode, expected) in [
            (
                [-1e-32, (3.0 * tiny), 0.0],
                2,
                [
                    0.0,
                    tiny,
                    -(3.0 * tiny),
                    tiny,
                    0.16666666666666666,
                    -0.5,
                    0.08333333333333333,
                    -0.5,
                    1.5,
                    -0.25,
                    0.08333333333333333,
                    -0.25,
                    0.041666666666666664,
                ],
            ),
            (
                [-1e-40, tiny, 0.0],
                3,
                [
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    tiny,
                    0.0,
                    tiny,
                    tiny,
                    tiny,
                    tiny,
                    (2.0 * tiny),
                ],
            ),
            (
                [-tiny, tiny, 0.0],
                1,
                [
                    0.0,
                    -0.0,
                    tiny,
                    0.0,
                    0.0,
                    -tiny,
                    0.0,
                    -tiny,
                    0.6666666666666666,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                ],
            ),
            (
                [0.0, -tiny, 0.0],
                3,
                [
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    -0.0,
                    -0.0,
                    -tiny,
                    -0.0,
                    -tiny,
                    -tiny,
                    -tiny,
                    -tiny,
                    -(2.0 * tiny),
                ],
            ),
            (
                [0.0, tiny, 0.0],
                3,
                [
                    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, tiny, tiny, 0.0, tiny, tiny,
                ],
            ),
        ] {
            let (mut a, b) = closure_seeds(p, mode);
            if mode == 1 {
                a = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
            }
            check_composed_lanes(p, 1.0, a, b, expected);
            for reverse in [false, true] {
                assert_eq!(lanes(composed_jet(p, 1.0, a, b, reverse)), expected);
            }
            let input: [Dual<3>; 3] = std::array::from_fn(|k| Dual { val: p[k], d: a[k] });
            let first = sinh_ou_sigma_zz(input[0], input[1], input[2], 0.0, 1.0);
            assert_eq!(first.d, [expected[1], expected[2], expected[3]]);
        }
    }

    fn within_ulps(actual: f64, expected: f64, tolerance: u64) {
        assert!(actual.is_finite() && expected.is_finite());
        assert_eq!(actual.is_sign_negative(), expected.is_sign_negative());
        assert!(
            actual.to_bits().abs_diff(expected.to_bits()) <= tolerance,
            "{actual:.17e} != {expected:.17e} ({tolerance} ULP)"
        );
    }

    #[test]
    fn sinh_ou_stationary_curved_seed_transients() {
        // q=1+z+z² cancels both 1 and -3/(2*x*q), leaving only the
        // finite-interval transient: 2*(sigma/alpha)²*x*(e^-x-e^-2x).
        for (alpha, sigma, hessian) in [
            (100.0, 100.0, 7.440151952041672e-42),
            (100.0, 300.0, 6.696136756837505e-41),
            (80.0, 80.0, 2.8877622205526643e-33),
            (81.0, 81.0, 1.075627706332079e-33),
            (200.0, 200.0, 5.53558610694695e-85),
            (700.0, 700.0, 1.380_354_716_126_368e-301),
        ] {
            let p = [alpha, sigma, 0.0];
            let a = [[alpha, 0.0, 0.0], [sigma, 0.0, 0.0], [0.0; 3]];
            let mut b = [[[0.0; 3]; 3]; 3];
            b[0][0][0] = 2.0 * alpha;
            b[1][0][0] = 2.0 * sigma;
            let input: [Dual<3>; 3] = std::array::from_fn(|k| Dual { val: p[k], d: a[k] });
            let first = sinh_ou_sigma_zz(input[0], input[1], input[2], 0.0, 1.0);
            let gradient = (sigma / alpha).powi(2) * (1.5 / alpha);
            within_ulps(first.d[0], gradient, 2);
            assert_eq!(first.val, sinh_ou_sigma_zz(alpha, sigma, 0.0, 0.0, 1.0));
            for reverse in [false, true] {
                let result = composed_jet(p, 1.0, a, b, reverse);
                assert_eq!(result.val, first.val);
                assert_eq!(result.d1, first.d);
                within_ulps(result.d2[0][0], hessian, 2);
            }
        }
    }

    #[test]
    fn sinh_ou_stationary_bulk_endpoint_cancellation() {
        // This curvature-only seed cancels the bulk against the endpoint,
        // rather than annihilating each monomial separately.
        for (alpha, expected) in [
            (100.0, -2.9611804769125854e-41),
            (700.0, -5.517474993887968e-301),
        ] {
            let mut b = [[[0.0; 3]; 3]; 3];
            b[0][0][0] = 2.0 * alpha * (2.0 * alpha - 3.0);
            b[1][0][0] = alpha * (4.0 * alpha - 9.0);
            for reverse in [false, true] {
                let result = composed_jet([alpha, alpha, 0.0], 1.0, [[0.0; 3]; 3], b, reverse);
                within_ulps(result.d2[0][0], expected, 2);
            }
        }
    }

    #[test]
    fn sinh_ou_stationary_wide_transient_seed() {
        // exp(-1000) underflows before composition, but its curvature does not.
        let slope = 1000.0 * 2.0_f64.powi(300);
        let a = [[slope, 0.0, 0.0], [slope, 0.0, 0.0], [0.0; 3]];
        let mut b = [[[0.0; 3]; 3]; 3];
        b[0][0][0] = 2000.0 * 2.0_f64.powi(600);
        b[1][0][0] = b[0][0][0];
        for reverse in [false, true] {
            let result = composed_jet([1000.0, 1000.0, 0.0], 1.0, a, b, reverse);
            within_ulps(result.d2[0][0], 4.212554094476294e-251, 2);
        }
    }

    #[test]
    fn sinh_ou_stationary_curved_seed_handoffs() {
        for center in [2.0_f64, 80.0] {
            let mut results = Vec::new();
            for x in [center.next_down(), center, center.next_up()] {
                let p = [x, x, 0.0];
                let a = [[x, 0.0, 0.0], [x, 0.0, 0.0], [0.0; 3]];
                let mut b = [[[0.0; 3]; 3]; 3];
                b[0][0][0] = 2.0 * x;
                b[1][0][0] = 2.0 * x;
                for reverse in [false, true] {
                    let result = composed_jet(p, 1.0, a, b, reverse);
                    within_ulps(
                        result.d2[0][0],
                        2.0 * x * ((-x).exp() - (-2.0 * x).exp()),
                        2,
                    );
                    results.push(result);
                }
            }
            assert!(jet_error(results[0], results[4]) < 1e-14);
            assert!(jet_error(results[1], results[5]) < 1e-14);
        }
    }

    fn sixth_smile_cancellation(exponent: i32, hessian: f64) {
        let gamma = 2.0_f64.powi(exponent);
        let a = [[0.0; 3], [271.0, 0.0, 0.0], [0.0; 3]];
        let mut b = [[[0.0; 3]; 3]; 3];
        b[0][0][0] = 11056800.0;
        b[1][0][0] = 4072859.0;
        b[2][0][0] = -183196.0 * gamma;
        // Exact Fraction contraction: n=0,1,2 vanish, then
        // H=(2883169/840)*gamma^6+(2556343/1120)*gamma^8+... .
        for reverse in [false, true] {
            let result = composed_jet([0.0, 1.0, gamma], 1.0, a, b, reverse);
            within_ulps(result.d2[0][0], hessian, 2);
        }
    }

    #[test]
    fn sinh_ou_sixth_smile_cancellations() {
        for (exponent, hessian) in [
            (-32, 5.468039538485525e-55),
            (-30, 2.239708994963671e-51),
            (-34, 1.3349705904505677e-58),
            (-35, 2.085_891_547_579_012e-60),
            (-40, 1.9426378864599504e-69),
            (-80, 1.0994940791344697e-141),
            (-160, 3.522_045_614_542_452e-286),
        ] {
            sixth_smile_cancellation(exponent, hessian);
        }
    }

    fn mixed_smile_cancellation(p: [f64; 3], a: [[f64; 3]; 3], mixed: [f64; 3], expected: f64) {
        let mut b = [[[0.0; 3]; 3]; 3];
        for k in 0..3 {
            b[k][0][1] = mixed[k];
            b[k][1][0] = mixed[k];
        }
        let input: [Dual<3>; 3] = std::array::from_fn(|k| Dual { val: p[k], d: a[k] });
        let first = sinh_ou_sigma_zz(input[0], input[1], input[2], 0.0, 1.0);
        assert_eq!(first.val, sinh_ou_sigma_zz(p[0], p[1], p[2], 0.0, 1.0));
        for reverse in [false, true] {
            let result = composed_jet(p, 1.0, a, b, reverse);
            assert_eq!(result.val, first.val);
            assert_eq!(result.d1, first.d);
            assert_eq!(result.d2[0][1], result.d2[1][0]);
            relative_lane(result.d2[0][1], expected);
        }
    }

    fn eighth_smile_cancellation(alpha: f64, gamma: f64, expected: [f64; 4], backend: usize) {
        // Exact Fraction contraction annihilates n=0..3 at alpha=0.
        // Decimal-gamma targets include rounding of the actual seed products.
        let p = [alpha, 1.0, gamma];
        let a = [
            [2.0, 218400.0, 0.0],
            [2.0, 857067.0, 0.0],
            [-gamma, -613518.0 * gamma, 0.0],
        ];
        if backend == 0 {
            let input: [Dual<3>; 3] = std::array::from_fn(|k| Dual { val: p[k], d: a[k] });
            let first = sinh_ou_sigma_zz(input[0], input[1], input[2], 0.0, 1.0);
            assert_eq!(first.val, sinh_ou_sigma_zz(alpha, 1.0, gamma, 0.0, 1.0));
            for (actual, target) in [first.val, first.d[0], first.d[1]]
                .into_iter()
                .zip(expected)
            {
                within_ulps(actual, target, 1);
            }
        } else {
            let mut b = [[[0.0; 3]; 3]; 3];
            for (k, c) in [676836.0, 0.0, 1697302.0 * gamma].into_iter().enumerate() {
                b[k][0][1] = c;
                b[k][1][0] = c;
            }
            let result = composed_jet(p, 1.0, a, b, backend == 2);
            for (actual, target) in [result.val, result.d1[0], result.d1[1], result.d2[0][1]]
                .into_iter()
                .zip(expected)
            {
                within_ulps(actual, target, 1);
            }
            assert_eq!(result.d2[0][1], result.d2[1][0]);
        }
    }
    #[test]
    fn sinh_ou_eighth_smile_cancellations() {
        let [v0, d0, d1] = [0.3333333333333333, 0.8333333333333334, 516778.0];
        let cases = [
            (2.0_f64.powi(-40), [v0, d0, d1, -4.712608859178557e-96]),
            (2.0_f64.powi(-34), [v0, d0, d1, -1.3264814688837156e-81]),
            (2.0_f64.powi(-32), [v0, d0, d1, -8.693228954476318e-77]),
            (2.0_f64.powi(-30), [v0, d0, d1, -5.6971945276056e-72]),
            (
                0.003,
                [
                    0.3333352083390708,
                    0.8333388833523458,
                    516781.5048824882,
                    -4.3876568321321074e-16,
                ],
            ),
            (
                0.03,
                [
                    0.33352089072073854,
                    0.8338885235029637,
                    517128.6119125033,
                    -6.690619491626928e-12,
                ],
            ),
        ];
        for (gamma, expected) in cases {
            for alpha in [0.0, 2.0_f64.powi(-1000), -2.0_f64.powi(-1000)] {
                for backend in 0..3 {
                    eighth_smile_cancellation(alpha, gamma, expected, backend);
                }
            }
        }
    }

    fn rounded_five_smile(case: usize, gamma: f64, gamma_curvature: f64, expected: f64) {
        // 180-digit null-space factorization, rounded once to binary64.
        // These are not exact five-order annihilators: the oracle retains
        // the residual lower orders of the actual rounded A/B coefficients.
        let (alpha, a, mixed) = [
            (
                0.0,
                [
                    [1.0, 0.21964244101130048, 0.0],
                    [0.7098723299313682, 0.11471879076637283, 0.0],
                    [0.0, 0.0, 0.0],
                ],
                [0.9970591807061249, 0.4185643047117658, gamma_curvature],
            ),
            (
                0.5,
                [
                    [1.0, 0.2839525736769144, 0.0],
                    [0.5222836809662874, 0.12572828342014636, 0.0],
                    [0.0, 0.0, 0.0],
                ],
                [1.1615104608048032, 0.4343341693337533, gamma_curvature],
            ),
            (
                1.0,
                [
                    [1.0, 0.3967494526796949, 0.0],
                    [0.3899211001079054, 0.14499707293330535, 0.0],
                    [0.0, 0.0, 0.0],
                ],
                [1.3271647204326997, 0.4434625818094194, gamma_curvature],
            ),
        ][case];
        mixed_smile_cancellation([alpha, 1.0, gamma], a, mixed, expected);
    }
    #[test]
    fn sinh_ou_rounded_five_smile_cancellations() {
        let (g40, g32) = (2.0_f64.powi(-40), 2.0_f64.powi(-32));
        for (case, gamma, curvature, expected) in [
            (0, g40, -4.1308962763957804e-14, 7.81787685404507e-18),
            (0, g32, -1.0575094467573198e-11, 7.81787685404507e-18),
            (0, 0.003, -0.00013625905467101225, 7.817980381523012e-18),
            (0, 0.03, -0.0013625905467101224, 7.828639451552485e-18),
            (1, g40, -6.394285588261878e-14, -6.094931524437468e-18),
            (1, g32, -1.6369371105950407e-11, -6.094931524437468e-18),
            (1, 0.003, -0.00021091774066843308, -6.094983949275283e-18),
            (1, 0.03, -0.0021091774066843306, -6.099588242643805e-18),
            (2, g40, -8.5567595627509e-14, 1.1706797222616483e-17),
            (2, g32, -2.1905304480642305e-11, 1.1706797222616483e-17),
            (2, 0.003, -0.0002822476990598429, 1.1706863159855761e-17),
            (2, 0.03, -0.002822476990598429, 1.1713570659460795e-17),
        ] {
            rounded_five_smile(case, gamma, curvature, expected);
        }
    }

    #[test]
    fn sinh_ou_exact_dyadic_subnormal_primal() {
        // sigma² L³/3 = 3*2^-1075 is an exact midpoint; ties-to-even gives 2.
        let p = [0.0, 3.0 * 2.0_f64.powi(-500), 0.0];
        let length = 2.0_f64.powi(-25);
        assert_eq!(sinh_ou_sigma_zz(p[0], p[1], p[2], 0.0, length).to_bits(), 2);
        for result in [forward_jet(p, length), reverse_jet(p, length)] {
            assert_eq!(result.val.to_bits(), 2);
        }
    }

    #[test]
    fn sinh_ou_sixth_smile_large_upstream_seed() {
        let gamma = 2.0_f64.powi(-300);
        let k = 2.0_f64.powi(400);
        let a = [[0.0; 3], [271.0 * k, 0.0, 0.0], [0.0; 3]];
        let mut b = [[[0.0; 3]; 3]; 3];
        b[0][0][0] = 11056800.0 * k * k;
        b[1][0][0] = 4072859.0 * k * k;
        b[2][0][0] = -183196.0 * gamma * k * k;
        // Exact cancellation must include the rational expansion's tail:
        // the finite surviving H is (2883169/840)*2^-1000 + O(2^-1600).
        for reverse in [false, true] {
            let result = composed_jet([0.0, 1.0, gamma], 1.0, a, b, reverse);
            within_ulps(result.d2[0][0], 3.203281825828937e-298, 2);
        }
    }

    #[test]
    fn sinh_ou_eighth_smile_mixed_cancellation() {
        for exponent in [-40, -120] {
            let gamma = 2.0_f64.powi(exponent);
            let a = [[0.0, 21278.0, 0.0], [0.0, 10379.0, 0.0], [gamma, 0.0, 0.0]];
            let mut b = [[[0.0; 3]; 3]; 3];
            for (k, c) in [244144.0, 91554.0, -6732.0 * gamma].into_iter().enumerate() {
                b[k][0][1] = c;
                b[k][1][0] = c;
            }
            // Exact coefficient: (183108+211160*n+41516*n²)*c_n
            // +(244144+42556*n)*c'_n. Orders 0..3 vanish identically;
            // H01=-(717/560)*gamma^8-(16489/20160)*gamma^10+... .
            let expected = (-717.0 / 560.0) * 2.0_f64.powi(8 * exponent);
            for reverse in [false, true] {
                let result = composed_jet([0.0, 1.0, gamma], 1.0, a, b, reverse);
                within_ulps(result.d2[0][1], expected, 2);
                assert_eq!(result.d2[0][1], result.d2[1][0]);
            }
        }
    }

    fn smile_halfway_multiples(multiples: std::ops::RangeInclusive<u64>) {
        let gamma = 2.0_f64.powi(-268);
        for k in multiples {
            let mut b = [[[0.0; 3]; 3]; 3];
            b[0][0][0] = k as f64 * 9000.0;
            b[1][0][0] = k as f64 * 3375.0;
            b[2][0][0] = k as f64 * (90.0 * gamma);
            // H=-k*(271/8)*gamma^4-k*(2421/112)*gamma^6-... .
            // The negative tail breaks every odd-k midpoint away from zero.
            let expected = -f64::from_bits((271 * k).div_ceil(2));
            for reverse in [false, true] {
                let result = composed_jet([0.0, 1.0, gamma], 1.0, [[0.0; 3]; 3], b, reverse);
                assert_eq!(
                    result.d2[0][0].to_bits(),
                    expected.to_bits(),
                    "k={k}, reverse={reverse}"
                );
            }
        }
    }

    #[test]
    fn sinh_ou_smile_halfway_multiples() {
        smile_halfway_multiples(1..=40);
    }

    #[test]
    fn sinh_ou_retained_smile_handoffs() {
        for center in [
            -2.0_f64.powi(-20),
            2.0_f64.powi(-20),
            -0.5,
            0.5,
            -2.0,
            2.0,
            54.0,
            54.5,
            56.0,
            64.0,
            80.0,
            118.0,
            134.0,
        ] {
            check_c2_all_backends([center, 10.0, 2.0_f64.powi(-40)], 1.0, 0);
        }
    }

    fn homogeneous_closure(p: [f64; 3], fixtures: &[(f64, bool, f64, f64)]) {
        for &(c, curved, gradient, hessian) in fixtures {
            let a = [[c * p[0], 0.0, 0.0], [c * p[1], 0.0, 0.0], [0.0; 3]];
            let mut b = [[[0.0; 3]; 3]; 3];
            if curved {
                b[0][0][0] = p[0] * 0.5;
                b[1][0][0] = p[1] * 0.5;
            }
            let first: [Dual<3>; 3] = std::array::from_fn(|k| Dual { val: p[k], d: a[k] });
            let result = sinh_ou_sigma_zz(first[0], first[1], first[2], 0.0, 1.0);
            assert_eq!(result.val, sinh_ou_sigma_zz(p[0], p[1], p[2], 0.0, 1.0));
            relative_lane(result.d[0], gradient);
            for reverse in [false, true] {
                let result = composed_jet(p, 1.0, a, b, reverse);
                relative_lane(result.d1[0], gradient);
                relative_lane(result.d2[0][0], hessian);
            }
        }
    }

    // Fraction-composed stationary bulk and endpoint coefficients; c=1.3
    // includes the binary64 rounding in each separately multiplied slope.
    #[test]
    fn sinh_ou_small_smile_homogeneous_closures() {
        for (p, fixtures) in [
            (
                [1e+150, 1e+150, 1e-100],
                [
                    (0.5, false, 2.5e-51, 6.25e-102),
                    (0.5, true, 2.5e-51, 2.5e-51),
                    (1.0, false, 5e-51, 2.5e-101),
                    (1.0, true, 5e-51, 2.5e-51),
                    (1.3, false, 6.5e-51, 4.2250000000000006e-101),
                    (1.3, true, 6.5e-51, 2.5e-51),
                ],
            ),
            (
                [3e+120, 3e+120, 1e-80],
                [
                    (0.5, false, 7.5e-41, 5.625e-81),
                    (0.5, true, 7.5e-41, 7.5e-41),
                    (1.0, false, 1.5e-40, 2.25e-80),
                    (1.0, true, 1.5e-40, 7.5e-41),
                    (1.3, false, 1.95e-40, 3.8025e-80),
                    (1.3, true, 1.95e-40, 7.5e-41),
                ],
            ),
            (
                [7e+80, 7e+80, 1e-51],
                [
                    (0.5, false, 1.75e-22, 3.0625e-44),
                    (0.5, true, 1.75e-22, 1.75e-22),
                    (1.0, false, 3.5e-22, 1.225e-43),
                    (1.0, true, 3.5e-22, 1.75e-22),
                    (1.3, false, 4.55e-22, 2.0702500000000003e-43),
                    (1.3, true, 4.55e-22, 1.75e-22),
                ],
            ),
            (
                [1e+150, 3e+150, 1e-100],
                [
                    (0.5, false, 2.0250000000000005e-49, 4.556250000000002e-99),
                    (0.5, true, 2.0250000000000005e-49, 2.0250000000000005e-49),
                    (1.0, false, 4.050000000000001e-49, 1.822500000000001e-98),
                    (1.0, true, 4.050000000000001e-49, 2.0250000000000005e-49),
                    (1.3, false, 1.8534387469537977e-15, -4.818940742079874e-15),
                    (1.3, true, 1.8534387469537977e-15, -4.818940742079874e-15),
                ],
            ),
        ] {
            homogeneous_closure(p, &fixtures);
        }
    }

    #[test]
    fn sinh_ou_unequal_homogeneous_3() {
        homogeneous_closure(
            [1e+150, 3e+150, 0.0],
            &[
                (0.5, false, 6.750000000000001e-150, -6.750000000000001e-150),
                (0.5, true, 6.750000000000001e-150, 0.0),
                (
                    1.0,
                    false,
                    1.3500000000000003e-149,
                    -2.7000000000000006e-149,
                ),
                (1.0, true, 1.3500000000000003e-149, -2.0250000000000004e-149),
                (1.3, false, 1.8534387469537977e-15, -4.818940742079874e-15),
                (1.3, true, 1.8534387469537977e-15, -4.818940742079874e-15),
            ],
        );
    }

    #[test]
    fn sinh_ou_unequal_homogeneous_11() {
        homogeneous_closure(
            [1e+150, 1.1e+150, 0.0],
            &[
                (0.5, false, 9.075000000000001e-151, -9.075000000000001e-151),
                (0.5, true, 9.075000000000001e-151, 0.0),
                (
                    1.0,
                    false,
                    1.8150000000000001e-150,
                    -3.6300000000000003e-150,
                ),
                (1.0, true, 1.8150000000000001e-150, -2.7225e-150),
                (1.3, false, 6.795942072163925e-17, -1.7669449387626204e-16),
                (1.3, true, 6.795942072163925e-17, -1.7669449387626204e-16),
            ],
        );
    }

    #[test]
    fn sinh_ou_unequal_homogeneous_7() {
        homogeneous_closure(
            [3e+120, 7e+120, 0.0],
            &[
                (
                    0.5,
                    false,
                    1.3611111111111109e-120,
                    -1.3611111111111109e-120,
                ),
                (0.5, true, 1.3611111111111109e-120, 0.0),
                (
                    1.0,
                    false,
                    2.7222222222222218e-120,
                    -5.4444444444444435e-120,
                ),
                (1.0, true, 2.7222222222222218e-120, -4.0833333333333325e-120),
                (1.3, false, 4.756886018349777e-16, -1.2367903647709423e-15),
                (1.3, true, 4.756886018349777e-16, -1.2367903647709423e-15),
            ],
        );
    }

    #[test]
    fn sinh_ou_unequal_homogeneous_81() {
        homogeneous_closure(
            [7e+80, 1.1e+81, 0.0],
            &[
                (0.5, false, 2.6457725947521865e-81, -2.6457725947521865e-81),
                (0.5, true, 2.6457725947521865e-81, 0.0),
                (1.0, false, 5.291545189504373e-81, -1.0583090379008746e-80),
                (1.0, true, 5.291545189504373e-81, -7.937317784256559e-81),
                (1.3, false, 6.079251822266568e-17, -1.5806054737893075e-16),
                (1.3, true, 6.079251822266568e-17, -1.5806054737893075e-16),
            ],
        );
    }

    #[test]
    fn sinh_ou_small_smile_nonstationary_curvature() {
        // At alpha=0 this curvature-only seed annihilates gamma^0 and
        // gamma^2 exactly, exposing the nonstationary gamma^4 coefficient.
        for gamma in [-2.0_f64.powi(-40), 2.0_f64.powi(-40)] {
            let p = [0.0, 1.0, gamma];
            let a = [[0.0; 3]; 3];
            let mut b = [[[0.0; 3]; 3]; 3];
            b[0][0][0] = 200.0;
            b[1][0][0] = 75.0;
            b[2][0][0] = 2.0 * gamma;
            let mut expected = [0.0; 13];
            expected[0] = 1.0 / 3.0;
            expected[4] = (-271.0 / 360.0) * gamma.powi(4);
            check_composed_lanes(p, 1.0, a, b, expected);
        }
    }

    #[test]
    fn sinh_ou_tiny_alpha_split_c2() {
        for center in [-2.0_f64.powi(-20), 2.0_f64.powi(-20)] {
            check_c2_all_backends([center, 10.0, 0.03], 1.0, 0);
        }
    }

    #[test]
    fn sinh_ou_small_smile_cutoff_c2() {
        // c_inf = gamma^2/2 crosses the exp2 == -64 cutoff here.
        check_c2_all_backends(
            [1000.0, 1000.0, (2.0_f64.powi(-63) / 1000.0).sqrt()],
            1.0,
            2,
        );
    }

    #[test]
    fn sinh_ou_small_smile_zero_alpha_cutoff_c2() {
        check_c2_all_backends([0.0, 1.0, 2.0_f64.powi(-32)], 1.0, 2);
    }

    // Analytic 180-digit smile-series references at adjacent gamma floats.
    const HALF_SMILE_HANDOFFS: [([f64; 4], [[f64; 13]; 3]); 4] = [
        (
            [0.0, 1.0, 1.0, 0.5],
            [
                [
                    0.05719396000258227,
                    -0.02859595105899816,
                    0.15109986929083385,
                    0.03671194928566932,
                    0.020516244440149174,
                    -0.09037162914784137,
                    -0.03317972702984506,
                    -0.09037162914784137,
                    0.32340836029421416,
                    0.1723084910033803,
                    -0.03317972702984506,
                    0.1723084910033803,
                    0.062172643146372344,
                ],
                [
                    0.05719396000258228,
                    -0.028595951058998162,
                    0.15109986929083388,
                    0.03671194928566933,
                    0.020516244440149177,
                    -0.0903716291478414,
                    -0.03317972702984507,
                    -0.0903716291478414,
                    0.3234083602942142,
                    0.17230849100338036,
                    -0.03317972702984507,
                    0.17230849100338036,
                    0.06217264314637236,
                ],
                [
                    0.057193960002582284,
                    -0.02859595105899817,
                    0.1510998692908339,
                    0.03671194928566934,
                    0.020516244440149187,
                    -0.09037162914784143,
                    -0.033179727029845084,
                    -0.09037162914784143,
                    0.3234083602942144,
                    0.17230849100338042,
                    -0.033179727029845084,
                    0.17230849100338042,
                    0.06217264314637238,
                ],
            ],
        ),
        (
            [64.0, 8.0, 1.0, 1.0],
            [
                [
                    0.025125790222703188,
                    -0.000971078632533042,
                    0.009414680472849452,
                    0.025065863337389246,
                    5.559052777425798e-05,
                    -0.0004127143709130484,
                    -0.0013595577022383033,
                    -0.0004127143709130484,
                    0.0031343736879550065,
                    0.015660309030790603,
                    -0.0013595577022383033,
                    0.015660309030790603,
                    0.05008488223415709,
                ],
                [
                    0.02512579022270319,
                    -0.0009710786325330421,
                    0.009414680472849454,
                    0.025065863337389253,
                    5.5590527774257994e-05,
                    -0.0004127143709130485,
                    -0.0013595577022383037,
                    -0.0004127143709130485,
                    0.003134373687955008,
                    0.015660309030790607,
                    -0.0013595577022383037,
                    0.015660309030790607,
                    0.0500848822341571,
                ],
                [
                    0.025125790222703195,
                    -0.0009710786325330424,
                    0.009414680472849457,
                    0.025065863337389263,
                    5.5590527774258014e-05,
                    -0.00041271437091304865,
                    -0.0013595577022383044,
                    -0.00041271437091304865,
                    0.0031343736879550096,
                    0.015660309030790614,
                    -0.0013595577022383044,
                    0.015660309030790614,
                    0.05008488223415712,
                ],
            ],
        ),
        (
            [256.0, 16.0, 1.0, 1.0],
            [
                [
                    0.00640059998667323,
                    -6.234339755671043e-05,
                    0.001199878408105473,
                    0.006396854556341108,
                    8.989086534795706e-07,
                    -1.324801848147679e-05,
                    -8.728150059020779e-05,
                    -1.324801848147679e-05,
                    0.00019991952942911823,
                    0.001998834062760419,
                    -8.728150059020779e-05,
                    0.001998834062760419,
                    0.01279078133514338,
                ],
                [
                    0.006400599986673231,
                    -6.234339755671043e-05,
                    0.0011998784081054732,
                    0.00639685455634111,
                    8.989086534795708e-07,
                    -1.3248018481476794e-05,
                    -8.728150059020782e-05,
                    -1.3248018481476794e-05,
                    0.00019991952942911828,
                    0.0019988340627604194,
                    -8.728150059020782e-05,
                    0.0019988340627604194,
                    0.012790781335143381,
                ],
                [
                    0.006400599986673233,
                    -6.234339755671046e-05,
                    0.0011998784081054736,
                    0.0063968545563411125,
                    8.989086534795711e-07,
                    -1.32480184814768e-05,
                    -8.728150059020786e-05,
                    -1.32480184814768e-05,
                    0.00019991952942911842,
                    0.0019988340627604207,
                    -8.728150059020786e-05,
                    0.0019988340627604207,
                    0.012790781335143388,
                ],
            ],
        ),
        (
            [-1.0, 1.0, 0.39562310694607516, 1.0],
            [
                [
                    0.9745312181362991,
                    -1.1460193872466244,
                    2.44859415550438,
                    1.262645458420784,
                    1.8941713239093003,
                    -3.4531340889298625,
                    -2.934852120745503,
                    -3.4531340889298625,
                    4.741541494257435,
                    5.795787198712819,
                    -2.934852120745503,
                    5.795787198712819,
                    5.075160647085624,
                ],
                [
                    0.9745312181362992,
                    -1.1460193872466244,
                    2.4485941555043804,
                    1.2626454584207842,
                    1.8941713239093008,
                    -3.453134088929863,
                    -2.934852120745504,
                    -3.453134088929863,
                    4.741541494257436,
                    5.795787198712821,
                    -2.934852120745504,
                    5.795787198712821,
                    5.0751606470856245,
                ],
                [
                    0.9745312181362992,
                    -1.1460193872466247,
                    2.4485941555043804,
                    1.2626454584207845,
                    1.8941713239093012,
                    -3.453134088929864,
                    -2.934852120745505,
                    -3.453134088929864,
                    4.741541494257437,
                    5.795787198712822,
                    -2.934852120745505,
                    5.795787198712822,
                    5.075160647085625,
                ],
            ],
        ),
    ];

    fn half_smile_handoff(case: usize, backend: usize) {
        let ([alpha, sigma, gamma, length], reference) = HALF_SMILE_HANDOFFS[case];
        let mut results = [[0.0; 13]; 3];
        for (k, g) in [gamma.next_down(), gamma, gamma.next_up()]
            .into_iter()
            .enumerate()
        {
            let p = [alpha, sigma, g];
            let count = if backend == 0 {
                let input: [Dual<3>; 3] = std::array::from_fn(|i| Dual::variable(p[i], i));
                let first = sinh_ou_sigma_zz(input[0], input[1], input[2], 0.0, length);
                if k == 1 {
                    assert_eq!(first.val, sinh_ou_sigma_zz(alpha, sigma, g, 0.0, length));
                }
                results[k][..4].copy_from_slice(&[first.val, first.d[0], first.d[1], first.d[2]]);
                4
            } else {
                results[k] = lanes(if backend == 1 {
                    forward_jet(p, length)
                } else {
                    reverse_jet(p, length)
                });
                13
            };
            for (&actual, &expected) in results[k][..count].iter().zip(&reference[k]) {
                within_ulps(actual, expected, 1);
            }
            if k == 2 {
                for j in 0..count {
                    let residual = ((results[2][j] - results[0][j])
                        - (reference[2][j] - reference[0][j]))
                        .abs()
                        / reference[2][j].abs().max(reference[0][j].abs()).max(1.0);
                    assert!(residual < 1e-14, "C2 residual={residual:e}");
                }
            }
        }
    }
    #[test]
    fn sinh_ou_half_smile_handoffs() {
        for case in 0..HALF_SMILE_HANDOFFS.len() {
            for backend in 0..3 {
                half_smile_handoff(case, backend);
            }
        }
    }

    #[test]
    fn sinh_ou_single_tape_operation() {
        for (p, length) in [
            ([1.0, 1.0, 0.3], 1.0),
            ([-1e-40, f64::from_bits(1), 0.0], 1.0),
            ([1.0, 1e-310, 0.0], 1e307),
            ([1e150, 1e150, 0.0], 1.0),
            ([1000.0, 1.0, 20.0], 1.0),
            ([1e300, 1e150, 1.0], 1e100),
        ] {
            let guard = TapeScope::guard_with_hessian();
            let p = TapeScope::with_active(|t| p.map(|x| t.input(x)));
            let before = TapeScope::with_active(|t| t.ops.len());
            let result = sinh_ou_sigma_zz(p[0], p[1], p[2], 0.0, length);
            let tape_ops = TapeScope::with_active(|t| t.ops.len()) - before;
            assert!(result.val().is_finite());
            assert_eq!(tape_ops, 1);
            let inactive = p.map(|x| TapeVar::from_f64(x.val()));
            let before = TapeScope::with_active(|t| t.ops.len());
            let constant = sinh_ou_sigma_zz(inactive[0], inactive[1], inactive[2], 0.0, length);
            assert_eq!(constant.val(), result.val());
            assert_eq!(TapeScope::with_active(|t| t.ops.len()) - before, 0);
            drop(guard);
        }
    }

    #[test]
    fn sinh_ou_subnormal_sigma_dense_and_curvature_seeds() {
        let ([alpha, sigma, gamma, length], r) = RELATIVE_FIXTURES[0];
        let b = std::array::from_fn(|k| {
            std::array::from_fn(|i| {
                std::array::from_fn(|j| ((k + 1) * (i + 1) * (j + 1)) as f64 / 8.0)
            })
        });
        for a in [
            [[2.0, -0.75, 0.25], [0.5, -1.5, 0.25], [-0.25, 0.5, 1.25]],
            [[0.0; 3]; 3],
        ] {
            for reverse in [false, true] {
                let result = composed_jet([alpha, sigma, gamma], length, a, b, reverse);
                relative_lane(result.val, r[0]);
                for i in 0..3 {
                    let gradient: f64 = (0..3).map(|k| r[1 + k] * a[k][i]).sum();
                    relative_lane(result.d1[i], gradient);
                    for j in 0..3 {
                        let mut h = 0.0;
                        for k in 0..3 {
                            h += r[1 + k] * b[k][i][j];
                            for l in 0..3 {
                                h += a[k][i] * r[4 + 3 * k + l] * a[l][j];
                            }
                        }
                        relative_lane(result.d2[i][j], h);
                    }
                }
            }
        }
    }

    #[test]
    fn sinh_ou_tiny_sigma_relative_curved_seeds() {
        for case in [1, 2] {
            let ([a, s, g, length], r) = RELATIVE_FIXTURES[case];
            let q = [a, s, 1.0];
            for curved in [false, true] {
                let slopes = std::array::from_fn(|i| {
                    std::array::from_fn(|j| if i == j { q[i] } else { 0.0 })
                });
                let b = std::array::from_fn(|k| {
                    std::array::from_fn(|i| {
                        std::array::from_fn(|j| {
                            if curved && i == k && j == k {
                                q[k] * 0.5
                            } else {
                                0.0
                            }
                        })
                    })
                });
                for reverse in [false, true] {
                    let result = composed_jet([a, s, g], length, slopes, b, reverse);
                    for i in 0..3 {
                        relative_lane(result.d1[i], r[i + 1] * q[i]);
                        for j in 0..3 {
                            let expected = (r[4 + 3 * i + j] * q[i]) * q[j]
                                + if curved && i == j {
                                    r[i + 1] * q[i] * 0.5
                                } else {
                                    0.0
                                };
                            relative_lane(result.d2[i][j], expected);
                        }
                    }
                }
            }
        }
    }

    fn zero_to_subnormal_gamma(g: f64) {
        for result in [
            forward_jet([1e150, 1e150, g], 1.0),
            reverse_jet([1e150, 1e150, g], 1.0),
        ] {
            relative_lane(result.d2[2][2], 1e150);
            relative_lane(result.d1[2], g * 1e150);
            relative_lane(result.d2[0][2], -3.0 * g);
            relative_lane(result.d2[1][2], 4.0 * g);
        }
    }

    #[test]
    fn sinh_ou_subnormal_gamma_continuity() {
        for gamma in [-f64::from_bits(1), 0.0, f64::from_bits(1), -1e-300, 1e-300] {
            zero_to_subnormal_gamma(gamma);
        }
    }

    #[test]
    fn sinh_ou_zero_to_subnormal_and_binade_continuity() {
        for s in [0.0, f64::from_bits(1), -f64::from_bits(1)] {
            for result in [
                forward_jet([0.0, s, 0.0], 1.0),
                reverse_jet([0.0, s, 0.0], 1.0),
            ] {
                relative_lane(result.d2[1][1], 2.0 / 3.0);
                relative_lane(result.d1[1], s * (2.0 / 3.0));
            }
        }
        for e in [-511, -512, -665] {
            let s = 2.0_f64.powi(e);
            for s in [s.next_down(), s, s.next_up()] {
                for result in [
                    forward_jet([-300.0, s, 0.0], 1.0),
                    reverse_jet([-300.0, s, 0.0], 1.0),
                ] {
                    relative_lane(result.d2[1][1], 1.3974149262703481e253);
                }
            }
        }
    }

    fn relative_boundary(center: f64) {
        for gamma in [0.0, 0.03] {
            let p = [center, 10.0, gamma];
            check_c2_all_backends(p, 1.0, 0);
            for reverse in [false, true] {
                let eval = |a: f64| {
                    let p = [a, p[1], p[2]];
                    let q = p.map(|x| if x == 0.0 { 1.0 } else { x });
                    let slopes = std::array::from_fn(|i| {
                        std::array::from_fn(|j| if i == j { q[i] } else { 0.0 })
                    });
                    let b = std::array::from_fn(|k| {
                        std::array::from_fn(|i| {
                            std::array::from_fn(|j| if k == i && i == j { q[k] * 0.5 } else { 0.0 })
                        })
                    });
                    lanes(composed_jet(p, 1.0, slopes, b, reverse))
                };
                let low = eval(center.next_down());
                let high = eval(center.next_up());
                let jump = low
                    .into_iter()
                    .zip(high)
                    .map(|(lo, hi)| (hi - lo).abs() / lo.abs().max(hi.abs()).max(1.0))
                    .fold(0.0_f64, f64::max);
                assert!(jump < 1e-14);
            }
        }
    }
    #[test]
    fn sinh_ou_relative_c2_boundaries() {
        for center in [
            -0.5, 0.5, -2.0, 2.0, 64.0, 80.0, 54.0, 54.5, 56.0, 118.0, 134.0,
        ] {
            relative_boundary(center);
        }
    }

    #[test]
    fn sinh_ou_relative_c2_growing_44() {
        // Shrink time rather than permit the nonzero-smile integral to overflow.
        for gamma in [0.0, 0.03] {
            check_c2_all_backends([-44.0 / 1e-60, 10.0, gamma], 1e-60, 0);
        }
    }

    #[test]
    fn sinh_ou_full_exponent_interval_and_invalid_inputs() {
        for backend in [false, true] {
            let p = [1e150, 1.0, 0.0];
            let evaluate = |t, v| {
                if !backend {
                    let [a, s, g] = std::array::from_fn(|i| Dual2::<3>::variable(p[i], i));
                    return sinh_ou_sigma_zz(a, s, g, t, v);
                }
                let guard = TapeScope::guard_with_hessian();
                let input = TapeScope::with_active(|t| p.map(|v| t.input(v)));
                let result = sinh_ou_sigma_zz(input[0], input[1], input[2], t, v);
                let (val, g, h) = guard
                    .stop()
                    .unwrap()
                    .value_grad_and_hessian(&result, &input);
                Dual2 {
                    val,
                    d1: std::array::from_fn(|i| g[i]),
                    d2: std::array::from_fn(|i| std::array::from_fn(|j| h[i][j])),
                }
            };
            let shifted = evaluate(1e308, 1e308_f64.next_up());
            assert_eq!(
                lanes(shifted),
                lanes(forward_jet(p, 1e308_f64.next_up() - 1e308))
            );
            let result = evaluate(-1e308, 1e308);
            // L=2*binary64(1e308), though that difference overflows binary64.
            relative_lane(result.val, 2e8);
            relative_lane(result.d1[0], -4e-142);
            relative_lane(result.d1[1], 4e8);
            relative_lane(result.d2[0][0], 1.2e-291);
            relative_lane(result.d2[1][1], 4e8);
            relative_lane(result.d2[2][2], 2e-142);
            let tiny = if backend {
                reverse_jet([0.0, 1e308, 0.0], f64::from_bits(1))
            } else {
                forward_jet([0.0, 1e308, 0.0], f64::from_bits(1))
            };
            assert!(tiny.all_lanes_finite());
            assert_eq!(tiny.val, 0.0);
            relative_lane(tiny.d2[2][2], 2.4827179593617306e-62);
        }
        for p in [
            [f64::NAN, 1.0, 0.0],
            [1.0, f64::INFINITY, 0.0],
            [1.0, 1.0, f64::NEG_INFINITY],
        ] {
            assert!(sinh_ou_sigma_zz(p[0], p[1], p[2], 0.0, 1.0).is_nan());
        }
        assert!(sinh_ou_sigma_zz(1.0, 1.0, 0.0, f64::NEG_INFINITY, 1.0).is_nan());
        assert!(sinh_ou_sigma_zz(1.0, 1.0, 0.0, 0.0, f64::INFINITY).is_nan());
        assert_eq!(sinh_ou_sigma_zz(1.0, 1.0, 0.0, 1.0, 1.0), 0.0);
    }
}

#[test]
fn hw_futures_gaussian_covariance_zero_reversion_jet() {
    use ql_ad::{Dual2, Real};
    use ql_curves::FlatForwardCurve;
    use ql_time::Date;
    type D = Dual2<1>;
    let a = D::variable(0.0, 0);
    let sigma = D::from_value(0.02);
    let c = FlatForwardCurve::new(Date(0), D::from_value(0.03));
    let (t0, dt) = (1.2, 0.25);
    let b = |t: f64| D::from_value(t) - a * (t * t / 2.0) + a * a * (t * t * t / 6.0);
    let srr =
        sigma * sigma * (D::from_value(t0) - a * (t0 * t0) + a * a * (2.0 * t0 * t0 * t0 / 3.0));
    let srz = sigma * sigma * b(t0) * b(t0) * 0.5;
    let szz = sigma
        * sigma
        * (D::from_value(dt * dt * dt / 3.0) - a * (dt.powi(4) / 4.0)
            + a * a * (7.0 * dt.powi(5) / 60.0));
    let expected =
        ((D::from_value(0.03 * dt) + szz + b(dt) * b(dt) * srr + b(dt) * srz).exp() - 1.0) / dt;
    let got = ql_rates::hw1f_sofr_futures_rate_3m(&c, a, sigma, t0, t0 + dt);
    assert!((got.val - expected.val).abs() < 1e-14);
    assert!((got.d1[0] - expected.d1[0]).abs() < 1e-14);
    assert!((got.d2[0][0] - expected.d2[0][0]).abs() < 1e-14);
}

#[test]
fn integrated_decay_square_c2_joins_and_accuracy() {
    use ql_ad::{Dual2, Real};
    use ql_curves::FlatForwardCurve;
    use ql_rates::hw1f_sofr_futures_rate_3m;
    use ql_time::Date;
    let c = Dual2::<1>::from_value;
    let curve = FlatForwardCurve::new(Date(0), c(0.0));
    // At t0=0, t1=sigma=1 on a zero curve, ln(1+futures_rate) = H(a).
    for (center, reference) in [
        (
            -1.0_f64,
            [0.7579643925472347, -0.6785992643708558, 0.7221665994346672],
        ),
        (0.0, [1.0 / 3.0, -0.25, 7.0 / 30.0]),
        (
            1.0,
            [
                0.1680912407245783,
                -0.10469732128000685,
                0.08472479920223053,
            ],
        ),
    ] {
        let mut previous: Option<[f64; 3]> = None;
        for x in [center.next_down(), center, center.next_up()] {
            let h = (hw1f_sofr_futures_rate_3m(&curve, Dual2::variable(x, 0), c(1.0), 0.0, 1.0)
                + 1.0)
                .ln();
            let jet = [h.val, h.d1[0], h.d2[0][0]];
            for i in 0..3 {
                assert!((jet[i] - reference[i]).abs() < 1e-14, "x={x}, jet={jet:?}");
                if let Some(other) = previous {
                    assert!((jet[i] - other[i]).abs() < 1e-14, "C2 join at {center}");
                }
            }
            previous = Some(jet);
        }
    }
}

#[test]
fn g2_extreme_seed_v_fn_and_twist_swaption_hessian_and_primal_parity() {
    use ql_ad::{Dual, Dual2, Real, TapeScope, TapeVar};
    use ql_rates::{
        BrigoMercurioG2TwistSwaptionSpec, G2PlusPlus,
        try_price_brigo_mercurio_g2_twist_and_swaption,
    };

    let close = |actual: f64, expected: f64| {
        assert!(
            actual.is_finite() && (actual - expected).abs() <= 5e-13 * expected.abs().max(1e-300),
            "{actual:e} != {expected:e}"
        );
    };

    let c = Dual2::<1>::from_value;
    let model = G2PlusPlus {
        a: Dual2 {
            val: 1e150,
            d1: [0.0],
            d2: [[1e300]],
        },
        b: c(2.5),
        sigma: c(0.01),
        eta: c(0.015),
        rho: c(-0.5),
    };
    let variance = model.v_fn(1.0);
    assert!(variance.all_lanes_finite());
    let expected = 3.7970039966973574e-5;
    assert!((variance.d2[0][0] - expected).abs() <= 1e-13 * expected);
    assert!(
        G2PlusPlus {
            b: Dual2 {
                d2: [[1e300]],
                ..model.b
            },
            ..model
        }
        .v_fn(1.0)
        .all_lanes_finite()
    );
    let square = ql_math::ou_moments::integrated_decay_square(Dual2 {
        val: 1e150,
        d1: [1e150],
        d2: [[1e300]],
    });
    close(square.val, 1e-300);
    close(square.d1[0], -2e-300);
    close(square.d2[0][0], -2e-150);

    fn twist_correlation<T: Real>(sigma: T, eta: T) -> T {
        let c = T::from_f64;
        try_price_brigo_mercurio_g2_twist_and_swaption(&BrigoMercurioG2TwistSwaptionSpec {
            a: c(0.25),
            b: c(0.125),
            sigma,
            eta,
            rho: c(-0.5),
            flat_zero_rate: c(0.03),
            option_expiry: c(1.0),
            swap_payment_times: vec![c(2.0), c(3.0)],
            fixed_strike: c(0.035),
            notional: c(1.0),
        })
        .expect("finite extreme-seed G2 swaption")
        .yield_twist_correlation
    }

    let second = twist_correlation(
        Dual2 {
            val: 0.01,
            d1: [1e150, 0.0],
            d2: [[0.0; 2]; 2],
        },
        Dual2 {
            val: 0.015,
            d1: [0.0, 1e150],
            d2: [[0.0; 2]; 2],
        },
    );
    assert!(second.all_lanes_finite());
    for (actual, expected) in second.d2.iter().flatten().zip([
        4.187406488252105e299,
        6.552613654011818e300,
        6.552613654011818e300,
        -8.922925160382518e300,
    ]) {
        assert!(
            (actual - expected).abs() <= 1e-12 * expected.abs(),
            "{actual:e} != {expected:e}"
        );
    }
    let value = twist_correlation(0.01, 0.015);
    let first = twist_correlation(
        Dual {
            val: 0.01,
            d: [1e150, 0.0],
        },
        Dual {
            val: 0.015,
            d: [0.0, 1e150],
        },
    );
    let constant = twist_correlation(TapeVar::from_f64(0.01), TapeVar::from_f64(0.015));
    for primal in [first.val, second.val, constant.val] {
        assert_eq!(primal.to_bits(), value.to_bits());
    }
    for hessian in [false, true] {
        let _guard = if hessian {
            TapeScope::guard_with_hessian()
        } else {
            TapeScope::guard()
        };
        let [sigma, eta] = TapeScope::with_active(|t| [t.input(0.01), t.input(0.015)]);
        let recorded = twist_correlation(sigma, eta);
        assert_eq!(recorded.val.to_bits(), value.to_bits());
    }
}

#[test]
fn g2_twist_swaption_rolls_back_tape_on_nonpositive_redemption() {
    use ql_ad::{Real, TapeScope, TapeVar};
    use ql_rates::{
        BrigoMercurioG2TwistSwaptionSpec, try_price_brigo_mercurio_g2_twist_and_swaption,
    };

    let guard = TapeScope::guard();
    let k_tv = TapeScope::with_active(|t| t.input(-1.01));
    let before = TapeScope::with_active(|t| t.len());
    let c = TapeVar::from_f64;
    let res = try_price_brigo_mercurio_g2_twist_and_swaption(&BrigoMercurioG2TwistSwaptionSpec {
        a: c(0.10),
        sigma: c(0.01),
        b: c(0.20),
        eta: c(0.015),
        rho: c(-0.5),
        flat_zero_rate: c(0.03),
        option_expiry: c(1.0),
        swap_payment_times: vec![c(2.0), c(3.0), c(4.0)],
        fixed_strike: k_tv,
        notional: c(1.0),
    });
    assert!(res.is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
    drop(guard.stop());
}

#[test]
fn european_swaption_checked_pricing_contracts_and_tape_rollback() {
    use ql_ad::{Dual, Real, TapeScope, TapeVar};
    use ql_curves::{DiscountCurve, FlatForwardCurve};
    use ql_rates::{EuropeanSwaption, EuropeanSwaptionError, SwaptionSettlement};
    use ql_time::Date;

    let ois = FlatForwardCurve::new(Date::EPOCH, 0.03);
    let fwd = FlatForwardCurve::new(Date::EPOCH, 0.035);
    let base = EuropeanSwaption {
        notional: 1_000_000.0,
        strike: 0.032,
        expiry: 1.0,
        swap_times: vec![1.0, 2.0, 3.0, 4.0, 5.0],
        is_payer: true,
        settlement: SwaptionSettlement::Physical,
    };

    // 1. Exact parity with legacy price_* on valid Physical & CashParYield contracts
    for settlement in [
        SwaptionSettlement::Physical,
        SwaptionSettlement::CashParYield,
    ] {
        for is_payer in [true, false] {
            let sw = EuropeanSwaption {
                settlement,
                is_payer,
                ..base.clone()
            };
            let pb = sw.try_price_bachelier(&ois, &fwd, 0.0085).unwrap();
            assert!((pb - sw.price_bachelier(&ois, &fwd, 0.0085)).abs() < 1e-12);

            let ps = sw
                .try_price_shifted_black76(&ois, &fwd, 0.22, 0.02)
                .unwrap();
            assert!((ps - sw.price_shifted_black76(&ois, &fwd, 0.22, 0.02)).abs() < 1e-12);

            let psabr = sw
                .try_price_sabr_bachelier(&ois, &fwd, 0.0085, 0.5, -0.25, 0.35)
                .unwrap();
            assert!(
                (psabr - sw.price_sabr_bachelier(&ois, &fwd, 0.0085, 0.5, -0.25, 0.35)).abs()
                    < 1e-12
            );
        }
    }

    // 2. Reject non-positive maturity, annuity/schedule, vols, shifted F/K <= 0, CashParYield 1 + s*tau <= 0
    let zero_exp = EuropeanSwaption {
        expiry: 0.0,
        ..base.clone()
    };
    assert!(matches!(
        zero_exp.try_price_bachelier(&ois, &fwd, 0.01),
        Err(EuropeanSwaptionError::InvalidContract(_))
    ));
    let neg_exp = EuropeanSwaption {
        expiry: -0.5,
        ..base.clone()
    };
    assert!(matches!(
        neg_exp.try_price_shifted_black76(&ois, &fwd, 0.2, 0.02),
        Err(EuropeanSwaptionError::InvalidContract(_))
    ));
    let short_sched = EuropeanSwaption {
        swap_times: vec![1.0],
        ..base.clone()
    };
    assert!(matches!(
        short_sched.try_price_bachelier(&ois, &fwd, 0.01),
        Err(EuropeanSwaptionError::InvalidContract(_))
    ));
    let early_swap = EuropeanSwaption {
        swap_times: vec![0.5, 1.5, 2.5, 3.5],
        ..base.clone()
    };
    assert!(matches!(
        early_swap.try_price_bachelier(&ois, &fwd, 0.01),
        Err(EuropeanSwaptionError::InvalidContract(_))
    ));
    assert!(matches!(
        early_swap.try_price_shifted_black76(&ois, &fwd, 0.2, 0.02),
        Err(EuropeanSwaptionError::InvalidContract(_))
    ));
    assert!(matches!(
        early_swap.try_price_sabr_bachelier(&ois, &fwd, 0.01, 0.5, -0.2, 0.3),
        Err(EuropeanSwaptionError::InvalidContract(_))
    ));
    assert!(matches!(
        base.try_price_bachelier(&ois, &fwd, 0.0),
        Err(EuropeanSwaptionError::InvalidVolatility(_))
    ));
    assert!(matches!(
        base.try_price_bachelier(&ois, &fwd, -0.01),
        Err(EuropeanSwaptionError::InvalidVolatility(_))
    ));
    assert!(matches!(
        base.try_price_shifted_black76(&ois, &fwd, 0.0, 0.02),
        Err(EuropeanSwaptionError::InvalidVolatility(_))
    ));
    assert!(matches!(
        base.try_price_shifted_black76(&ois, &fwd, 0.2, -0.05),
        Err(EuropeanSwaptionError::InvalidContract(_))
    ));
    assert!(matches!(
        base.try_price_sabr_bachelier(&ois, &fwd, 0.0, 0.5, -0.2, 0.3),
        Err(EuropeanSwaptionError::InvalidVolatility(_))
    ));
    assert!(matches!(
        base.try_price_sabr_bachelier(&ois, &fwd, 0.01, 0.5, 1.0, 0.3),
        Err(EuropeanSwaptionError::InvalidVolatility(_))
    ));

    // CashParYield with unequal periods and steep negative forward rates so 1 + s*tau <= 0
    let neg_fwd = DiscountCurve::new(Date::EPOCH, vec![1.0, 1.5, 5.5], vec![1.0, 10.0, 100.0]);
    let cash_bad = EuropeanSwaption {
        swap_times: vec![1.0, 1.5, 5.5],
        settlement: SwaptionSettlement::CashParYield,
        ..base.clone()
    };
    assert!(matches!(
        cash_bad.try_price_bachelier(&ois, &neg_fwd, 0.01),
        Err(EuropeanSwaptionError::InvalidCurve(_))
    ));

    // Non-finite AD lane rejected cleanly
    let nan_vol = Dual {
        val: 0.01,
        d: [f64::NAN],
    };
    let ois_d = FlatForwardCurve::new(Date::EPOCH, Dual::<1>::from_value(0.03));
    let fwd_d = FlatForwardCurve::new(Date::EPOCH, Dual::<1>::from_value(0.035));
    assert_eq!(
        base.try_price_bachelier(&ois_d, &fwd_d, nan_vol),
        Err(EuropeanSwaptionError::NonFinite)
    );

    // 3. TapeScope::rollback_on_err leaves active tape untouched on Err across all 3 methods
    let guard = TapeScope::guard();
    let r_ois = TapeScope::with_active(|t| t.input(0.03));
    let r_fwd = TapeScope::with_active(|t| t.input(0.035));
    let ois_tv = FlatForwardCurve::new(Date::EPOCH, r_ois);
    let fwd_tv = FlatForwardCurve::new(Date::EPOCH, r_fwd);
    let neg_fwd_tv = DiscountCurve::new(
        Date::EPOCH,
        vec![1.0, 1.5, 5.5],
        vec![
            TapeVar::from_f64(1.0),
            TapeVar::from_f64(10.0),
            TapeVar::from_f64(100.0),
        ],
    );
    let before = TapeScope::with_active(|t| t.len());
    assert!(
        early_swap
            .try_price_bachelier(&ois_tv, &fwd_tv, TapeVar::from_f64(0.01))
            .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
    assert!(
        cash_bad
            .try_price_bachelier(&ois_tv, &neg_fwd_tv, TapeVar::from_f64(0.01))
            .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
    assert!(
        base.try_price_shifted_black76(&ois_tv, &fwd_tv, TapeVar::from_f64(0.2), -0.05)
            .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
    assert!(
        base.try_price_sabr_bachelier(
            &ois_tv,
            &fwd_tv,
            TapeVar::from_f64(0.01),
            0.5,
            TapeVar::from_f64(-0.2),
            TapeVar::from_f64(-0.1),
        )
        .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
    drop(guard.stop());
}

#[test]
fn linear_tsr_cms_dual_curve_single_curve_reduction_basis_and_ad() {
    use ql_ad::{Dual, Real, TapeScope, TapeVar};
    use ql_curves::FlatForwardCurve;
    use ql_rates::{CmsError, LinearTsrCmsPricer};
    use ql_time::Date;

    let times = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let ois = FlatForwardCurve::new(Date::EPOCH, 0.03);
    let fwd_hi = FlatForwardCurve::new(Date::EPOCH, 0.0325); // +25 bps positive tenor basis
    let fwd_lo = FlatForwardCurve::new(Date::EPOCH, 0.0275); // -25 bps negative tenor basis

    // 1. Single-curve reduction (discount == forward) matches cms_swaplet_rate to < 1e-13
    for mr in [0.0, 0.03] {
        let pricer = LinearTsrCmsPricer { mean_reversion: mr };
        for tpay in [1.0, 1.25] {
            let smile = |k: f64| 0.0085 + 0.04 * (k - 0.03).powi(2);
            let single = pricer.cms_swaplet_rate(&ois, 1.0, tpay, &times, smile);
            let dual_c =
                pricer.convexity_adjusted_rate_dual_curve(&ois, &ois, 1.0, tpay, &times, smile);
            let checked = pricer
                .try_convexity_adjusted_rate_dual_curve(&ois, &ois, 1.0, tpay, &times, smile)
                .unwrap();
            assert!(
                (dual_c - single).abs() < 1e-13,
                "single-curve mismatch mr={mr} tpay={tpay}: dual={dual_c} single={single}"
            );
            assert!((checked - dual_c).abs() < 1e-15);
        }
    }

    // 2. Tenor basis shifts dual-curve CMS rate in the expected direction
    let pricer = LinearTsrCmsPricer {
        mean_reversion: 0.03,
    };
    let flat_smile = |_: f64| 0.0085;
    let r_single = pricer.cms_swaplet_rate(&ois, 1.0, 1.0, &times, flat_smile);
    let r_pos_basis = pricer
        .try_convexity_adjusted_rate_dual_curve(&ois, &fwd_hi, 1.0, 1.0, &times, flat_smile)
        .unwrap();
    let r_neg_basis = pricer
        .try_convexity_adjusted_rate_dual_curve(&ois, &fwd_lo, 1.0, 1.0, &times, flat_smile)
        .unwrap();
    assert!(
        r_pos_basis > r_single + 0.0020 && r_pos_basis < r_single + 0.0030,
        "positive 25bps basis shift: single={r_single} pos={r_pos_basis}"
    );
    assert!(
        r_neg_basis < r_single - 0.0020 && r_neg_basis > r_single - 0.0030,
        "negative 25bps basis shift: single={r_single} neg={r_neg_basis}"
    );

    // 3. Dual and TapeVar AD match central FD across (mean_reversion, ois_rate, fwd_rate)
    let eval_f64 = |mr: f64, r_d: f64, r_f: f64| {
        let d_c = FlatForwardCurve::new(Date::EPOCH, r_d);
        let f_c = FlatForwardCurve::new(Date::EPOCH, r_f);
        LinearTsrCmsPricer { mean_reversion: mr }
            .try_convexity_adjusted_rate_dual_curve(&d_c, &f_c, 1.0, 1.25, &times, |_| 0.0085)
            .unwrap()
    };
    let (mr0, rd0, rf0) = (0.03, 0.03, 0.0325);
    let ad_dual = LinearTsrCmsPricer {
        mean_reversion: Dual::<3>::variable(mr0, 0),
    }
    .try_convexity_adjusted_rate_dual_curve(
        &FlatForwardCurve::new(Date::EPOCH, Dual::<3>::variable(rd0, 1)),
        &FlatForwardCurve::new(Date::EPOCH, Dual::<3>::variable(rf0, 2)),
        1.0,
        1.25,
        &times,
        |_| Dual::from_value(0.0085),
    )
    .unwrap();
    let h = 1e-6;
    let fd = [
        (eval_f64(mr0 + h, rd0, rf0) - eval_f64(mr0 - h, rd0, rf0)) / (2.0 * h),
        (eval_f64(mr0, rd0 + h, rf0) - eval_f64(mr0, rd0 - h, rf0)) / (2.0 * h),
        (eval_f64(mr0, rd0, rf0 + h) - eval_f64(mr0, rd0, rf0 - h)) / (2.0 * h),
    ];
    for i in 0..3 {
        assert!(
            (ad_dual.d[i] - fd[i]).abs() < 1e-7 * (1.0 + fd[i].abs()),
            "Dual d[{i}]={} vs fd={}",
            ad_dual.d[i],
            fd[i]
        );
    }

    let guard = TapeScope::guard_with_hessian();
    let [mr_tv, rd_tv, rf_tv] =
        TapeScope::with_active(|t| [t.input(mr0), t.input(rd0), t.input(rf0)]);
    let ad_tv = LinearTsrCmsPricer {
        mean_reversion: mr_tv,
    }
    .try_convexity_adjusted_rate_dual_curve(
        &FlatForwardCurve::new(Date::EPOCH, rd_tv),
        &FlatForwardCurve::new(Date::EPOCH, rf_tv),
        1.0,
        1.25,
        &times,
        |_| TapeVar::from_f64(0.0085),
    )
    .unwrap();
    let tape = guard.stop().unwrap();
    let (val_tv, grad_tv, _) = tape.value_grad_and_hessian(&ad_tv, &[mr_tv, rd_tv, rf_tv]);
    assert!((val_tv - ad_dual.val).abs() < 1e-14);
    for i in 0..3 {
        assert!(
            (grad_tv[i] - ad_dual.d[i]).abs() < 1e-10,
            "TapeVar grad[{i}]={} vs Dual={}",
            grad_tv[i],
            ad_dual.d[i]
        );
    }

    // 4. Checked errors and TapeScope::rollback_on_err
    let guard_err = TapeScope::guard();
    let [mr_ok, rd_ok, rf_ok] =
        TapeScope::with_active(|t| [t.input(0.03), t.input(0.03), t.input(0.0325)]);
    let d_tv = FlatForwardCurve::new(Date::EPOCH, rd_ok);
    let f_tv = FlatForwardCurve::new(Date::EPOCH, rf_ok);
    let before = TapeScope::with_active(|t| t.len());
    assert!(matches!(
        LinearTsrCmsPricer {
            mean_reversion: mr_ok
        }
        .try_convexity_adjusted_rate_dual_curve(&d_tv, &f_tv, 1.0, 1.0, &times, |_| {
            TapeVar::from_f64(-0.01)
        },),
        Err(CmsError::InvalidSmile)
    ));
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
    assert!(matches!(
        LinearTsrCmsPricer {
            mean_reversion: mr_ok
        }
        .try_convexity_adjusted_rate_dual_curve(&d_tv, &f_tv, 1.0, 1.0, &[1.0], |_| {
            TapeVar::from_f64(0.01)
        },),
        Err(CmsError::InvalidDates)
    ));
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
    // Reject tpay < tfix and times[0] < tfix with CmsError::InvalidDates and clean tape rollback.
    assert!(matches!(
        LinearTsrCmsPricer {
            mean_reversion: mr_ok
        }
        .try_convexity_adjusted_rate_dual_curve(&d_tv, &f_tv, 1.0, 0.5, &times, |_| {
            TapeVar::from_f64(0.01)
        },),
        Err(CmsError::InvalidDates)
    ));
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
    assert!(matches!(
        LinearTsrCmsPricer {
            mean_reversion: mr_ok
        }
        .try_convexity_adjusted_rate_dual_curve(
            &d_tv,
            &f_tv,
            1.0,
            1.0,
            &[0.5, 1.5, 2.5, 3.5],
            |_| TapeVar::from_f64(0.01),
        ),
        Err(CmsError::InvalidDates)
    ));
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
    assert!(matches!(
        LinearTsrCmsPricer {
            mean_reversion: TapeVar::from_f64(-0.01)
        }
        .try_convexity_adjusted_rate_dual_curve(&d_tv, &f_tv, 1.0, 1.0, &times, |_| {
            TapeVar::from_f64(0.01)
        },),
        Err(CmsError::InvalidValue)
    ));
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
    drop(guard_err.stop());
}

#[test]
fn zero_shifted_forwards_give_a_deterministic_multi_period_swaption() {
    let report = ql_rates::price_lyashenko_mercurio_fmm_caplet_and_swaption(
        &ql_rates::LyashenkoMercurioFmmSpec {
            notional: 100.,
            exercise_time_t0: 1.,
            period_accruals: vec![0.5; 2],
            forward_rates: vec![-0.01; 2],
            discount_factors: vec![1.; 2],
            fmm_volatilities: vec![0.2; 2],
            displacement_shift: 0.01,
            inter_period_correlation_decay: 0.,
            strike: 0.,
            is_payer_or_caplet: false,
        },
    );
    assert_eq!(report.fmm_par_swap_rate, -0.01);
    assert_eq!(report.fmm_swaption_effective_black_vol, 0.);
    assert_eq!(report.fmm_rfr_swaption_npv, 1.);
}

mod cheyette_projection_limits {
    use ql_ad::{Dual2, Real, TapeScope};
    use ql_curves::FlatForwardCurve;
    use ql_rates::{
        Cheyette1F, CheyetteSwaptionSpec, EuropeanSwaption,
        PiterbargQuasiGaussianAmortizingSwaptionSpec as Spec, SwaptionSettlement,
        calibrate_cheyette_coterminal_ad_typed, price_cheyette_swaption_markov_projection,
        price_piterbarg_quasi_gaussian_amortizing_swaption as price,
    };
    use ql_time::Date;

    fn two_date<T: Real>(strike: T, n: T, sigma: T) -> Spec<T> {
        Spec {
            option_expiry: 1.,
            second_exercise_time: Some(2.),
            swap_times: vec![1., 2., 3.],
            period_notionals: vec![n, n],
            strike,
            mean_reversion: T::zero(),
            sigma0: sigma,
            local_vol_skew_b: T::from_f64(-1.),
            cms_pay_delay: 0.,
            is_payer: true,
        }
    }

    #[test]
    fn one_coupon_slope_and_curvature_match_the_gross_forward() {
        type D = Dual2<1>;
        for r in [-0.04, 0.05, 1e-20] {
            let rate = D::variable(r, 0);
            let disc = FlatForwardCurve::new(Date::EPOCH, D::from_value(-0.02));
            let fwd = FlatForwardCurve::new(Date::EPOCH, rate);
            let strike = rate.exp_m1();
            let mut s = two_date(strike, D::one(), D::from_value(0.01));
            s.period_notionals.pop();
            s.swap_times.pop();
            s.second_exercise_time = None;
            let v = price(&s, &disc, &fwd);
            let m = price_cheyette_swaption_markov_projection(
                &CheyetteSwaptionSpec {
                    notional: D::one(),
                    strike,
                    option_expiry: 1.,
                    payment_times: vec![2.],
                    mean_reversion: D::zero(),
                    sigma0: s.sigma0,
                    skew_b: D::zero(),
                    is_payer: true,
                },
                &fwd,
            );
            // S(x) = exp(r+x) - 1, so S'' / (S')² = exp(-r).
            assert!((m.effective_skew.val - (-r).exp()).abs() < 2e-14);
            assert!((v.amortizing_forward_swap_rate.val / strike.val - 1.).abs() < 1e-14);
            for vol in [v.effective_normal_vol, m.effective_normal_vol] {
                for x in [vol.val, vol.d1[0], vol.d2[0][0]] {
                    assert!((x - 0.01 * r.exp()).abs() < 2e-15, "{vol:?}");
                }
            }
        }
    }

    #[test]
    fn conditional_normal_exercise_matches_split_gaussian_integration_and_risk() {
        type D = Dual2<1>;
        let curve = FlatForwardCurve::new(Date::EPOCH, D::zero());
        // Direct 72-digit integration of max(2(sigma z-K)+, E[(sigma(z+U)-K)+ | z]).
        // The local skew cancels the unit bond curvature on this two-year swap.
        for n in [1e-18, 1., 1e12] {
            for (strike, expected) in [
                (-0.005, 0.023330978349550894),
                (0., 0.018041257830935026),
                (0.007, 0.012128595619883109),
            ] {
                let spec = two_date(
                    D::variable(strike, 0),
                    D::from_value(n),
                    D::from_value(0.02),
                );
                let b = price(&spec, &curve, &curve).bermudan_amortizing_npv / n;
                assert!((b.val - expected).abs() < 2e-14, "{b:?}");
                if strike == 0. {
                    assert!((b.d1[0] + 0.9678057931802781).abs() < 2e-12);
                    assert!((b.d2[0][0] - 35.908734497372).abs() < 2e-10);
                }
            }
        }
    }

    #[test]
    fn deterministic_swaptions_and_zero_state_diffusion_have_no_phantom_variance() {
        let c = FlatForwardCurve::new(Date::EPOCH, 0.);
        for strike in [-0.01, 0., 0.01] {
            let s = two_date(strike, 1., 0.);
            let v = price(&s, &c, &c);
            assert_eq!(v.effective_normal_vol, 0.);
            assert_eq!(v.european_amortizing_npv, 2. * (-strike).max(0.));
            assert_eq!(v.bermudan_amortizing_npv, v.european_amortizing_npv);
            let m = price_cheyette_swaption_markov_projection(
                &CheyetteSwaptionSpec {
                    notional: 1.,
                    strike,
                    option_expiry: 0.,
                    payment_times: vec![1., 2.],
                    mean_reversion: 0.,
                    sigma0: 0.,
                    skew_b: 0.,
                    is_payer: true,
                },
                &c,
            );
            assert_eq!(m.npv, v.european_amortizing_npv);
        }
        let m = Cheyette1F { mu: 0.03 };
        assert_eq!(
            m.simulate_short_rate_call(1., 0., 32, 10, 42, |_, _| (0., 0., 0., 0.)),
            0.
        );
    }

    #[test]
    fn checked_cascade_rejects_impossible_variance_and_keeps_small_quotes_live() {
        let swap = |expiry| EuropeanSwaption {
            expiry,
            swap_times: vec![expiry, 3.],
            notional: 1.,
            strike: 0.,
            is_payer: true,
            settlement: SwaptionSettlement::Physical,
        };
        type D = Dual2<1>;
        let c = FlatForwardCurve::new(Date::EPOCH, D::zero());
        for v in [0., 1e-200, 1e-20] {
            let fit = calibrate_cheyette_coterminal_ad_typed(
                &c,
                D::zero(),
                &[swap(1.)],
                &[D::variable(v, 0)],
            )
            .unwrap();
            assert_eq!(fit.piecewise_sigmas[0].val, v);
            assert_eq!(fit.piecewise_sigmas[0].d1, [1.]);
        }
        let _guard = TapeScope::guard_with_hessian();
        let c = FlatForwardCurve::new(Date::EPOCH, TapeScope::with_active(|t| t.input(0.)));
        let v = TapeScope::with_active(|t| t.input(0.02));
        let z = ql_ad::TapeVar::zero();
        TapeScope::set_mark();
        let stamp = || TapeScope::with_active(|t| (t.len(), t.mark()));
        let before = stamp();
        assert!(
            calibrate_cheyette_coterminal_ad_typed(&c, z, &[swap(1.), swap(2.)], &[v, z]).is_err()
        );
        assert_eq!(stamp(), before);
    }
    #[test]
    fn atm_zero_vol_bermudan_keeps_the_fixed_strike_right_vega() {
        type D = Dual2<1>;
        let c = FlatForwardCurve::new(Date::EPOCH, D::zero());
        let s = two_date(D::zero(), D::one(), D::variable(0., 0));
        let v = price(&s, &c, &c);
        assert_eq!(v.bermudan_amortizing_npv.val, 0.);
        assert!(
            (v.bermudan_amortizing_npv.d1[0] - 0.018041257830935026 / 0.02).abs() < 2e-13,
            "{v:?}"
        );
    }
    #[test]
    fn local_variance_is_continuous_on_the_flat_gaussian_limit() {
        type D = Dual2<1>;
        let w = D::variable(0., 0);
        let x = Cheyette1F::explicit_local_variance_first_order(
            D::from_value(0.03),
            D::zero(),
            w,
            D::from_value(0.04),
            D::zero(),
            D::zero(),
        );
        assert_eq!(x.val, 0.04);
        assert_eq!(x.d1, [0.06]);
        let m = Cheyette1F {
            mu: D::from_value(0.02),
        };
        let c = FlatForwardCurve::new(Date::EPOCH, D::variable(900., 0));
        let b = m.discount_bond(&c, 1., 1., w, w);
        assert_eq!((b.val, b.d1, b.d2), (1., [0.], [[0.]]));
    }
    #[test]
    fn third_order_cheyette_correction_equals_the_cube_of_total_variance_slope() {
        let (mu, k, w, dt, dk, dkk) = (0.07, 0.008, 4.2e-4, 1.9e-4, -0.025, 0.45);
        let first = Cheyette1F::explicit_local_variance_first_order(mu, k, w, dt, dk, dkk);
        let third = Cheyette1F::explicit_local_variance_third_order(mu, k, w, dt, dk, dkk);
        assert!(
            (third - first - dk * dk * dk).abs() < 1e-18,
            "{first} vs {third}"
        );
    }
    #[test]
    fn full_range_recovers_discounted_cash_for_any_state_volatility() {
        use ql_models::HullWhite1F;
        use ql_rates::{CallableRangeAccrualSpec, price_callable_range_accrual_hw1f};
        type D = Dual2<1>;
        let c = FlatForwardCurve::new(Date::EPOCH, D::from_value(-0.02));
        let s = CallableRangeAccrualSpec {
            notional: D::from_value(2.),
            coupon_rate: D::from_value(0.04),
            lower_bound: D::from_value(-10.),
            upper_bound: D::from_value(10.),
            call_period_indices: vec![1],
            smoothing_eps: 1e-4,
        };
        for sigma in [0., 0.02, 0.25, 1.] {
            let model = HullWhite1F {
                a: D::zero(),
                sigma: D::variable(sigma, 0),
            };
            let (_, non, _) = price_callable_range_accrual_hw1f(&model, &c, &c, &s, 2);
            assert!((non.val - 0.08 * 0.04_f64.exp()).abs() < 2e-15, "{non:?}");
            assert!(
                non.d1[0].abs() < 2e-15 && non.d2[0][0].abs() < 2e-15,
                "{non:?}"
            );
        }
    }
}

mod forward_coupon_limits {
    use ql_ad::{Dual2, Real};
    use ql_curves::{DiscountCurve, FlatForwardCurve};
    use ql_models::HullWhite1F;
    use ql_rates::{
        CalibratedCapletVolCurve, EuropeanSwaption, IborCapFloor, PathDependentCapFloorKind,
        RangeAccrualSpec, StickyRatchetCapFloorSpec, SwaptionSettlement,
        price_range_accrual_coupon, price_sticky_ratchet_capfloor_hw1f,
    };
    use ql_time::Date;

    fn one_coupon(n: f64, strike: f64, pay: bool) -> EuropeanSwaption {
        EuropeanSwaption {
            notional: n,
            strike,
            expiry: 1.,
            swap_times: vec![1., 2.],
            is_payer: pay,
            settlement: SwaptionSettlement::Physical,
        }
    }
    #[test]
    fn one_coupon_parity_recovers_sub_ulp_interest_in_price_and_gamma() {
        type D = Dual2<1>;
        for r in [-1e-20, 1e-20] {
            let rate = D::variable(r, 0);
            let d = FlatForwardCurve::new(Date::EPOCH, D::from_value(-0.02));
            let f = FlatForwardCurve::new(Date::EPOCH, rate);
            let normal = D::from_value(1e-20);
            let price = |pay| {
                let s = one_coupon(1., 0., pay);
                let c = IborCapFloor::from_schedule(1., 0., &s.swap_times, pay);
                let p = s.try_price_bachelier(&d, &f, normal).unwrap();
                let q = c.price_bachelier(&d, &f, &[normal]);
                for v in [p, q] {
                    let z = if pay { r.signum() } else { -r.signum() };
                    assert!(
                        (v.val / normal.val - 0.04_f64.exp() * (z * z.norm_cdf() + z.norm_pdf()))
                            .abs()
                            < 3e-15,
                        "{v:?}"
                    );
                    assert!(
                        (v.d2[0][0] * normal.val - 0.04_f64.exp() * z.norm_pdf()).abs() < 2e-15
                    );
                }
                (p, q)
            };
            let (pc, cc) = price(true);
            let (pp, cp) = price(false);
            for spread in [pc - pp, cc - cp] {
                assert!((spread.val / r - 0.04_f64.exp()).abs() < 3e-15);
                assert!((spread.d1[0] - 0.04_f64.exp()).abs() < 3e-15);
            }
        }
    }
    #[test]
    fn annuity_scales_gaussian_and_black_tails_before_underflow() {
        type D = Dual2<1>;
        let c = FlatForwardCurve::new(Date::EPOCH, D::zero());
        // Direct high-precision normal integrals at d=-40 and Black log-moneyness -40 sigma.
        for n in [-1e300, 1e300] {
            for (strike, vol, oracle, black) in [
                (
                    40.,
                    1.,
                    [
                        9.128344722912972e-52,
                        1.463270250838303e-48,
                        2.341232401341285e-45,
                    ],
                    false,
                ),
                (
                    1.,
                    std::f64::consts::LN_2 / 40.,
                    [
                        2.2369497009003123e-53,
                        2.0692989607478057e-48,
                        1.9106350135784827e-43,
                    ],
                    true,
                ),
            ] {
                let s = one_coupon(n, strike, true);
                let cap = IborCapFloor::from_schedule(n, strike, &s.swap_times, true);
                let v = D::variable(vol, 0);
                let quotes = if black {
                    [
                        s.try_price_shifted_black76(&c, &c, v, 1.).unwrap(),
                        s.price_shifted_black76(&c, &c, v, 1.),
                        cap.price_shifted_black76(&c, &c, &[v], 1.),
                    ]
                } else {
                    [
                        s.try_price_bachelier(&c, &c, v).unwrap(),
                        s.price_bachelier(&c, &c, v),
                        cap.price_bachelier(&c, &c, &[v]),
                    ]
                };
                for p in quotes {
                    for (a, b) in [p.val, p.d1[0], p.d2[0][0]].into_iter().zip(oracle) {
                        assert!((a / b - n.signum()).abs() < 2e-12, "{p:?}");
                    }
                }
            }
        }
    }
    #[test]
    fn individually_finite_large_weights_preserve_atm_prices() {
        let c = FlatForwardCurve::new(Date::EPOCH, 0.);
        let mut s = one_coupon(1e308, 0., true);
        s.swap_times[1] = 5.;
        let cap = IborCapFloor::from_schedule(s.notional, 0., &s.swap_times, true);
        let unit = 0.01 * 4. / std::f64::consts::TAU.sqrt();
        for v in [
            s.price_bachelier(&c, &c, 0.01),
            cap.price_bachelier(&c, &c, &[0.01]),
        ] {
            assert!((v / s.notional - unit).abs() < 2e-16, "{v}");
        }
        assert!((s.try_price_bachelier(&c, &c, 0.01).unwrap() / s.notional - unit).abs() < 2e-16);
    }
    #[test]
    fn positive_scaled_tail_vega_identifies_a_caplet_quote() {
        let c = DiscountCurve::new(Date::EPOCH, vec![1., 2.], vec![1., 1.]);
        let cap = IborCapFloor::from_schedule(1e300, 40., &[1., 2.], true);
        let fit = CalibratedCapletVolCurve::try_bootstrap_bachelier(&c, &c, &[(cap, 1.)]).unwrap();
        assert_eq!(fit.caplet_vols, [1.]);
        assert_eq!(fit.ift_jacobian, [vec![1.]]);
    }
    #[test]
    fn range_accrual_has_no_positive_vol_or_expiry_floor() {
        let c = FlatForwardCurve::new(Date::EPOCH, 0.);
        let mut s = RangeAccrualSpec {
            notional: 1.,
            coupon_rate: 1.,
            accrual_fraction: 1.,
            pay_time: 2.,
            fixing_times: vec![1.],
            rate_tenor: 1.,
            lower_bound: -13.,
            upper_bound: -12.,
            atm_normal_vol: 1.,
            smile_skew: 0.,
            timing_correlation: 0.,
        };
        let p = price_range_accrual_coupon(&s, &c, &c);
        assert!((p / 1.7764759949132794e-33 - 1.).abs() < 1e-13, "{p}");
        s.lower_bound = -0.5e-20;
        s.upper_bound = 0.5e-20;
        assert!((price_range_accrual_coupon(&s, &c, &c) / 1e-20 - 0_f64.norm_pdf()).abs() < 2e-15);
        for (tm, vol, expected) in [(0., 1., 1.), (1., 0., 1.), (1., 1e-20, 0.3829249225480262)] {
            s.fixing_times[0] = tm;
            s.atm_normal_vol = vol;
            let v = price_range_accrual_coupon(&s, &c, &c);
            assert!((v - expected).abs() < 2e-15, "{v}");
        }
    }
    #[test]
    fn deterministic_ratcheted_coupon_pays_the_signed_forward() {
        let d = FlatForwardCurve::new(Date::EPOCH, -0.01);
        let hw = HullWhite1F { a: 0., sigma: 0. };
        let s = StickyRatchetCapFloorSpec {
            notional: 1.,
            period_times: vec![1., 2.],
            initial_coupon: 0.,
            spread: 0.,
            max_step_up: 1.,
            max_step_down: 1.,
            smoothing_eps: 1e-4,
            kind: PathDependentCapFloorKind::Ratchet,
        };
        for r in [-1e-20, 1e-20] {
            let f = FlatForwardCurve::new(Date::EPOCH, r);
            let (_, paths) = price_sticky_ratchet_capfloor_hw1f(&s, &hw, &d, &f, 2, 42);
            for v in paths {
                assert!((v / r - 0.02_f64.exp()).abs() < 1e-14, "{v}");
            }
        }
    }
}

mod cms_normal_limits {
    use ql_ad::{Dual2, Real};
    use ql_curves::FlatForwardCurve;
    use ql_rates::{LinearTsrCmsPricer, MarkovFunctionalSwaptionSpec, price_markov_functional_1f};
    use ql_time::Date;
    #[test]
    fn tsr_normal_payoffs_match_stein_price_delta_and_density_at_and_around_atm() {
        type D = Dual2<1>;
        let c = FlatForwardCurve::new(Date::EPOCH, D::zero());
        let p = LinearTsrCmsPricer {
            mean_reversion: D::zero(),
        };
        let t = [1., 2., 3.];
        let vol = 0.01;
        let slope = 1.5;
        let smile = |_: D| D::from_value(vol);
        for k in [-0.015, -0.002, 0., 0.006, 0.02] {
            let strike = D::variable(k, 0);
            let d = -k / vol;
            let cap = p.cms_caplet_price(&c, 1., 1., &t, strike, smile);
            let floor = p.cms_floorlet_price(&c, 1., 1., &t, strike, smile);
            for (sign, v) in [(1., cap), (-1., floor)] {
                let tail = (sign * d).norm_cdf();
                let price = vol * d.norm_pdf() + sign * (-k + slope * vol * vol) * tail;
                let delta = -sign * tail - slope * vol * d.norm_pdf();
                let gamma = (1. + slope * k) * d.norm_pdf() / vol;
                assert!((v.val - price).abs() < 2e-14, "{v:?} vs {price}");
                assert!((v.d1[0] - delta).abs() < 2e-13, "{v:?} vs {delta}");
                assert!((v.d2[0][0] - gamma).abs() < 2e-11, "{v:?} vs {gamma}");
            }
            let rate = p.cms_swaplet_rate(&c, 1., 1., &t, smile);
            assert!((cap.val - floor.val + k - rate.val).abs() < 2e-17);
        }
    }
    #[test]
    fn zero_rate_tsr_does_not_subtract_two_vanillas_to_get_tiny_convexity() {
        type D = Dual2<1>;
        let c = FlatForwardCurve::new(Date::EPOCH, D::zero());
        let p = LinearTsrCmsPricer {
            mean_reversion: D::zero(),
        };
        // The six-sigma interval omits 2[(1+6²) Φ(−6) − 6 φ(6)] of the variance.
        let fraction = 0.9999999999031085;
        for sigma in [0., 1e-20, 0.01] {
            let v = D::variable(sigma, 0);
            let r = p
                .try_convexity_adjusted_rate_dual_curve(&c, &c, 1., 1., &[1., 2.], |_| v)
                .unwrap();
            assert!(
                (r.val - sigma * sigma * fraction).abs() <= 1e-13 * sigma * sigma,
                "{r:?}"
            );
            assert!(
                (r.d1[0] - 2. * sigma * fraction).abs() <= 1e-13 * sigma,
                "{r:?}"
            );
            assert!((r.d2[0][0] - 2. * fraction).abs() < 2e-13, "{r:?}");
        }
        let p = LinearTsrCmsPricer {
            mean_reversion: 0.03,
        };
        for r in [-1e-20, 1e-20] {
            let c = FlatForwardCurve::new(Date::EPOCH, r);
            let s = p.cms_swaplet_rate(&c, 1., 2., &[1., 2.], |_| 0.);
            let checked = p
                .try_convexity_adjusted_rate_dual_curve(&c, &c, 1., 2., &[1., 2.], |_| 0.)
                .unwrap();
            assert_eq!(s, r);
            assert_eq!(checked, r);
        }
    }
    fn european<T: Real>(k: T, vol: T) -> MarkovFunctionalSwaptionSpec<T> {
        MarkovFunctionalSwaptionSpec {
            expiry: 1.,
            payment_times: vec![2.],
            mean_reversion: T::zero(),
            atm_normal_vol: vol,
            sabr_rho: T::zero(),
            sabr_nu: T::zero(),
            strike: k,
            notional: T::one(),
            is_payer: true,
        }
    }
    #[test]
    fn hermite_rate_projection_integrates_digital_and_payoff_over_all_exercise_regions() {
        // 72-digit direct terminal-measure integration with exponential bond tilts.
        // The nu=2 cubic has three distinct roots and two disjoint payer regions.
        type D = Dual2<1>;
        let c = FlatForwardCurve::new(Date::EPOCH, D::zero());
        for (rho, nu, strike, payments, oracle) in [
            (
                0.,
                0.,
                0.,
                vec![2.],
                [0.003989422804014327, 0.5, 39.89422804014327, 1e-4],
            ),
            (
                -0.35,
                0.3,
                0.004,
                vec![2., 3., 4.],
                [
                    0.006536919818368406,
                    1.0654516915385797,
                    121.21683458373586,
                    0.0001996186,
                ],
            ),
            (
                0.,
                2.,
                0.,
                vec![2.],
                [
                    0.003695445458284932,
                    0.5,
                    58.73892701372967,
                    0.00010000666666666667,
                ],
            ),
            (
                0.,
                0.,
                -0.01,
                vec![2.],
                [
                    0.010833154705876863,
                    0.8413447460685429,
                    24.197072451914335,
                    1e-4,
                ],
            ),
        ] {
            let mut s = european(D::variable(strike, 0), D::from_value(0.01));
            s.payment_times = payments;
            s.sabr_rho = D::from_value(rho);
            s.sabr_nu = D::from_value(nu);
            for n in [8, 12, 32] {
                s.is_payer = true;
                let q = price_markov_functional_1f(&s, &c, n);
                let [price, digital, gamma, cms] = oracle;
                assert!((q.swaption_npv.val - price).abs() < 1e-14, "{q:?}");
                assert!((q.digital_call_pv.val - digital).abs() < 1e-13);
                assert!((q.swaption_npv.d1[0] + digital).abs() < 1e-13);
                assert!((q.swaption_npv.d2[0][0] - gamma).abs() < 2e-10);
                assert!((q.digital_call_pv.d1[0] + gamma).abs() < 2e-10);
                assert!((q.cms_swaplet_rate.val - cms).abs() < 1e-16);
                s.is_payer = false;
                let put = price_markov_functional_1f(&s, &c, n);
                assert!((price - put.swaption_npv.val + strike * q.annuity.val).abs() < 2e-14);
                assert_eq!(
                    q.digital_call_pv.into_parts(),
                    put.digital_call_pv.into_parts()
                );
            }
        }
    }
    #[test]
    fn zero_time_or_zero_volatility_markov_functional_has_no_smoothing_premium() {
        for rate in [-1e-20, 0., 1e-20] {
            let c = FlatForwardCurve::new(Date::EPOCH, rate);
            for (expiry, vol) in [(0., 0.01), (1., 0.)] {
                let mut s = european(0., vol);
                s.expiry = expiry;
                s.payment_times = vec![expiry + 1.];
                let v = price_markov_functional_1f(&s, &c, 16);
                assert_eq!(v.swaption_npv, rate.max(0.));
                assert_eq!(
                    v.digital_call_pv,
                    if rate > 0. {
                        1.
                    } else if rate < 0. {
                        0.
                    } else {
                        0.5
                    }
                );
                assert_eq!(v.cms_swaplet_rate, rate);
            }
        }
    }
    #[test]
    fn hermite_projection_respects_integral_limits_at_tangencies_and_remote_strikes() {
        // For nu=3, rho=-1/3, K=-2*sigma the normalized payer payoff
        // is the positive part of (z-1)^2 (3z+5) / 2. Thus the unit digital
        // is Phi(5/3) and its strike derivative is singular.
        type D = Dual2<1>;
        let c = FlatForwardCurve::new(Date::EPOCH, D::zero());
        let mut s = european(D::variable(-0.02, 0), D::from_value(0.01));
        s.sabr_rho = D::from_value(-1. / 3.);
        s.sabr_nu = D::from_value(3.);
        let q = price_markov_functional_1f(&s, &c, 12);
        let digital = (5_f64 / 3.).norm_cdf();
        assert!((q.digital_call_pv.val - digital).abs() < 2e-15, "{q:?}");
        assert!((q.swaption_npv.d1[0] + digital).abs() < 2e-13, "{q:?}");
        assert!(!q.digital_call_pv.d1[0].is_finite());
        assert!(!q.swaption_npv.d2[0][0].is_finite());
        let c = FlatForwardCurve::new(Date::EPOCH, 0.);
        for (k, v) in [(-0.64, 0.01), (-1., 1e-320), (0.64, 0.01), (1., 1e-320)] {
            let mut s = european(k, v);
            s.is_payer = k < 0.;
            let q = price_markov_functional_1f(&s, &c, 12);
            assert_eq!(q.swaption_npv, k.abs(), "{q:?}");
            assert_eq!(q.digital_call_pv, if k < 0. { 1. } else { 0. });
        }
    }
}

mod affine_short_rate_and_markov {
    use ql_ad::{Dual2, Real};
    use ql_rates::{
        FongVasicekStochVolShortRateSpec as Bond, HuntKennedyMarkovFunctionalSpec as Range,
        evaluate_hunt_kennedy_markov_functional_range_accrual as accrual,
        price_fong_vasicek_stochastic_vol_bond as price,
    };
    fn fong<T: Real>(v: T) -> Bond<T> {
        let c = T::from_f64;
        Bond {
            initial_short_rate_r0: c(0.03),
            initial_variance_v0: v,
            rate_mean_reversion_alpha: c(0.5),
            long_run_rate_r_bar: c(0.025),
            vol_mean_reversion_gamma: c(1.),
            long_run_variance_v_bar: c(0.04),
            vol_of_vol_xi: c(0.2),
            correlation_rho: c(-0.3),
            maturity_tau: c(2.),
        }
    }
    #[test]
    fn fong_vasicek_integrated_gaussian_limit_and_variance_risk() {
        let c = Dual2::<1>::from_value;
        let mut s = fong(Dual2::variable(0.055, 0));
        s.vol_of_vol_xi = c(0.);
        s.vol_mean_reversion_gamma = c(0.);
        for a in [0_f64, 0.5] {
            s.rate_mean_reversion_alpha = c(a);
            let b = |k: f64| if k == 0. { 2. } else { -(-2. * k).exp_m1() / k };
            let variance = if a == 0. {
                8. / 3.
            } else {
                (2. - 2. * b(a) + b(2. * a)) / (a * a)
            };
            let expected = (-0.03 * b(a) + 0.025 * (b(a) - 2.) + 0.5 * variance * 0.055).exp();
            let q = price(&s);
            let p = q.zero_coupon_bond_price;
            assert!((p.val - expected).abs() < 2e-14, "{q:?}");
            assert!((p.d1[0] - 0.5 * variance * expected).abs() < 2e-14);
            assert!((p.d2[0][0] - 0.25 * variance * variance * expected).abs() < 2e-14);
            assert!((q.volatility_duration_dv.val + variance * 0.5).abs() < 2e-14);
        }
        let mut s = fong(0.055);
        s.vol_of_vol_xi = 0.;
        s.rate_mean_reversion_alpha = 0.;
        for g in [1., 1e8] {
            s.vol_mean_reversion_gamma = g;
            let q = price(&s);
            let c = 2. / g - 2. / (g * g) - (-2. * g).exp_m1() / (g * g * g);
            let premium = 0.015 * c;
            assert!(
                (q.riccati_variance_loading_c / c - 1.).abs() < 1e-12,
                "{q:?}"
            );
            assert!(
                (q.stochastic_vol_convexity_premium_bps / (5000. * premium) - 1.).abs() < 1e-12
            );
        }
    }

    #[test]
    fn fong_vasicek_correlated_riccati_and_short_yield() {
        let mut s = fong(0.055);
        // Direct 4096-step integration of the three coupled Riccati equations.
        for (rho, p, c) in [
            (-0.3, 0.9779025531487307, 0.42321784528517364),
            (0., 0.9770631581517508, 0.41131280319408886),
            (0.3, 0.9762583642043565, 0.3999191077235267),
        ] {
            s.correlation_rho = rho;
            let q = price(&s);
            assert!((q.zero_coupon_bond_price - p).abs() < 2e-10, "{q:?}");
            assert!((q.riccati_variance_loading_c - c).abs() < 2e-9);
        }
        for t in [0., 1e-20] {
            s.maturity_tau = t;
            let q = price(&s);
            assert!((q.continuously_compounded_yield - 0.03).abs() < 1e-15);
            assert!((q.stochastic_vol_convexity_premium_bps).abs() < 1e-30);
        }
    }

    fn range<T: Real>(rate: T) -> Range<T> {
        let c = T::from_f64;
        Range {
            fixing_times: vec![c(0.25)],
            initial_forwards: vec![rate],
            market_caplet_vols: vec![c(0.3)],
            smile_curvature_eta: c(0.1),
            mean_reversion: c(0.5),
            range_lower: c(-0.01),
            range_upper: c(0.03),
            accrual_coupon_rate: c(0.05),
            call_strike_spread: c(0.),
        }
    }
    #[test]
    fn markov_range_preserves_zero_forwards_and_final_coupon() {
        let q = accrual(&range(Dual2::<1>::variable(0., 0)));
        let p = q.non_callable_range_accrual_npv;
        let logistic = |x: f64| 1. / (1. + (-x).exp());
        let expected = 0.0125 * logistic(0.8) * logistic(2.4);
        assert!(
            p.all_lanes_finite() && (p.val - expected).abs() < 1e-16,
            "{p:?}"
        );
        let delta = expected * (80. * (logistic(2.4) - logistic(0.8)) - 0.25);
        assert!((p.d1[0] - delta).abs() < 2e-14);
        assert_eq!(q.callable_range_accrual_npv.into_parts(), p.into_parts());
        for f in [0.02, -1.25] {
            let q = accrual(&range(f));
            assert_eq!(q.terminal_bond_discount_factor, 1. / (1. + 0.25 * f));
            assert_eq!(q.embedded_bermudan_call_value, 0.);
        }
        let mut huge = range(0.02);
        huge.smile_curvature_eta = 100.;
        let q = accrual(&huge);
        assert!(
            q.numeraire_calibration_max_error < 1e-14
                && q.non_callable_range_accrual_npv.is_finite()
        );
    }

    #[test]
    fn fong_vasicek_covariance_loading_has_the_right_vol_of_vol_jet() {
        // At zero reversions C_0(t) = t^3/6. Differentiate C' at xi=0
        // and integrate the resulting monomials through second order.
        let c = Dual2::<1>::from_value;
        let mut s = fong(c(0.055));
        s.vol_of_vol_xi = Dual2::variable(0., 0);
        s.vol_mean_reversion_gamma = c(0.);
        s.rate_mean_reversion_alpha = c(0.);
        for rho in [-0.5, 0., 0.5] {
            s.correlation_rho = c(rho);
            let loading = price(&s).riccati_variance_loading_c;
            assert!(
                (loading.d1[0] + rho * 32. / 30.).abs() < 1e-7,
                "{loading:?}"
            );
            let second = 128. * (rho * rho / 105. + 1. / 252.);
            assert!((loading.d2[0][0] - second).abs() < 2e-6, "{loading:?}");
        }
    }

    #[test]
    fn markov_range_uses_time_to_next_call_on_an_irregular_grid() {
        // Hold the final coupon distribution, strike and transition law
        // fixed while moving the preceding date and its accrued coupon.
        let continuation = |first: f64| {
            let mut s = range(0.);
            let dt = 1. - first;
            let rate = 0.04;
            let kappa = 0.5 / dt;
            s.fixing_times.push(1.);
            s.fixing_times[0] = first;
            s.initial_forwards.push(rate);
            s.market_caplet_vols.push(0.4 * kappa.exp());
            s.mean_reversion = kappa;
            s.accrual_coupon_rate = (1. + dt * rate) / dt;
            s.call_strike_spread = 0.37 / first;
            let q = accrual(&s);
            assert!(q.embedded_bermudan_call_value > 0.);
            q.callable_range_accrual_npv
                - first * s.accrual_coupon_rate * q.range_accrual_expected_fractions[0]
        };
        assert!((continuation(0.2) - continuation(0.8)).abs() < 1e-13);
    }
}
