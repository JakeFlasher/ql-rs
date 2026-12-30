#[macro_use]
mod common;

mod barrier_first_passage {
    use ql_ad::{Dual2, Real, TapeScope};
    use ql_exotics::{
        GemanYorDoubleBarrierLaplaceConfig, KouWangJumpFirstPassageBarrierSpec,
        PelsserContourDoubleBarrierSpec, PelsserLaplaceDoubleBarrierKnockoutSpec,
        evaluate_geman_yor_double_barrier_probabilistic_laplace as geman_yor,
        evaluate_kou_wang_double_exponential_jump_first_passage_barrier as kou_wang,
        evaluate_pelsser_analytical_contour_double_barrier_option as contour,
        evaluate_pelsser_laplace_double_barrier_knockout_option as corridor_note,
    };

    fn jumps<T: Real>(intensity: T) -> KouWangJumpFirstPassageBarrierSpec<T> {
        let c = T::from_f64;
        KouWangJumpFirstPassageBarrierSpec {
            spot_price_s0: c(100.),
            upper_barrier_h: c(120.),
            risk_free_rate_r: c(0.04),
            diffusive_volatility_sigma: c(0.2),
            jump_intensity_lambda: intensity,
            upward_jump_probability_p: c(0.4),
            upward_jump_decay_eta1: c(3.5),
            downward_jump_decay_eta2: c(2.),
        }
    }

    #[test]
    fn kou_wang_roots_straddle_the_pole_and_discounted_stopped_stock_is_a_martingale() {
        let mut s = jumps(1.8);
        s.diffusive_volatility_sigma = 0.09;
        s.upward_jump_probability_p = 0.8;
        s.upward_jump_decay_eta1 = 1.5;
        let x = kou_wang(&s);
        // High-precision bisection on the two branches of the original Levy exponent.
        assert_eq!(x.first_positive_levy_root_beta1, 1.);
        assert!((x.second_positive_levy_root_beta2 - 673.280_513_494_052_6).abs() < 5e-12);
        assert!((x.first_passage_laplace_transform - 0.278_190_965_089_029_85).abs() < 2e-15);
        for scale in [1e-100, 1., 1e100] {
            for h in [100., 100_f64.next_up(), 120., 500.] {
                s.spot_price_s0 = scale * 100.;
                s.upper_barrier_h = scale * h;
                let x = kou_wang(&s);
                let touch = x.first_passage_laplace_transform;
                let over = x.expected_discounted_jump_overshoot;
                assert!((touch + 3. * over - 100. / h).abs() < 2e-15);
                assert_eq!(over > 0., s.upper_barrier_h > s.spot_price_s0);
            }
        }
    }

    #[test]
    fn kou_wang_rare_jump_risk_includes_the_coalescing_root() {
        let d = kou_wang(&jumps(Dual2::<1>::variable(0., 0)));
        assert_eq!(d.first_passage_laplace_transform.val, 100. / 120.);
        let sensitivity =
            0.4 / 2.5 / (0.02 + 0.04 / 3.5) * (1. - (100_f64 / 120.).powf(2.5)) * (100. / 120.)
                / (3.5 * 3.5);
        assert_eq!(d.expected_discounted_jump_overshoot.val, 0.);
        assert!((d.expected_discounted_jump_overshoot.d1[0] - sensitivity).abs() < 1e-14);
        let y = kou_wang(&jumps(1e-24));
        assert!((y.expected_discounted_jump_overshoot / 1e-24 - sensitivity).abs() < 1e-14);
        let _guard = TapeScope::guard_with_capacity(1024);
        let input = TapeScope::with_active(|t| t.input(0.));
        let z = kou_wang(&jumps(input)).expected_discounted_jump_overshoot;
        assert!((TapeScope::gradient_from(z).gradient(input) - sensitivity).abs() < 1e-14);
    }

    #[test]
    fn corridor_cash_pays_at_first_exit_and_calls_use_the_killed_terminal_law() {
        let mut note = PelsserLaplaceDoubleBarrierKnockoutSpec {
            spot_price_s0: 100.,
            lower_barrier_l: 82.,
            upper_barrier_u: 122.,
            knockout_rebate_r_reb: 7.,
            risk_free_rate_r: 0.04,
            dividend_yield_q: 0.01,
            volatility_sigma: 0.2,
            maturity_years_t: 0.5,
        };
        // Integrate the killed lognormal sine density and then the survival
        // curve against r exp(-rt) for the at-hit payment.
        let a = corridor_note(&note);
        assert!((a.double_barrier_survival_probability - 0.679_571_238_514_630_9).abs() < 3e-14);
        assert!((a.discounted_knockout_rebate_value - 2.214_639_870_202_89).abs() < 3e-13);
        assert!((a.pelsser_double_barrier_total_value - 68.826_122_511_149_86).abs() < 2e-12);
        let b = contour(&PelsserContourDoubleBarrierSpec {
            spot_price: 100.,
            lower_barrier: 82.,
            upper_barrier: 122.,
            volatility: 0.2,
            maturity_years: 0.5,
        });
        assert!((b.double_knock_out_call_price - 2.630_547_914_399_765).abs() < 2e-12);
        assert!((b.immediate_touch_rebate_pv - 0.317_198_267_061_072_85).abs() < 3e-14);
        note.upper_barrier_u = 100.;
        assert_eq!(corridor_note(&note).pelsser_double_barrier_total_value, 7.);
        note.upper_barrier_u = 101.;
        note.volatility_sigma = 0.;
        let det = corridor_note(&note);
        assert_eq!(det.double_barrier_survival_probability, 0.);
        assert!(
            (det.discounted_knockout_rebate_value - 7. * 1.01_f64.powf(-4. / 3.)).abs() < 1e-13
        );
        note.maturity_years_t = 0.;
        assert_eq!(
            corridor_note(&note).pelsser_double_barrier_total_value,
            100.
        );
    }

    #[test]
    fn geman_yor_transform_samples_and_prices_match_independent_spectral_integrals() {
        let a = geman_yor(&GemanYorDoubleBarrierLaplaceConfig::default());
        assert!((a.corridor_survival_probability - 0.678_795_381_346_873).abs() < 3e-14);
        assert!((a.vanilla_call_price - 7.717_787_972_238_98).abs() < 2e-12);
        assert!((a.single_upper_barrier_call_price - 3.415_576_541_470_506).abs() < 2e-12);
        assert!((a.double_barrier_knockout_call_price - 3.398_842_567_897_84).abs() < 2e-12);
        // For each discounted heat-kernel mode replace exp(-λT) with 1/(s+λ)
        // and weight the four samples by Stehfest's n=2 rule.
        for (x, y) in a.laplace_abscissa_contributions.into_iter().zip([
            -5.562_849_126_731_914,
            44.029_348_819_897_635,
            -56.600_222_912_345_21,
            21.253_076_376_142_467,
        ]) {
            assert!((x - y).abs() < 3e-11, "{x} vs {y}");
        }
    }
}

mod barrier_rebate_regressions {
    use ql_ad::{Dual, Dual2, Real, TapeScope, TapeVar};
    use ql_exotics::{
        BarrierOptionSpec, BarrierType, MonitoringFrequency, OptionType, price_barrier_option,
    };

    fn spec<T: Real>(rebate: T, spot: T, barrier_type: BarrierType) -> BarrierOptionSpec<T> {
        BarrierOptionSpec {
            option_type: OptionType::Call,
            barrier_type,
            spot,
            strike: T::from_f64(100.0),
            barrier: T::from_f64(90.0),
            rebate,
            rate: T::from_f64(0.03),
            div_yield: T::zero(),
            vol: T::from_f64(0.2),
            expiry: T::one(),
            monitoring: MonitoringFrequency::Continuous,
        }
    }

    #[test]
    fn nonfinite_live_barrier_terms_do_not_enter_the_gaussian_tail() {
        let b = spec(0., 100., BarrierType::DownIn);
        for invalid in [f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
            for case in [
                BarrierOptionSpec {
                    strike: invalid,
                    rate: 1000.02,
                    ..b
                },
                BarrierOptionSpec { vol: invalid, ..b },
                BarrierOptionSpec { rate: invalid, ..b },
            ] {
                assert!(price_barrier_option(&case).is_nan());
            }
        }
    }

    #[test]
    fn active_zero_rebate_preserves_first_and_mixed_derivatives() {
        for barrier_type in [BarrierType::DownOut, BarrierType::DownIn] {
            let scalar = price_barrier_option(&spec(0.0, 100.0, barrier_type));
            let first_spec = spec(
                Dual::<2>::variable(0.0, 0),
                Dual::variable(100.0, 1),
                barrier_type,
            );
            let first = price_barrier_option(&first_spec);
            let second_spec = spec(
                Dual2::<2>::variable(0.0, 0),
                Dual2::variable(100.0, 1),
                barrier_type,
            );
            let second = price_barrier_option(&second_spec);
            let zero = price_barrier_option(&BarrierOptionSpec {
                rebate: Dual::from_value(0.0),
                ..first_spec
            });
            let unit = price_barrier_option(&BarrierOptionSpec {
                rebate: Dual::from_value(1.0),
                ..first_spec
            });
            // Exact linearity in rebate supplies its coefficient and spot delta, not an FD stencil.
            let coefficient = unit - zero;
            assert!((first.val - scalar).abs() < 1e-12);
            assert!((second.val - scalar).abs() < 1e-12);
            assert!((first.d[0] - coefficient.val).abs() < 1e-12);
            assert!((second.d1[0] - coefficient.val).abs() < 1e-12);
            assert_eq!(first.d[1], zero.d[1]);
            assert!((second.d1[1] - zero.d[1]).abs() < 1e-12);
            assert!(coefficient.d[1].abs() > 1e-3);
            assert!((second.d2[0][1] - coefficient.d[1]).abs() < 1e-12);
            assert!((second.d2[1][0] - coefficient.d[1]).abs() < 1e-12);
            assert_eq!(second.d2[0][0], 0.0);
            if barrier_type == BarrierType::DownOut {
                assert!((first.d[0] - 0.5767431927968611).abs() < 1e-12);
                assert!((second.d1[0] - 0.5767431927968611).abs() < 1e-12);
            }

            let mut hessian_only = Dual2::from_value(0.0);
            hessian_only.d2[0][0] = 1.0;
            let curved = price_barrier_option(&BarrierOptionSpec {
                rebate: hessian_only,
                ..second_spec
            });
            assert_eq!(curved.d1[0], 0.0);
            assert!((curved.d2[0][0] - coefficient.val).abs() < 1e-12);
        }
    }

    #[test]
    fn inactive_zero_rebate_avoids_negative_discriminant_nan() {
        let rate = -0.01;
        let div_yield = -0.03;
        let variance = 0.2 * 0.2;
        let mu = (rate - div_yield - 0.5 * variance) / variance;
        assert!(mu * mu + 2.0 * rate / variance < 0.0);
        let scalar = price_barrier_option(&BarrierOptionSpec {
            rate,
            div_yield,
            ..spec(0.0, 100.0, BarrierType::DownOut)
        });
        let first = price_barrier_option(&BarrierOptionSpec {
            rate: Dual::<2>::variable(rate, 0),
            div_yield: Dual::from_value(div_yield),
            ..spec(
                Dual::from_value(0.0),
                Dual::variable(100.0, 1),
                BarrierType::DownOut,
            )
        });
        let second = price_barrier_option(&BarrierOptionSpec {
            rate: Dual2::<2>::variable(rate, 0),
            div_yield: Dual2::from_value(div_yield),
            ..spec(
                Dual2::from_value(0.0),
                Dual2::variable(100.0, 1),
                BarrierType::DownOut,
            )
        });
        assert!(scalar.is_finite());
        assert!(first.all_lanes_finite());
        assert!(second.all_lanes_finite());
        assert!((first.val - scalar).abs() < 1e-12);
        assert!((second.val - scalar).abs() < 1e-12);
    }

    #[test]
    fn active_zero_rebate_handles_zero_and_roundoff_discriminants() {
        for div_yield in [0.0_f64, -1e-17, 2e-17] {
            let variance = 0.25 * 0.25;
            let rate = -0.5 * variance;
            let mu = (rate - div_yield - 0.5 * variance) / variance;
            let disc = mu * mu + 2.0 * rate / variance;
            assert!(disc.abs() < 1e-14);
            assert_eq!(disc.total_cmp(&0.0), div_yield.total_cmp(&0.0));
            let second_spec = BarrierOptionSpec {
                rate: Dual2::from_value(rate),
                div_yield: Dual2::from_value(div_yield),
                vol: Dual2::from_value(0.25),
                ..spec(
                    Dual2::<2>::variable(0.0, 0),
                    Dual2::variable(100.0, 1),
                    BarrierType::DownOut,
                )
            };
            let active = price_barrier_option(&second_spec);
            let zero = price_barrier_option(&BarrierOptionSpec {
                rebate: Dual2::from_value(0.0),
                ..second_spec
            });
            let coefficient = rebate_coefficient(&second_spec);
            assert!(active.all_lanes_finite());
            assert!(coefficient.all_lanes_finite());
            assert_eq!(active.val, zero.val);
            assert_near(active.d1[0], coefficient.val, 1e-12);
            assert_near(active.d2[0][1], coefficient.d1[1], 1e-12);
        }
    }

    fn with_market<T: Real>(
        base: &BarrierOptionSpec<f64>,
        [rate, div_yield, vol]: [T; 3],
        rebate: T,
    ) -> BarrierOptionSpec<T> {
        BarrierOptionSpec {
            option_type: base.option_type,
            barrier_type: base.barrier_type,
            spot: T::from_f64(base.spot),
            strike: T::from_f64(base.strike),
            barrier: T::from_f64(base.barrier),
            rebate,
            rate,
            div_yield,
            vol,
            expiry: T::from_f64(base.expiry),
            monitoring: base.monitoring,
        }
    }

    fn rebate_coefficient<T: Real>(spec: &BarrierOptionSpec<T>) -> T {
        // Exact linearity in rebate, not a finite-difference approximation.
        price_barrier_option(&BarrierOptionSpec {
            rebate: T::one(),
            ..*spec
        }) - price_barrier_option(&BarrierOptionSpec {
            rebate: T::zero(),
            ..*spec
        })
    }

    fn tape_jet<const N: usize>(
        values: [f64; N],
        evaluate: impl FnOnce([TapeVar<f64>; N]) -> TapeVar<f64>,
    ) -> Dual2<N> {
        let guard = TapeScope::guard_with_hessian();
        let vars = TapeScope::with_active(|tape| values.map(|value| tape.input(value)));
        let output = evaluate(vars);
        let (val, gradient, hessian) = guard.stop().unwrap().value_grad_and_hessian(&output, &vars);
        Dual2 {
            val,
            d1: std::array::from_fn(|i| gradient[i]),
            d2: std::array::from_fn(|i| std::array::from_fn(|j| hessian[i][j])),
        }
    }

    fn assert_near(actual: f64, expected: f64, tolerance: f64) {
        assert!(
            (actual - expected).abs() < tolerance,
            "actual={actual:.17e}, expected={expected:.17e}, tolerance={tolerance:.1e}"
        );
    }

    fn jet_lanes<const N: usize>(jet: Dual2<N>) -> impl Iterator<Item = f64> {
        std::iter::once(jet.val)
            .chain(jet.d1)
            .chain(jet.d2.into_iter().flatten())
    }

    fn assert_jet<const N: usize>(actual: Dual2<N>, expected: Dual2<N>, tolerance: f64) {
        for (a, e) in jet_lanes(actual).zip(jet_lanes(expected)) {
            assert_near(a, e, tolerance * (1.0 + e.abs()));
        }
    }

    fn gl128() -> &'static [(f64, f64); 128] {
        static NODES: std::sync::OnceLock<[(f64, f64); 128]> = std::sync::OnceLock::new();
        NODES.get_or_init(|| {
            let legendre = |x: f64| {
                let (mut previous, mut current) = (1.0, x);
                for n in 2..=128 {
                    (previous, current) = (
                        current,
                        ((2 * n - 1) as f64 * x * current - (n - 1) as f64 * previous) / n as f64,
                    );
                }
                (current, 128.0 * (x * current - previous) / (x * x - 1.0))
            };
            let mut nodes = [(0.0, 0.0); 128];
            for k in 0..64 {
                let mut x = (std::f64::consts::PI * (k as f64 + 0.75) / 128.5).cos();
                for _ in 0..12 {
                    let (p, dp) = legendre(x);
                    let next = x - p / dp;
                    let converged = (next - x).abs() < 1e-15;
                    x = next;
                    if converged {
                        break;
                    }
                }
                let (_, dp) = legendre(x);
                let weight = 1.0 / ((1.0 - x * x) * dp * dp);
                nodes[k] = ((1.0 - x) * 0.5, weight);
                nodes[127 - k] = ((1.0 + x) * 0.5, weight);
            }
            nodes
        })
    }

    fn rebate_only_spec(down: bool, rate: f64) -> BarrierOptionSpec<f64> {
        // These strikes cannot pay before knock-out, isolating the hit rebate.
        BarrierOptionSpec {
            option_type: if down {
                OptionType::Put
            } else {
                OptionType::Call
            },
            barrier: if down { 90.0 } else { 110.0 },
            strike: if down { 80.0 } else { 120.0 },
            rate,
            div_yield: rate - 0.5,
            vol: 1.0,
            ..spec(
                1.0,
                100.0,
                if down {
                    BarrierType::DownOut
                } else {
                    BarrierType::UpOut
                },
            )
        }
    }

    fn full_inputs(base: &BarrierOptionSpec<f64>) -> [f64; 7] {
        [
            base.rebate,
            base.spot,
            base.barrier,
            base.rate,
            base.div_yield,
            base.vol,
            base.expiry,
        ]
    }

    fn with_inputs<T: Real>(
        base: &BarrierOptionSpec<f64>,
        [rebate, spot, barrier, rate, div_yield, vol, expiry]: [T; 7],
    ) -> BarrierOptionSpec<T> {
        BarrierOptionSpec {
            spot,
            barrier,
            rebate,
            rate,
            div_yield,
            vol,
            expiry,
            ..with_market(base, [rate, div_yield, vol], rebate)
        }
    }

    fn first_passage_full_jet(base: &BarrierOptionSpec<f64>) -> Dual2<7> {
        let values = full_inputs(base);
        let [rebate, spot, barrier, r, q, vol, expiry] =
            std::array::from_fn(|i| Dual2::<7>::variable(values[i], i));
        let ell = (barrier / spot).ln();
        let drift = r - q - vol * vol * 0.5;
        let mut integral = Dual2::from_value(0.0);
        // Independent time-domain density, tau=T*u^2, with composite GL128.
        // Extreme/small-distance tests instead use exact-binary 90-digit fixtures.
        for (u, weight) in (0..4).flat_map(|panel| {
            gl128()
                .iter()
                .map(move |&(u, weight)| ((panel as f64 + u) * 0.25, weight * 0.25))
        }) {
            let tau = expiry * (u * u);
            let root = tau.sqrt();
            let z = (ell - drift * tau) / (vol * root);
            let density = (-r * tau - z * z * 0.5).exp() * ell.abs()
                / (vol * tau * root * std::f64::consts::TAU.sqrt());
            integral += density * expiry * (2.0 * u * weight);
        }
        rebate * integral
    }

    // Value, seven gradients, then the upper Hessian triangle, in full_inputs order.
    fn oracle_jet(lanes: [f64; 36]) -> Dual2<7> {
        let mut jet = Dual2::from_value(lanes[0]);
        jet.d1.copy_from_slice(&lanes[1..8]);
        let mut lane = 8;
        for i in 0..7 {
            for j in i..7 {
                jet.d2[i][j] = lanes[lane];
                jet.d2[j][i] = lanes[lane];
                lane += 1;
            }
        }
        jet
    }

    fn assert_relative(actual: f64, expected: f64, tolerance: f64) {
        if expected == 0.0 || expected.is_infinite() || tolerance * expected.abs() == 0.0 {
            assert_eq!(actual, expected);
        } else {
            assert_near(actual, expected, tolerance * expected.abs());
        }
    }

    fn check_rebate_jet(
        base: &BarrierOptionSpec<f64>,
        expected: Dual2<7>,
        tolerance: f64,
        reverse: bool,
    ) -> Dual2<7> {
        let inputs = full_inputs(base);
        let actual = if reverse {
            tape_jet(inputs, |inputs| {
                price_barrier_option(&with_inputs(base, inputs))
            })
        } else {
            let first = price_barrier_option(&with_inputs(
                base,
                std::array::from_fn(|i| Dual::<7>::variable(inputs[i], i)),
            ));
            assert!(first.all_lanes_finite());
            let scalar = price_barrier_option(base);
            assert_relative(scalar, expected.val, tolerance);
            assert_eq!(first.val.to_bits(), scalar.to_bits());
            for (a, e) in std::iter::once(first.val)
                .chain(first.d)
                .zip(std::iter::once(expected.val).chain(expected.d1))
            {
                assert_relative(a, e, tolerance);
            }
            price_barrier_option(&with_inputs(
                base,
                std::array::from_fn(|i| Dual2::<7>::variable(inputs[i], i)),
            ))
        };
        for (lane, (a, e)) in jet_lanes(actual).zip(jet_lanes(expected)).enumerate() {
            assert!(
                if e.is_infinite() {
                    a == e
                } else {
                    (a - e).abs() <= tolerance * e.abs()
                },
                "reverse={reverse}, lane={lane}, actual={a:.17e}, expected={e:.17e}"
            );
        }
        actual
    }

    fn check_full_rebate_jet(base: &BarrierOptionSpec<f64>) -> Dual2<7> {
        let expected = first_passage_full_jet(base);
        assert!(expected.all_lanes_finite());
        check_rebate_jet(base, expected, 1e-12, true);
        check_rebate_jet(base, expected, 1e-12, false)
    }

    #[test]
    fn negative_discriminant_200_down_rebate_full_jets() {
        let jet = check_full_rebate_jet(&rebate_only_spec(true, -100.0));
        assert_relative(jet.val, 1.1408616519187274e40, 1e-14);
        assert_relative(jet.d2[3][3], 2.3927675052217176e39, 1e-13);
    }

    #[test]
    fn negative_discriminant_200_up_rebate_full_jets() {
        let jet = check_full_rebate_jet(&rebate_only_spec(false, -100.0));
        assert_relative(jet.val, 1.0330869331677365e40, 1e-14);
    }

    fn check_discriminant_1000(reverse: bool) {
        let base = rebate_only_spec(false, -500.0);
        check_rebate_jet(&base, first_passage_full_jet(&base), 1e-12, reverse);
    }

    #[test]
    fn negative_discriminant_1000_forward_full_jets() {
        check_discriminant_1000(false);
    }
    #[test]
    fn negative_discriminant_1000_reverse_full_jets() {
        check_discriminant_1000(true);
    }

    fn near_barrier_oracle() -> Dual2<7> {
        // 90-digit original-density moments, using exact binary64 H=99.999999.
        oracle_jet([
            1.1232811939775759e+206,
            1.1232811939775759e+206,
            1.1232811911971821e+212,
            -1.1232812024299941e+212,
            -1.121027855486656e+206,
            1.1232811967579695e+198,
            -1.1232811827447638e+206,
            5.599522815299332e+208,
            0.0,
            1.1232811911971821e+212,
            -1.1232812024299941e+212,
            -1.121027855486656e+206,
            1.1232811967579695e+198,
            -1.1232811827447638e+206,
            5.599522815299332e+208,
            -1.1232812249634914e+210,
            3.3766309514757956e+202,
            -1.1210278639446517e+212,
            2.2465623879551518e+204,
            -1.123281168731558e+212,
            5.599522801439154e+214,
            1.1232811798964965e+210,
            1.1210278751549306e+212,
            -2.246562410420776e+204,
            1.1232811799643698e+212,
            -5.5995228574343825e+214,
            -2.2442866176743672e+203,
            1.1210278330435655e+206,
            2.2420557109958452e+206,
            -5.59952287129456e+208,
            -1.1210278442538439e+206,
            -1.1210278779522798e+206,
            5.59952282915951e+200,
            1.1255344875372476e+206,
            -5.599522759304104e+208,
            2.791362123426717e+211,
        ])
    }

    fn check_small_distance(reverse: bool) {
        let base = BarrierOptionSpec {
            barrier: 99.999999,
            ..rebate_only_spec(true, -500.0)
        };
        check_rebate_jet(&base, near_barrier_oracle(), 1e-12, reverse);
    }

    #[test]
    fn negative_discriminant_small_distance_forward_full_jets() {
        check_small_distance(false);
    }
    #[test]
    fn negative_discriminant_small_distance_reverse_full_jets() {
        check_small_distance(true);
    }

    fn check_geometric_curvature(reverse: bool) {
        let base = BarrierOptionSpec {
            barrier: 100.0 * (-0.002_f64).exp(),
            ..rebate_only_spec(true, -500.0)
        };
        let expected = oracle_jet([
            2.2465578802243115e+211,
            2.2465578802243115e+211,
            1.1232744379466419e+212,
            -1.1255232348698594e+212,
            -2.246544305598223e+211,
            4.4931157604485855e+208,
            -2.2420557601328165e+211,
            1.1199023204809407e+214,
            0.0,
            1.1232744379466419e+212,
            -1.1255232348698594e+212,
            -2.246544305598223e+211,
            4.4931157604485855e+208,
            -2.2420557601328165e+211,
            1.1199023204809407e+214,
            -1.1300276772090718e+210,
            6.766759256442154e+207,
            -1.1255142085592539e+212,
            4.493106756117577e+209,
            -1.1187678247119994e+212,
            5.599489204358341e+214,
            1.1209962275700167e+210,
            1.1277674895062258e+212,
            -4.5021019618371294e+209,
            1.1210075993895093e+212,
            -5.610699389215186e+214,
            4.488581938909361e+208,
            2.2375581012265786e+211,
            4.493079634105516e+211,
            -1.1221421251219027e+214,
            -2.2420422036062537e+211,
            -2.2555215328789378e+211,
            2.239804640961863e+211,
            2.2285629924383073e+211,
            -1.117658036230697e+214,
            5.582713089995536e+216,
        ]);
        let jet = check_rebate_jet(&base, expected, 1e-13, reverse);
        assert_relative(jet.d2[1][2], 6.766759256442154e207, 1e-13);
    }

    #[test]
    fn negative_discriminant_geometric_curvature_forward_full_jets() {
        check_geometric_curvature(false);
    }
    #[test]
    fn negative_discriminant_geometric_curvature_reverse_full_jets() {
        check_geometric_curvature(true);
    }

    #[test]
    fn rebate_subtracted_near_barrier_full_jets() {
        let base = BarrierOptionSpec {
            barrier: 99.999999,
            ..rebate_only_spec(true, -3.0000000000000004)
        };
        let expected = oracle_jet([
            1.0000000418708674,
            1.0000000418708674,
            0.0418708670292732,
            -0.04187086744798187,
            -4.368837804247243e-08,
            1.0000000443461102e-08,
            -3.1870866689452657e-08,
            8.012969923057712e-08,
            0.0,
            0.0418708670292732,
            -0.04187086744798187,
            -4.368837804247243e-08,
            1.0000000443461102e-08,
            -3.1870866689452657e-08,
            8.012969923057712e-08,
            -0.0010187086793893127,
            0.0006000000150965808,
            -0.04368837825304176,
            0.010000000837417346,
            -0.03187086559185585,
            0.08012969903223666,
            -0.0001812913424296755,
            0.04368837868992555,
            -0.010000000937417354,
            0.031870865910564504,
            -0.08012969983353366,
            -1.2593206698219956e-08,
            3.368837716212755e-08,
            8.737675596676975e-08,
            -8.012970003187412e-08,
            -3.3688377499011324e-08,
            -5.36883788046422e-08,
            8.012969942891758e-16,
            2.005335399901553e-08,
            -8.012969842928012e-08,
            1.2019454884586574e-07,
        ]);
        for reverse in [false, true] {
            check_rebate_jet(&base, expected, 1e-12, reverse);
        }
    }

    fn overflow_oracle(rebate: f64) -> Dual2<7> {
        // Small rebate makes every lane finite. Unit rebate has a genuinely
        // unrepresentable C_TT=6.6161119477300567e309, not a finite-output defect.
        let mut jet = oracle_jet([
            1.3180067157430145e+284,
            1.3180067157430145e+304,
            1.2370431362109817e+283,
            -1.3744923735677574e+283,
            -1.4550123087942874e+284,
            1.388658672111621e+283,
            -1.1644891600104746e+284,
            9.338122960104082e+286,
            0.0,
            1.2370431362109817e+303,
            -1.3744923735677575e+303,
            -1.4550123087942875e+304,
            1.388658672111621e+303,
            -1.1644891600104747e+304,
            9.338122960104082e+306,
            -1.6315375696374147e+281,
            4.3832714825159234e+280,
            -1.497433338590296e+283,
            2.621361742964651e+282,
            -9.333428249845654e+282,
            8.764632471489794e+285,
            1.0401835836846277e+281,
            1.6638148206558844e+283,
            -2.9126241588496125e+282,
            1.0370475833161838e+283,
            -9.73848052387755e+285,
            2.901156920586298e+283,
            1.1628455944400748e+284,
            2.8794149488221768e+284,
            -1.0321992410456836e+287,
            -1.301515462206486e+284,
            -1.716569354382102e+284,
            9.838694503527535e+285,
            5.70160486098596e+283,
            -8.25059251712218e+286,
            6.616111947730057e+289,
        ]);
        let scale = rebate / 1e-20;
        jet.val *= scale;
        for i in 1..7 {
            jet.d1[i] *= scale;
            for lane in &mut jet.d2[i][1..] {
                *lane *= scale;
            }
        }
        jet
    }

    fn check_overflow(rebate: f64, reverse: bool) {
        check_rebate_jet(
            &BarrierOptionSpec {
                rebate,
                ..rebate_only_spec(true, -710.0)
            },
            overflow_oracle(rebate),
            1e-13,
            reverse,
        );
    }

    #[test]
    fn finite_output_overflow_forward_full_jets() {
        check_overflow(1e-20, false);
    }

    #[test]
    fn finite_output_overflow_reverse_full_jets() {
        check_overflow(1e-20, true);
    }

    #[test]
    fn finite_output_active_zero_forward_full_jets() {
        check_overflow(0.0, false);
    }

    #[test]
    fn finite_output_active_zero_reverse_full_jets() {
        check_overflow(0.0, true);
    }

    #[test]
    fn finite_output_unit_rebate_forward_full_jets() {
        check_overflow(1.0, false);
    }

    #[test]
    fn finite_output_unit_rebate_reverse_full_jets() {
        check_overflow(1.0, true);
    }

    #[test]
    fn negative_discriminant_active_zero_rebate_full_jets() {
        check_full_rebate_jet(&BarrierOptionSpec {
            rebate: 0.0,
            ..rebate_only_spec(true, -500.0)
        });
    }

    #[test]
    fn negative_discriminant_opposing_exponents_rebate_full_jets() {
        let base = BarrierOptionSpec {
            barrier: 100.0 * (-10.0_f64).exp(),
            strike: 0.001,
            div_yield: -4130.5,
            ..rebate_only_spec(true, -4050.0)
        };
        // mu*ell=-800 and kappa=850: separately exponentiating them gives
        // zero times infinity, although the combined exponent is zero.
        let ell = (base.barrier / base.spot).ln();
        let mu = base.rate - base.div_yield - 0.5;
        let kappa = -0.5 * (mu * mu + 2.0 * base.rate);
        assert_eq!(mu * ell, -800.0);
        assert_eq!(kappa, 850.0);
        assert_eq!(mu * ell - 0.5 * ell * ell + kappa, 0.0);
        check_full_rebate_jet(&base);
    }

    #[test]
    fn zero_discriminant_rebate_preserves_mixed_and_rate_curvature() {
        let base = BarrierOptionSpec {
            rate: -0.03125,
            vol: 0.25,
            ..spec(0.0, 100.0, BarrierType::DownOut)
        };
        let values = [base.rate, base.div_yield, base.vol];
        let coefficient = 0.7482581219100788;
        for (lane, mixed) in [-1.2613897851136406, 1.052415601248521, 1.052152002002419]
            .into_iter()
            .enumerate()
        {
            let mut market = values.map(Dual2::<2>::from_value);
            market[lane] = Dual2::variable(values[lane], 1);
            let forward =
                price_barrier_option(&with_market(&base, market, Dual2::variable(0.0, 0)));
            let reverse = tape_jet([0.0, values[lane]], |[rebate, parameter]| {
                let mut market = values.map(TapeVar::from_f64);
                market[lane] = parameter;
                price_barrier_option(&with_market(&base, market, rebate))
            });
            for jet in [forward, reverse] {
                assert_near(jet.d1[0], coefficient, 2e-15);
                assert_near(jet.d2[0][1], mixed, 8e-15);
                assert_near(jet.d2[1][0], mixed, 8e-15);
                assert_eq!(jet.d2[0][0], 0.0);
            }
            assert_jet(reverse, forward, 1e-13);
        }
        let forward = rebate_coefficient(&with_market(
            &base,
            [
                Dual2::<1>::variable(base.rate, 0),
                Dual2::from_value(base.div_yield),
                Dual2::from_value(base.vol),
            ],
            Dual2::from_value(0.0),
        ));
        let reverse = tape_jet([base.rate], |[rate]| {
            rebate_coefficient(&with_market(
                &base,
                [
                    rate,
                    TapeVar::from_f64(base.div_yield),
                    TapeVar::from_f64(base.vol),
                ],
                TapeVar::from_f64(0.0),
            ))
        });
        for jet in [forward, reverse] {
            assert_near(jet.val, coefficient, 2e-15);
            assert_near(jet.d1[0], -1.2613897851136406, 2e-13);
            assert_near(jet.d2[0][0], -1.2171760905605065, 2e-12);
        }
    }

    #[test]
    fn rebate_jets_match_first_passage_integral_across_discriminant_zero() {
        for down in [true, false] {
            for (rate, div_yield, vol) in [
                (-0.03125, 0.0, 0.25),
                (-0.03125, -1e-17, 0.25),
                (-0.03125, 2e-17, 0.25),
                (-0.03125, -0.01, 0.25),
                (-0.5, -1.0, 1.0),
            ] {
                check_full_rebate_jet(&BarrierOptionSpec {
                    rate,
                    div_yield,
                    vol,
                    ..rebate_only_spec(down, rate)
                });
            }
        }
    }

    #[test]
    fn rebate_negative_series_continuation_down_full_jets() {
        for rate in [-8.0, -16.0] {
            check_full_rebate_jet(&rebate_only_spec(true, rate));
        }
    }
    #[test]
    fn rebate_negative_series_continuation_up_full_jets() {
        for rate in [-8.0, -16.0] {
            check_full_rebate_jet(&rebate_only_spec(false, rate));
        }
    }

    fn check_c2_pair(bases: [BarrierOptionSpec<f64>; 2], tolerance: f64) {
        check_c2_pair_with_oracle(bases, tolerance, first_passage_full_jet);
    }

    fn check_c2_pair_with_oracle(
        bases: [BarrierOptionSpec<f64>; 2],
        tolerance: f64,
        oracle: impl Fn(&BarrierOptionSpec<f64>) -> Dual2<7>,
    ) {
        let jets = bases.map(|base| {
            let values = full_inputs(&base);
            let first = price_barrier_option(&with_inputs(
                &base,
                std::array::from_fn(|i| Dual::<7>::variable(values[i], i)),
            ));
            let forward = price_barrier_option(&with_inputs(
                &base,
                std::array::from_fn(|i| Dual2::<7>::variable(values[i], i)),
            ));
            let reverse = tape_jet(values, |inputs| {
                price_barrier_option(&with_inputs(&base, inputs))
            });
            let expected = oracle(&base);
            assert_relative(price_barrier_option(&base), expected.val, 1e-13);
            for (a, e) in std::iter::once(first.val)
                .chain(first.d)
                .zip(std::iter::once(expected.val).chain(expected.d1))
            {
                assert_near(a, e, 1e-13 * (1.0 + e.abs()));
            }
            for jet in [forward, reverse] {
                assert_jet(jet, expected, 1e-13);
            }
            [forward, reverse]
        });
        for mode in 0..2 {
            for (below, above) in jet_lanes(jets[0][mode]).zip(jet_lanes(jets[1][mode])) {
                assert_near(below, above, tolerance);
            }
        }
    }

    fn check_series_switch(down: bool, threshold: f64) {
        let bases = [threshold.next_down(), threshold.next_up()].map(|disc| {
            let base = BarrierOptionSpec {
                expiry: 0.25,
                ..rebate_only_spec(down, disc * 0.5)
            };
            let mu = base.rate - base.div_yield - 0.5;
            assert_eq!(mu * mu + 2.0 * base.rate, disc);
            let scale = ((base.barrier / base.spot).ln().powi(2) + base.expiry).max(1.0);
            assert_eq!(scale, 1.0);
            base
        });
        // Includes expiry/expiry, formerly omitted. The negative down switch
        // has the stricter 5e-15 limit (and C_TT about -2.0268787909347594).
        check_c2_pair(
            bases,
            if down && threshold < 0.0 {
                5e-15
            } else {
                1e-14
            },
        );
    }

    #[test]
    fn rebate_negative_series_switch_down_is_c2() {
        check_series_switch(true, -6.0);
    }
    #[test]
    fn rebate_negative_series_switch_up_is_c2() {
        check_series_switch(false, -6.0);
    }
    #[test]
    fn rebate_positive_series_switch_down_is_c2() {
        check_series_switch(true, 0.05);
    }
    #[test]
    fn rebate_positive_series_switch_up_is_c2() {
        check_series_switch(false, 0.05);
    }

    #[test]
    fn rebate_scaled_tail_at_six_is_c2() {
        let barrier = 100.0 * (-6.0_f64).exp();
        check_c2_pair(
            [1.0_f64.next_down(), 1.0_f64.next_up()].map(|vol| BarrierOptionSpec {
                barrier,
                strike: barrier * 0.5,
                vol,
                ..rebate_only_spec(true, -10.0)
            }),
            1e-15,
        );
    }

    #[test]
    fn rebate_scaled_tail_switch_is_c2() {
        let barrier = 100.0 * (-1.0_f64).exp();
        check_c2_pair(
            [1.0_f64.next_down(), 1.0_f64.next_up()].map(|vol| BarrierOptionSpec {
                barrier,
                strike: barrier * 0.5,
                vol,
                ..rebate_only_spec(true, -3.0)
            }),
            1e-14,
        );
    }

    fn check_sterbenz_endpoint(down: bool, h: f64) {
        check_c2_pair(
            [h.next_down(), h.next_up()].map(|barrier| BarrierOptionSpec {
                barrier,
                strike: if down { 25.0 } else { 400.0 },
                ..rebate_only_spec(down, -3.0)
            }),
            1e-14,
        );
    }

    #[test]
    fn rebate_sterbenz_lower_endpoint_is_c2() {
        check_sterbenz_endpoint(true, 50.0);
    }
    #[test]
    fn rebate_sterbenz_upper_endpoint_is_c2() {
        check_sterbenz_endpoint(false, 200.0);
    }

    #[test]
    fn rebate_gaussian_distance_switch_is_c2() {
        let h = 100.0 * (-0.001_f64).exp();
        // The adjacent inputs share this 90-digit central reference within
        // 1e-13; ordinary time quadrature cannot resolve this short hit time.
        let expected = oracle_jet([
            1.0041840852483308,
            1.0041840852483308,
            0.04181082220637203,
            -0.041852653940959716,
            -0.004372019754267909,
            0.0010041840852483628,
            -0.0031768981353889735,
            0.00801296589673997,
            0.0,
            0.04181082220637203,
            -0.041852653940959716,
            -0.004372019754267909,
            0.0010041840852483628,
            -0.0031768981353889735,
            0.00801296589673997,
            -0.0010190160800333707,
            0.0006015090663817255,
            -0.04375196652403158,
            0.01008365167468968,
            -0.03166707974588538,
            0.08012957883773818,
            -0.00018316560102086862,
            0.043795740373832694,
            -0.010093740369871236,
            0.031698762664450306,
            -0.0802097484947236,
            -0.0012505804902004007,
            0.003363463649265278,
            0.008742844386916939,
            -0.00802097886263671,
            -0.003366831484934298,
            -0.005379380737651661,
            8.012965896740226e-06,
            0.0019684094575743148,
            -0.008004944917877333,
            0.012019452851592904,
        ]);
        check_c2_pair_with_oracle(
            [h.next_down(), h.next_up()].map(|barrier| BarrierOptionSpec {
                barrier,
                ..rebate_only_spec(true, -3.0)
            }),
            1e-14,
            |_| expected,
        );
    }

    #[test]
    fn rebate_gaussian_tail_switch_is_c2() {
        let barrier = 100.0 * (-5.0_f64).exp();
        check_c2_pair(
            [1.0_f64.next_down(), 1.0_f64.next_up()].map(|vol| BarrierOptionSpec {
                barrier,
                strike: barrier * 0.5,
                vol,
                ..rebate_only_spec(true, -3.0)
            }),
            1e-14,
        );
    }

    fn check_adversarial(
        barrier_type: BarrierType,
        option_type: OptionType,
        strike: f64,
        values: [f64; 7],
        lanes: [f64; 36],
    ) {
        let base = with_inputs(
            &BarrierOptionSpec {
                strike,
                option_type,
                ..spec(0.0, 100.0, barrier_type)
            },
            values,
        );
        let expected = oracle_jet(lanes);
        let forward = check_rebate_jet(&base, expected, 2e-14, false);
        let reverse = check_rebate_jet(&base, expected, 2e-14, true);
        let inactive =
            price_barrier_option(&with_inputs(&base, values.map(Dual2::<7>::from_value)));
        assert_eq!(forward.val.to_bits(), reverse.val.to_bits());
        assert_eq!(forward.val.to_bits(), inactive.val.to_bits());
        if base.rebate == 0.0 {
            let mut curved = values.map(Dual2::<7>::from_value);
            curved[0].d2[0][0] = 1.0;
            let forward = price_barrier_option(&with_inputs(&base, curved));
            let reverse = tape_jet([0.0], |[u]| {
                let mut inputs = values.map(TapeVar::from_f64);
                inputs[0] = u * u * 0.5;
                price_barrier_option(&with_inputs(&base, inputs))
            });
            assert_eq!(forward.val.to_bits(), inactive.val.to_bits());
            assert_eq!(reverse.val.to_bits(), inactive.val.to_bits());
            assert_eq!(forward.d2[0][0], expected.d1[0]);
            assert_eq!(reverse.d2[0][0], expected.d1[0]);
        }
    }

    // Original closed-form jets at 90+ decimal digits, with exact binary64 inputs.
    #[test]
    fn reflection_subnormal_cash() {
        check_adversarial(
            BarrierType::DownOut,
            OptionType::Call,
            1e-300,
            [1e-300, 1e-300, 9e-301, 0.03, 0.0, 0.2, 1.0],
            [
                6.54145398863325e-301,
                0.5767431927968609,
                -2.7669251985207817,
                3.5595956956259904,
                -1.3110804106481779e-300,
                1.0421711427081095e-300,
                2.3927854556110683e-300,
                1.999461332416615e-301,
                0.0,
                -3.535992836230052e+300,
                3.928880929144502e+300,
                -1.758532832222465,
                1.5670257703488608,
                2.254526585525105,
                0.17269667358583654,
                1.5128912558159234e+301,
                -9.419018521437327e+300,
                -2.3630651834370715,
                1.3433873575022792,
                14.182237930577513,
                1.347331837554639,
                3.2701613345740564e+300,
                4.488856686807797,
                -3.841115688594261,
                -17.38750615204274,
                -1.6040849146000402,
                2.15952498333099e-300,
                -1.979104590783121e-300,
                9.511431309862663e-300,
                -2.951515301619819e-301,
                1.974838999777077e-300,
                -9.649948141307595e-300,
                1.7803190853856333e-302,
                -2.0462886093699967e-299,
                -5.645529422685826e-301,
                -2.6525597337337925e-301,
            ],
        );
    }

    #[test]
    fn reflection_huge_cash() {
        check_adversarial(
            BarrierType::DownOut,
            OptionType::Call,
            1e+300,
            [1e+300, 1e+300, 9e+299, 0.03, 0.0, 0.2, 1.0],
            [
                6.54145398863325e+299,
                0.5767431927968609,
                -2.7669251985207812,
                3.5595956956259904,
                -1.311080410648178e+300,
                1.0421711427081097e+300,
                2.3927854556110687e+300,
                1.9994613324166155e+299,
                0.0,
                -3.535992836230052e-300,
                3.928880929144502e-300,
                -1.7585328322224651,
                1.5670257703488608,
                2.254526585525105,
                0.17269667358583657,
                1.5128912558159234e-299,
                -9.41901852143733e-300,
                -2.363065183437069,
                1.343387357502277,
                14.182237930577509,
                1.3473318375546388,
                3.270161334574059e-300,
                4.488856686807794,
                -3.841115688594259,
                -17.38750615204274,
                -1.60408491460004,
                2.159524983330991e+300,
                -1.979104590783122e+300,
                9.511431309862662e+300,
                -2.9515153016198203e+299,
                1.9748389997770782e+300,
                -9.649948141307596e+300,
                1.7803190853856422e+298,
                -2.0462886093699968e+301,
                -5.645529422685827e+299,
                -2.6525597337337927e+299,
            ],
        );
    }

    #[test]
    fn linear_extreme_ratio_gamma() {
        check_adversarial(
            BarrierType::UpOut,
            OptionType::Call,
            2e+150,
            [1.0, 1e-150, 1e+150, 0.0, 0.0, 100.0, 1.0],
            [
                1e-300,
                1e-300,
                1e-150,
                -0.0,
                0.0,
                -1.3815510557964274e-301,
                0.0,
                0.0,
                0.0,
                1e-150,
                -0.0,
                0.0,
                -1.3815510557964274e-301,
                0.0,
                0.0,
                0.0,
                -1e-300,
                0.0,
                -1.3795510557964275e-151,
                0.0,
                0.0,
                0.0,
                -0.0,
                0.0,
                -0.0,
                -0.0,
                -0.0,
                2.7631021115928547e-305,
                -0.0,
                -0.0,
                1.9086833197722235e-302,
                2.763102111592855e-303,
                -0.0,
                -0.0,
                -0.0,
                -0.0,
            ],
        );
    }

    #[test]
    fn tiny_mixed_barrier_rebate() {
        check_adversarial(
            BarrierType::DownOut,
            OptionType::Put,
            5e-151,
            [1e-300, 1e+150, 1e-150, 0.0, 0.0, 100.0, 1.0],
            [
                1e-300,
                1.0,
                -0.0,
                0.0,
                -1.3815510557964274e-301,
                0.0,
                0.0,
                0.0,
                0.0,
                -0.0,
                5.719248270856685e-257,
                -0.13815510557964275,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                -0.0,
                0.0,
                0.0,
                0.0,
                -0.0,
                2e-154,
                -0.0,
                -0.0,
                -0.0,
                1.9086833197722235e-302,
                2.7631021115928547e-305,
                2.763102111592855e-303,
                -0.0,
                -0.0,
                -0.0,
                -0.0,
                -0.0,
                -0.0,
                -0.0,
            ],
        );
    }

    #[test]
    fn positive_discriminant_scaled_tail() {
        check_adversarial(
            BarrierType::DownOut,
            OptionType::Put,
            1.030576811219279e-07,
            [1e+300, 100.0, 2.061153622438558e-07, 700.0, 699.5, 1.0, 1.0],
            [
                1.0087156301272362e-25,
                0.0,
                -3.774268288619904e-26,
                1.8311436117772505e-17,
                -2.071349378663328e-24,
                2.0174312602544723e-24,
                7.750279703265255e-23,
                1.0886953013139115e-90,
                0.0,
                -0.0,
                1.8311436e-317,
                -0.0,
                0.0,
                8e-323,
                0.0,
                1.4499445650643298e-26,
                -6.851512021250264e-18,
                7.739922956371939e-25,
                -7.538449420938536e-25,
                -2.896013990277027e-23,
                -2.1719471261212535e-91,
                3.2352744538192814e-09,
                -3.7551412335849135e-16,
                3.657393286396465e-16,
                1.4050451935022401e-14,
                1.0537531518643503e-82,
                4.2480290782551607e-23,
                -4.137306945485771e-23,
                -1.5873402294689911e-21,
                -2.2862601327592143e-89,
                4.029470708668059e-23,
                1.5459671600141333e-21,
                2.177390602627823e-89,
                5.939076159978227e-20,
                4.5616333125052894e-88,
                -5.459806936089266e-88,
            ],
        );
    }

    #[test]
    fn positive_discriminant_active_zero() {
        check_adversarial(
            BarrierType::DownOut,
            OptionType::Put,
            1.030576811219279e-07,
            [0.0, 100.0, 2.061153622438558e-07, 700.0, 699.5, 1.0, 1.0],
            [
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                -0.0,
                1.8311436e-317,
                -0.0,
                0.0,
                8e-323,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
            ],
        );
    }

    #[test]
    fn knock_in_scaled_survival_rebate() {
        check_adversarial(
            BarrierType::DownIn,
            OptionType::Call,
            1000.0,
            [1e+300, 100.0, 90.0, 746.0, 745.5, 1.0, 1.0],
            [
                8.712274253590902e-26,
                0.0,
                8.23846014861764e-27,
                -9.153844609575156e-27,
                1.3092183315259192e-26,
                -1.0021492585116821e-25,
                -1.870157667996489e-25,
                -6.503696635226237e-23,
                0.0,
                0.0,
                -0.0,
                0.0,
                -0.0,
                -0.0,
                -6.4e-323,
                -9.106468558102447e-29,
                9.644537883164522e-30,
                4.051521116967455e-28,
                -8.643612260314386e-27,
                -1.6790618595313377e-26,
                -6.149964774036259e-24,
                9.099323134731893e-29,
                -4.501690129963839e-28,
                9.60401362257154e-27,
                1.865624288368153e-26,
                6.833294193373622e-24,
                -4.762366074652654e-26,
                3.453147743126735e-26,
                -6.99521519607235e-26,
                -9.805918384564093e-24,
                6.568344841990087e-26,
                2.569679187603724e-25,
                7.475576199429055e-23,
                5.2067558305046355e-25,
                1.395521079812833e-22,
                4.8550018472201696e-20,
            ],
        );
    }

    #[test]
    fn tiny_vol_huge_expiry() {
        check_adversarial(
            BarrierType::DownOut,
            OptionType::Put,
            80.0,
            [1e-300, 100.0, 90.0, 0.0, 0.0, 1e-150, 1e+300],
            [
                9.561896709006668e-301,
                0.9561896709006668,
                -4.353665086924948e-303,
                4.8374056521388305e-303,
                -0.13769471288313528,
                0.06379456070242769,
                7.77677202072026e-152,
                0.0,
                0.0,
                -0.004353665086924948,
                0.00483740565213883,
                -1.3769471288313527e+299,
                6.379456070242768e+298,
                7.77677202072026e+148,
                3.88838601036013e-302,
                7.77677202072026e-306,
                3.973319872058802e-305,
                -0.012291233103029271,
                0.005915151517864288,
                7.688008773391335e-153,
                0.0,
                -9.789695026886258e-305,
                0.013656925670032525,
                -0.0065723905754047655,
                -8.542231970434817e-153,
                -0.0,
                -4.875254830175567e+298,
                7.003258415421258e+298,
                2.2831191856010485e+149,
                -2.3538753603082865e-302,
                -6.432486458365805e+298,
                -1.5827933440589225e+149,
                -1.534510650051844e-302,
                -0.1741140835823614,
                -0.0,
                -0.0,
            ],
        );
    }

    #[test]
    fn huge_vol_tiny_expiry() {
        check_adversarial(
            BarrierType::DownOut,
            OptionType::Put,
            80.0,
            [1e-300, 100.0, 90.0, 0.0, 0.0, 1e+150, 1e-300],
            [
                9.561896709006668e-301,
                0.9561896709006668,
                -4.353665086924948e-303,
                4.837405652138831e-303,
                -0.0,
                0.0,
                0.0,
                0.03888386010360131,
                0.0,
                -0.004353665086924948,
                0.004837405652138831,
                -1.3769471288313528e-301,
                6.379456070242768e-302,
                7.77677202072026e-152,
                3.88838601036013e+298,
                7.776772020720261e-306,
                3.973319872058802e-305,
                -0.0,
                0.0,
                0.0,
                0.003844004386695668,
                -9.789695026886258e-305,
                0.0,
                -0.0,
                -0.0,
                -0.004271115985217408,
                -0.0,
                0.0,
                0.0,
                -2.3538753603082865e-302,
                -0.0,
                -0.0,
                -1.534510650051844e-302,
                -0.0,
                -4.817318168757941e-152,
                -6.297045094739101e+298,
            ],
        );
    }

    #[test]
    fn overflowing_variance_finite_total_vol() {
        check_adversarial(
            BarrierType::DownOut,
            OptionType::Put,
            0.0022699964881242427,
            [
                1e-300,
                100.0,
                0.004539992976248485,
                0.0,
                0.0,
                1e+155,
                1e-310,
            ],
            [
                2e-321,
                2.0007759568037462e-21,
                -1.93e-322,
                4.23008e-318,
                -0.0,
                0.0,
                0.0,
                1.007793539429853e-09,
                0.0,
                -1.9204546339329356e-22,
                4.230082830480186e-18,
                -0.0,
                0.0,
                2.0155870788597e-174,
                1.0077935394298531e+291,
                2e-323,
                -4.0166e-319,
                0.0,
                -0.0,
                -0.0,
                -9.473259270640651e-11,
                7.91545149e-315,
                -0.0,
                0.0,
                0.0,
                2.086624212901019e-06,
                0.0,
                -0.0,
                -0.0,
                -1.058185e-318,
                0.0,
                0.0,
                9.57405e-319,
                0.0,
                9.95196120186983e-163,
                4.875201246991945e+302,
            ],
        );
    }

    #[test]
    fn double_double_endpoint_completion() {
        check_adversarial(
            BarrierType::DownOut,
            OptionType::Put,
            1.208944713072574e-52,
            [
                1.0,
                100.0,
                2.417889426145148e-52,
                -51242187.77838744,
                -51252188.27838744,
                1.0,
                1.0,
            ],
            [
                3.940776021869238e-05,
                3.940776021869238e-05,
                -0.003989424389075526,
                1.649961468848426e+51,
                -0.3989818466358572,
                0.39894243890716957,
                4039.0754485080806,
                49.252097293550925,
                0.0,
                -0.003989424389075526,
                1.649961468848426e+51,
                -0.3989818466358572,
                0.39894243890716957,
                4039.0754485080806,
                49.252097293550925,
                0.403907221707326,
                -1.670330012184729e+53,
                40.39072216752764,
                -40.386732746330594,
                -408893.7229552734,
                -4986.010753931707,
                6.9075326521469406e+106,
                -1.6704950081990617e+55,
                1.6703300121841941e+55,
                1.6911183718073264e+59,
                2.062133487171465e+57,
                4039.471198278872,
                -4039.072216751471,
                -40893411.367731005,
                -498650.72643274354,
                4038.6732746317666,
                40889372.29551425,
                498601.47433545,
                413982675257.4388,
                5048068988.213327,
                61555618.75844327,
            ],
        );
    }

    #[test]
    fn near_touch_narrow_strip() {
        check_adversarial(
            BarrierType::DownOut,
            OptionType::Put,
            100.0,
            [0.0, 100.0, 99.99999999999997, 0.03, 0.0, 0.2, 1.0],
            [
                1.0513029959192534e-59,
                0.9999999999999988,
                3.6989435786526835e-46,
                -1.4795774314610737e-45,
                -1.3141287448990703e-59,
                2.6282574897981695e-60,
                -1.5703838501543846e-58,
                -1.6098077125013567e-59,
                0.0,
                -0.043634469822358,
                0.04363446982235801,
                -8.508128611352432e-15,
                7.385967608351282e-15,
                8.047323014291777e-15,
                5.494884430886049e-16,
                -5.548415367979103e-48,
                -3.9043502162073546e-32,
                -4.623679473315893e-46,
                9.247358946632098e-47,
                -5.525296970612444e-45,
                -5.664007354811921e-46,
                1.5617400864829427e-31,
                1.8494717893263487e-45,
                -3.698943578652749e-46,
                2.2101187882449785e-44,
                2.2656029419247693e-45,
                -2.4639913966857488e-58,
                2.595404271175656e-58,
                2.7514570596324298e-58,
                6.981308957276349e-60,
                -2.6216868460736375e-58,
                -1.1810732094780452e-58,
                -1.396261791455315e-60,
                3.1138691275616156e-57,
                2.4112209142733966e-58,
                4.041972553646582e-59,
            ],
        );
    }

    #[test]
    fn tail_unit_distance_tiny_spot_time() {
        check_adversarial(
            BarrierType::DownOut,
            OptionType::Put,
            18.393972058572118,
            [1.0, 100.0, 36.787944117144235, -3.5, -4.0, 1.0, 1.0],
            [
                2.8305889598016463,
                2.8305889598016463,
                -0.017857166912343,
                0.04854081232558209,
                -4.8649065476892215,
                2.830588959801646,
                4.616305651035946,
                8.012969903223665,
                0.0,
                -0.017857166912343,
                0.04854081232558209,
                -4.8649065476892215,
                2.830588959801646,
                4.616305651035946,
                8.012969903223665,
                -0.00020024662209298951,
                0.0010297348773015,
                -0.002486008966532758,
                0.010448722685673461,
                0.06618771871965841,
                1.3152687590219783e-17,
                -0.004118585685931878,
                0.006757672999112246,
                -0.02840257300707396,
                -0.17991687306280604,
                -3.575271167189322e-17,
                6.45933987036895,
                -2.8305889598016454,
                0.2486008966532762,
                -16.025939806447326,
                0.7962713719140703,
                -3.0791898564549216,
                8.012969903223663,
                -11.483678419655062,
                8.012969903223661,
                20.032424758059157,
            ],
        );
    }

    #[test]
    fn near_touch_down_out_call() {
        check_adversarial(
            BarrierType::DownOut,
            OptionType::Call,
            100.0,
            [0.0, 100.0, 99.99999999999997, 0.03, 0.0, 0.2, 1.0],
            [
                3.5370239524044994e-14,
                0.9999999999999988,
                1.2444796682851107,
                -1.2444796682851096,
                2.508406000139638e-13,
                -2.8621083953800877e-13,
                -4.0131752359057534e-14,
                3.51204276451316e-15,
                0.0,
                -0.043634469822358,
                0.04363446982235801,
                -8.508128611352432e-15,
                7.385967608351282e-15,
                8.047323014291777e-15,
                5.494884430886049e-16,
                -0.018667195024276637,
                0.059856868163783536,
                8.825669005877169,
                -10.07014867416228,
                -1.4120105075779386,
                0.12356901941852118,
                -0.10104654130329045,
                -8.825669005877163,
                10.070148674162272,
                1.412010507577931,
                -0.12356901941852176,
                1.3170126143929937e-12,
                -1.5678532144069575e-12,
                -1.552837184616771e-12,
                1.350672599840765e-13,
                1.8540640539449663e-12,
                1.5929689369758284e-12,
                -1.7394954227263467e-13,
                4.371297524592821e-13,
                -2.2938016472103678e-14,
                -1.7538266122012329e-15,
            ],
        );
    }

    #[test]
    fn near_touch_up_out_put() {
        check_adversarial(
            BarrierType::UpOut,
            OptionType::Put,
            100.0,
            [0.0, 100.0, 100.00000000000003, 0.03, 0.0, 0.2, 1.0],
            [
                2.1893173565690418e-14,
                0.9999999999999989,
                -0.7702975649406327,
                0.7702975649406316,
                -1.9505031663494322e-13,
                1.7315714306925278e-13,
                2.7531925491234037e-14,
                -3.0983169499248925e-15,
                0.0,
                0.03863446982235801,
                -0.038634469822358006,
                5.702726103849554e-15,
                -6.824887106850705e-15,
                3.784066599731182e-15,
                5.494884430886048e-16,
                0.011554463474109477,
                0.024782981997654868,
                6.862722916528336,
                -6.092425351587703,
                -0.9686935108055756,
                0.1090123364152925,
                -0.06112042746941919,
                -6.8627229165283286,
                6.092425351587696,
                0.9686935108055791,
                -0.10901233641529193,
                1.4273686223756318e-12,
                -1.2323183057406886e-12,
                7.191171411010759e-13,
                -8.031754385356666e-14,
                1.0591611626714358e-12,
                -7.466490665923099e-13,
                6.152268723780114e-14,
                -2.481323494419284e-13,
                1.052624203445645e-14,
                1.7414148377635377e-15,
            ],
        );
    }

    #[test]
    fn near_touch_up_out_call() {
        check_adversarial(
            BarrierType::UpOut,
            OptionType::Call,
            100.0,
            [0.0, 100.0, 100.00000000000003, 0.03, 0.0, 0.2, 1.0],
            [
                1.0513029959192523e-59,
                0.9999999999999989,
                -3.698943578652681e-46,
                1.479577431461072e-45,
                -1.3141287448990617e-59,
                2.6282574897980927e-60,
                -1.5703838501543833e-58,
                -1.6098077125013552e-59,
                0.0,
                0.03863446982235801,
                -0.038634469822358006,
                5.702726103849554e-15,
                -6.824887106850705e-15,
                3.784066599731182e-15,
                5.494884430886048e-16,
                5.548415367978942e-48,
                -3.9043502162073524e-32,
                4.623679473315812e-46,
                -9.247358946631304e-47,
                5.525296970612444e-45,
                5.6640073548119186e-46,
                1.5617400864829403e-31,
                -1.8494717893263334e-45,
                3.698943578652613e-46,
                -2.2101187882449765e-44,
                -2.2656029419247665e-45,
                -2.4639913966857484e-58,
                2.5954042711756544e-58,
                2.751457059632409e-58,
                6.981308957276227e-60,
                -2.6216868460736353e-58,
                -1.1810732094780254e-58,
                -1.396261791455199e-60,
                3.113869127561614e-57,
                2.411220914273395e-58,
                4.041972553646579e-59,
            ],
        );
    }

    fn check_full_payoff_handoffs(barrier_type: BarrierType, option_type: OptionType) {
        let down = matches!(barrier_type, BarrierType::DownIn | BarrierType::DownOut);
        for rate in [-0.025_f64, 0.025] {
            let jets = [rate.next_down(), rate.next_up()].map(|r| {
                let base = BarrierOptionSpec {
                    option_type,
                    barrier_type,
                    rate: r,
                    div_yield: rate - 0.5,
                    barrier: if down { 90.0 } else { 110.0 },
                    vol: 1.0,
                    expiry: 0.25,
                    ..spec(1.0, 100.0, barrier_type)
                };
                let values = full_inputs(&base);
                let first = price_barrier_option(&with_inputs(
                    &base,
                    std::array::from_fn(|i| Dual::<7>::variable(values[i], i)),
                ));
                let forward = price_barrier_option(&with_inputs(
                    &base,
                    std::array::from_fn(|i| Dual2::<7>::variable(values[i], i)),
                ));
                let reverse = tape_jet(values, |values| {
                    price_barrier_option(&with_inputs(&base, values))
                });
                assert_eq!(first.val.to_bits(), forward.val.to_bits());
                assert_eq!(reverse.val.to_bits(), forward.val.to_bits());
                assert_eq!(first.d, forward.d1);
                assert_jet(reverse, forward, 2e-15);
                [forward, reverse]
            });
            for mode in 0..2 {
                for (lo, hi) in jet_lanes(jets[0][mode]).zip(jet_lanes(jets[1][mode])) {
                    assert_near(lo, hi, 1e-14);
                }
            }
        }
    }

    macro_rules! handoff_test {
        ($name:ident, $barrier:ident, $option:ident) => {
            #[test]
            fn $name() {
                check_full_payoff_handoffs(BarrierType::$barrier, OptionType::$option);
            }
        };
    }
    handoff_test!(full_handoff_down_out_call, DownOut, Call);
    handoff_test!(full_handoff_down_out_put, DownOut, Put);
    handoff_test!(full_handoff_up_out_call, UpOut, Call);
    handoff_test!(full_handoff_up_out_put, UpOut, Put);
    handoff_test!(full_handoff_down_in_call, DownIn, Call);
    handoff_test!(full_handoff_down_in_put, DownIn, Put);
    handoff_test!(full_handoff_up_in_call, UpIn, Call);
    handoff_test!(full_handoff_up_in_put, UpIn, Put);

    #[test]
    fn survival_rebate_subnormal_diagonal_curvature() {
        check_adversarial(
            BarrierType::DownIn,
            OptionType::Put,
            100.0,
            [1e+300, 100.0, 90.0, 1400.0, 1399.5, 1.0, 1.0],
            [
                8.15718615388817e-310,
                0.0,
                7.7135603285174e-311,
                -8.5706225872414e-311,
                1.2258036576314e-310,
                -9.3829898115196e-310,
                -1.751003674922314e-309,
                -1.142412413891229e-306,
                0.0,
                0.0,
                -0.0,
                0.0,
                -0.0,
                -0.0,
                -0.0,
                -8.5262650223e-313,
                9.0300521532e-314,
                3.7933851708e-312,
                -8.0928988455977e-311,
                -1.5720832188502e-310,
                -1.0802798426595967e-307,
                8.5195748577e-313,
                -4.214872412e-312,
                8.9921098284416e-311,
                1.74675913205577e-310,
                1.2003109362884407e-307,
                -4.4589398213551e-310,
                3.2331361637237e-310,
                -6.5495266654801e-310,
                -1.7197906484409621e-307,
                6.1498536477959e-310,
                2.40595634147033e-309,
                1.3135757601199363e-306,
                4.87501602119139e-309,
                2.4517641728936422e-306,
                1.599946880006454e-303,
            ],
        );
    }

    #[test]
    fn underflowing_variance_finite_total_vol() {
        check_adversarial(
            BarrierType::DownOut,
            OptionType::Put,
            80.0,
            [1e-300, 100.0, 99.9999999999998, 0.0, 0.0, 1e-170, 1e+308],
            [
                0.0,
                4.4784811344149066e-88,
                -0.0,
                0.0,
                -8.91002626443207e-63,
                8.91002626443207e-63,
                1.777123375356634e-215,
                0.0,
                0.0,
                -8.932424298044114e-73,
                8.932424298044132e-73,
                -8.91002626443207e+237,
                8.91002626443207e+237,
                1.777123375356634e+85,
                0.0,
                0.0,
                -0.0,
                1.7726448942222191e-47,
                -1.7726448942222191e-47,
                -3.5266894694475124e-200,
                -0.0,
                0.0,
                -1.7726448942222225e-47,
                1.7726448942222225e-47,
                3.5266894694475193e-200,
                0.0,
                1.768211109712759e+263,
                -1.768211109712759e+263,
                -3.5178018412166926e+110,
                -0.0,
                1.768211109712759e+263,
                3.5178018412166926e+110,
                0.0,
                6.998646800879642e-43,
                0.0,
                0.0,
            ],
        );
    }

    #[test]
    fn huge_normal_tail_keeps_subnormal_rate_lanes() {
        check_adversarial(
            BarrierType::DownOut,
            OptionType::Put,
            80.0,
            [1.0, 100.0, 90.0, 0.0, 0.0, 1e+155, 1.0],
            [
                1.0,
                1.0,
                0.0,
                -0.0,
                -2.1072103131566e-311,
                -0.0,
                -0.0,
                0.0,
                0.0,
                0.0,
                -0.0,
                -2.1072103131566e-311,
                -0.0,
                -0.0,
                0.0,
                -0.0,
                -0.0,
                -2e-312,
                -0.0,
                -0.0,
                0.0,
                0.0,
                2.22222222222e-312,
                0.0,
                0.0,
                -0.0,
                0.0,
                0.0,
                0.0,
                -0.0,
                0.0,
                0.0,
                -0.0,
                0.0,
                -0.0,
                -0.0,
            ],
        );
    }

    fn assert_lane(actual: f64, expected: f64) {
        if expected.is_infinite() {
            assert_eq!(actual, expected);
        } else {
            let ulp = expected.abs().next_up() - expected.abs();
            assert!(
                (actual - expected).abs() <= 1e-14 * expected.abs() + 4.0 * ulp,
                "actual={actual:.17e}, expected={expected:.17e}"
            );
        }
    }

    fn check_scaled_modes(base: &BarrierOptionSpec<f64>, rebate_seed: f64) -> Dual2<7> {
        let values = full_inputs(base);
        let seeds = [rebate_seed, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0];
        let scalar = price_barrier_option(base);
        let first = price_barrier_option(&with_inputs(
            base,
            std::array::from_fn(|i| {
                let mut x = Dual::<7>::from_value(values[i]);
                x.d[i] = seeds[i];
                x
            }),
        ));
        let second = price_barrier_option(&with_inputs(
            base,
            std::array::from_fn(|i| {
                let mut x = Dual2::<7>::from_value(values[i]);
                x.d1[i] = seeds[i];
                x
            }),
        ));
        let reverse = tape_jet(values, |x| {
            price_barrier_option(&with_inputs(
                base,
                std::array::from_fn(|i| (x[i] - values[i]) * seeds[i] + values[i]),
            ))
        });
        let inactive = price_barrier_option(&with_inputs(base, values.map(Dual2::<7>::from_value)));
        let curved = price_barrier_option(&with_inputs(
            base,
            std::array::from_fn(|i| {
                let mut x = Dual2::<7>::from_value(values[i]);
                x.d2[i][i] = seeds[i];
                x
            }),
        ));
        for value in [first.val, second.val, reverse.val, inactive.val, curved.val] {
            assert_eq!(value.to_bits(), scalar.to_bits());
        }
        for i in 0..7 {
            assert_lane(first.d[i], second.d1[i]);
            assert_lane(reverse.d1[i], second.d1[i]);
            assert_eq!(inactive.d1[i], 0.0);
            assert_eq!(curved.d1[i], 0.0);
            for j in 0..7 {
                assert_lane(reverse.d2[i][j], second.d2[i][j]);
                assert_eq!(second.d2[i][j], second.d2[j][i]);
                assert_eq!(inactive.d2[i][j], 0.0);
                assert_lane(curved.d2[i][j], if i == j { second.d1[i] } else { 0.0 });
            }
        }
        second
    }

    fn extreme_spec(
        barrier_type: BarrierType,
        option_type: OptionType,
        [spot, barrier, strike, rebate, rate, div_yield, vol, expiry]: [f64; 8],
    ) -> BarrierOptionSpec<f64> {
        BarrierOptionSpec {
            barrier_type,
            option_type,
            spot,
            barrier,
            strike,
            rebate,
            rate,
            div_yield,
            vol,
            expiry,
            monitoring: MonitoringFrequency::Continuous,
        }
    }

    #[test]
    fn rare_knock_in_and_adjacent_handoffs_keep_local_jets() {
        // Deep out-of-the-money and adjacent one-ULP handoff pairs against independent reflected-Gaussian values.
        for (barrier, strike, rate, vol, expected) in [
            (90.0, 100.0, 1000.0, 1.0, 2.749548521338658e-90),
            (
                77.88007830714048,
                200.0,
                1000.0,
                1.0,
                5.548625684621112e-216,
            ),
            (77.8800783071405, 200.0, 1000.0, 1.0, 5.548625684623138e-216),
            (
                54.881163609402634,
                149.18246976412703,
                700.0,
                2.0,
                3.4481179327563996e-90,
            ),
            (
                54.88116360940264,
                149.18246976412703,
                700.0,
                2.0,
                3.448117932756556e-90,
            ),
        ] {
            let jet = check_scaled_modes(
                &extreme_spec(
                    BarrierType::DownIn,
                    OptionType::Call,
                    [100.0, barrier, strike, 0.0, rate, 0.0, vol, 1.0],
                ),
                1.0,
            );
            assert_lane(jet.val, expected);
            assert_lane(jet.d1[1], -expected * (2.0 * rate / (vol * vol)) / 100.0);
            // The residual finite-horizon time density is below binary64.
            assert_eq!(jet.d1[6], 0.0);
            for i in [1, 2, 3, 5, 6] {
                assert_eq!(jet.d2[i][6], 0.0);
            }
        }
    }

    #[test]
    fn tilted_gaussians_handle_extreme_total_volatility() {
        for (barrier_type, option_type, barrier, vol, expiry, expected) in [
            (BarrierType::DownOut, OptionType::Call, 90.0, 1e5, 1.0, 10.0),
            (
                BarrierType::DownOut,
                OptionType::Call,
                90.0,
                1e305,
                1e305,
                10.0,
            ),
            (
                BarrierType::DownIn,
                OptionType::Call,
                90.0,
                1e305,
                1e305,
                90.0,
            ),
            (
                BarrierType::UpOut,
                OptionType::Put,
                110.0,
                1e305,
                1e305,
                100.0 / 11.0,
            ),
            (
                BarrierType::UpIn,
                OptionType::Put,
                110.0,
                1e305,
                1e305,
                1000.0 / 11.0,
            ),
        ] {
            let jet = check_scaled_modes(
                &extreme_spec(
                    barrier_type,
                    option_type,
                    [100.0, barrier, 100.0, 0.0, 0.0, 0.0, vol, expiry],
                ),
                1.0,
            );
            assert_eq!(jet.val, expected);
            assert_eq!(jet.d2[1][1], 0.0);
            if vol > 1e300 {
                assert_eq!(jet.d1[5], 0.0);
                assert_eq!(jet.d2[3][5], 0.0);
                assert_eq!(jet.d2[4][5], 0.0);
            }
        }
    }

    #[test]
    fn scaled_subnormal_rebate_coefficients_survive_composition() {
        let base = extreme_spec(
            BarrierType::DownOut,
            OptionType::Put,
            [
                100.0,
                2.061153622438558e-7,
                1.030576811219279e-7,
                0.0,
                700.0,
                699.5,
                1.0,
                1.0,
            ],
        );
        let jet = check_scaled_modes(&base, 1e100);
        assert_eq!(jet.val, 0.0);
        assert_lane(jet.d1[0], 1.0087156301272361e-225);
        assert_lane(jet.d2[0][2], 1.8311436117772505e-217);
        assert_lane(jet.d2[0][5], 7.750279703265255e-223);
        let curved = tape_jet([0.0], |[u]| {
            let mut inputs = full_inputs(&base).map(TapeVar::from_f64);
            inputs[0] = u * u * 0.5 * 1e100;
            price_barrier_option(&with_inputs(&base, inputs))
        });
        assert_lane(curved.d2[0][0], 1.0087156301272361e-225);
    }

    #[test]
    fn large_rebate_seed_preserves_exact_zero_curvature() {
        let jet = check_scaled_modes(
            &extreme_spec(
                BarrierType::DownOut,
                OptionType::Put,
                [100.0, 90.0, 80.0, 1.0, 0.0, 0.0, 1.0, 1.0],
            ),
            1e200,
        );
        assert_lane(jet.d1[0], 9.561896709006667e199);
        assert_eq!(jet.d2[0][0], 0.0);
        assert!(jet.all_lanes_finite());
    }

    #[test]
    fn tiny_volatility_paired_black_scholes_greeks() {
        for vol in [1e-20, 1e-305] {
            let jet = check_scaled_modes(
                &extreme_spec(
                    BarrierType::DownOut,
                    OptionType::Call,
                    [100.0, 90.0, 100.0, 0.0, 0.0, 0.0, vol, 1.0],
                ),
                1.0,
            );
            let density = 1.0 / std::f64::consts::TAU.sqrt();
            assert_lane(jet.val, 100.0 * vol * density);
            assert_eq!(jet.d1[1], 0.5);
            assert_eq!(jet.d1[3], 50.0);
            assert_eq!(jet.d1[4], -50.0);
            assert_lane(jet.d2[1][1], density / (100.0 * vol));
            assert_lane(jet.d2[1][5], density * 0.5);
            assert_lane(jet.d2[3][5], -50.0 * density);
            assert_lane(jet.d2[4][5], -50.0 * density);
            assert_lane(jet.d2[5][5], -25.0 * vol * density);
            assert_lane(jet.d2[5][6], 50.0 * density);
            assert!(jet.all_lanes_finite());
        }
        // Nonzero drift must not hide 2*ell-k inside the reflected exponents.
        for (vol, rate, price, vol_time, time_time) in [
            (
                1e-305,
                -1e-305,
                8.33154705876863e-305,
                1.2098536225957167e-304,
                -0.0,
            ),
            (
                1e-20,
                -1e-20,
                8.33154705876863e-20,
                1.2098536225957166e-19,
                -3.766989167188537e-40,
            ),
        ] {
            let jet = check_scaled_modes(
                &extreme_spec(
                    BarrierType::DownOut,
                    OptionType::Call,
                    [100.0, 90.0, 100.0, 0.0, rate, 0.0, vol, 1.0],
                ),
                1.0,
            );
            assert_lane(jet.val, price);
            assert_lane(jet.d2[5][6], vol_time);
            assert_lane(jet.d2[6][6], time_time);
        }
    }

    #[test]
    fn overflowing_hessian_does_not_contaminate_finite_lanes() {
        let jet = check_scaled_modes(
            &extreme_spec(
                BarrierType::DownOut,
                OptionType::Call,
                [100.0, 90.0, 100.0, 0.0, 0.0, 0.0, 1e-305, 1e305],
            ),
            1.0,
        );
        assert_eq!(jet.val, 1.26156626101008e-151);
        assert_eq!(jet.d1[1], 0.5);
        assert_lane(jet.d1[3], 5e306);
        assert_lane(jet.d1[5], 1.26156626101008e154);
        assert!(jet.d2[3][3].is_infinite());
        assert!(jet_lanes(jet).all(|x| !x.is_nan()));
    }

    #[test]
    fn breached_knock_in_discounts_without_a_forward_overflow() {
        for (barrier, vol) in [(100.0, 1.0), (101.0, 1.0), (101.0, 0.0)] {
            let jet = check_scaled_modes(
                &extreme_spec(
                    BarrierType::DownIn,
                    OptionType::Call,
                    [100.0, barrier, 100.0, 0.0, 1000.0, 0.0, vol, 1.0],
                ),
                1.0,
            );
            assert_eq!(jet.val, 100.0);
            assert_eq!(jet.d1[1], 1.0);
            assert_eq!(jet.d1[4], -100.0);
            assert_eq!(jet.d2[4][4], 100.0);
        }
        let jet = check_scaled_modes(
            &extreme_spec(
                BarrierType::DownOut,
                OptionType::Call,
                [100.0, 90.0, 80.0, 0.0, 1000.0, 0.0, 1.0, 0.0],
            ),
            1.0,
        );
        assert_eq!(jet.val, 20.0);
        assert_eq!(jet.d1[1], 1.0);
    }

    #[test]
    fn cleared_rebate_roots_retain_extreme_drift_market_curvature() {
        for (down, rate, dividend, lane, expected) in [
            (true, 0.0, 1e100, 3, 1.053605156578263e-201),
            (true, -1e100, 0.0, 4, -1.17067239619807e-201),
            (false, 1e100, 0.0, 4, 8.664561800393169e-202),
            (false, 0.0, -1e100, 3, -9.531017980432485e-202),
        ] {
            let jet = check_scaled_modes(
                &extreme_spec(
                    if down {
                        BarrierType::DownOut
                    } else {
                        BarrierType::UpOut
                    },
                    if down {
                        OptionType::Put
                    } else {
                        OptionType::Call
                    },
                    [
                        100.0,
                        if down { 90.0 } else { 110.0 },
                        if down { 80.0 } else { 120.0 },
                        1.0,
                        rate,
                        dividend,
                        1.0,
                        1.0,
                    ],
                ),
                1.0,
            );
            assert_lane(jet.d2[lane][5], expected);
            assert_eq!(jet.d1[6], 0.0);
            assert!(jet.all_lanes_finite());
        }
    }

    fn check_extreme_parity(vol: f64, expiry: f64) {
        for (knock_in, knock_out, barrier) in [
            (BarrierType::DownIn, BarrierType::DownOut, 90.0),
            (BarrierType::UpIn, BarrierType::UpOut, 110.0),
        ] {
            for option_type in [OptionType::Call, OptionType::Put] {
                let base = extreme_spec(
                    knock_in,
                    option_type,
                    [100.0, barrier, 100.0, 0.0, 0.0, 0.0, vol, expiry],
                );
                let inc = check_scaled_modes(&base, 1.0);
                let out = check_scaled_modes(
                    &BarrierOptionSpec {
                        barrier_type: knock_out,
                        ..base
                    },
                    1.0,
                );
                let vanilla = check_scaled_modes(
                    &BarrierOptionSpec {
                        barrier: 100.0,
                        ..base
                    },
                    1.0,
                );
                assert_lane(inc.val + out.val, vanilla.val);
                // R is fixed to zero in this identity; rebate lanes do not sum to vanilla.
                for i in 1..7 {
                    assert_lane(inc.d1[i] + out.d1[i], vanilla.d1[i]);
                    for j in 1..7 {
                        assert_lane(inc.d2[i][j] + out.d2[i][j], vanilla.d2[i][j]);
                    }
                }
            }
        }
    }

    #[test]
    fn tiny_volatility_market_jet_in_out_parity() {
        check_extreme_parity(1e-20, 1.0);
    }
    #[test]
    fn extreme_tiny_volatility_market_jet_in_out_parity() {
        check_extreme_parity(1e-305, 1.0);
    }
    #[test]
    fn huge_volatility_market_jet_in_out_parity() {
        check_extreme_parity(1e305, 1e305);
    }

    fn with_eight_inputs<T: Real>(
        base: &BarrierOptionSpec<f64>,
        x: [T; 8],
    ) -> BarrierOptionSpec<T> {
        BarrierOptionSpec {
            strike: x[7],
            ..with_inputs(base, std::array::from_fn(|i| x[i]))
        }
    }

    fn check_eight_modes(base: &BarrierOptionSpec<f64>, seeds: [f64; 8]) -> Dual2<8> {
        let seven = full_inputs(base);
        let values = std::array::from_fn(|i| if i < 7 { seven[i] } else { base.strike });
        let scalar = price_barrier_option(base);
        let first = price_barrier_option(&with_eight_inputs(
            base,
            std::array::from_fn(|i| {
                let mut x = Dual::<8>::from_value(values[i]);
                x.d[i] = seeds[i];
                x
            }),
        ));
        let second = price_barrier_option(&with_eight_inputs(
            base,
            std::array::from_fn(|i| {
                let mut x = Dual2::<8>::from_value(values[i]);
                x.d1[i] = seeds[i];
                x
            }),
        ));
        let reverse = tape_jet([0.0; 8], |u| {
            price_barrier_option(&with_eight_inputs(
                base,
                std::array::from_fn(|i| u[i] * seeds[i] + values[i]),
            ))
        });
        let curved = price_barrier_option(&with_eight_inputs(
            base,
            std::array::from_fn(|i| {
                let mut x = Dual2::<8>::from_value(values[i]);
                x.d2[i][i] = seeds[i];
                x
            }),
        ));
        let curved_reverse = tape_jet([0.0; 8], |u| {
            price_barrier_option(&with_eight_inputs(
                base,
                std::array::from_fn(|i| u[i] * u[i] * 0.5 * seeds[i] + values[i]),
            ))
        });
        let inactive =
            price_barrier_option(&with_eight_inputs(base, values.map(Dual2::<8>::from_value)));
        for value in [
            first.val,
            second.val,
            reverse.val,
            curved.val,
            curved_reverse.val,
            inactive.val,
        ] {
            assert_eq!(value.to_bits(), scalar.to_bits());
        }
        for i in 0..8 {
            assert_lane(first.d[i], second.d1[i]);
            assert_lane(reverse.d1[i], second.d1[i]);
            assert_eq!(curved.d1[i], 0.0);
            assert_eq!(inactive.d1[i], 0.0);
            for j in 0..8 {
                assert_lane(reverse.d2[i][j], second.d2[i][j]);
                assert_eq!(second.d2[i][j], second.d2[j][i]);
                let curvature = if i == j { second.d1[i] } else { 0.0 };
                assert_lane(curved.d2[i][j], curvature);
                assert_lane(curved_reverse.d2[i][j], curvature);
                assert_eq!(inactive.d2[i][j], 0.0);
            }
        }
        second
    }

    fn check_strike_barrier_tie(down: bool) {
        let h: f64 = if down { 90.0 } else { 110.0 };
        for barrier_type in if down {
            [BarrierType::DownIn, BarrierType::DownOut]
        } else {
            [BarrierType::UpIn, BarrierType::UpOut]
        } {
            for option_type in [OptionType::Call, OptionType::Put] {
                for barrier in [h.next_down(), h, h.next_up()] {
                    let jet = check_eight_modes(
                        &extreme_spec(
                            barrier_type,
                            option_type,
                            [100.0, barrier, h, 0.0, 0.03, 0.01, 0.3, 2.0],
                        ),
                        [1.0; 8],
                    );
                    assert!(jet.all_lanes_finite());
                    if barrier_type == BarrierType::DownIn && option_type == OptionType::Put {
                        assert_lane(jet.d2[7][7], 9.75610256309926e-3);
                        if barrier == h {
                            assert_eq!(jet.d2[2][2], 0.0);
                            assert_eq!(jet.d2[2][7], 0.0);
                        } else if barrier < h {
                            // Cubic surviving strip: these lanes cannot be
                            // recovered by subtracting ordinary-sized terms.
                            assert_lane(jet.d1[2], 1.2813849803629593e-32);
                            assert_lane(jet.d2[1][2], 1.1767808038844655e-33);
                        }
                    }
                    if barrier_type == BarrierType::UpIn && option_type == OptionType::Put {
                        assert_lane(jet.d2[2][2], 3.1801204111599513e-2);
                    }
                }
            }
        }
    }

    #[test]
    fn strike_barrier_tie_down_full_eight_input_jets() {
        check_strike_barrier_tie(true);
    }
    #[test]
    fn strike_barrier_tie_up_full_eight_input_jets() {
        check_strike_barrier_tie(false);
    }

    #[test]
    fn breached_put_retains_share_delta_under_large_cash_discount() {
        for (barrier_type, barrier) in [(BarrierType::DownIn, 101.0), (BarrierType::UpIn, 99.0)] {
            let jet = check_eight_modes(
                &extreme_spec(
                    barrier_type,
                    OptionType::Put,
                    [100.0, barrier, 100.0, 0.0, -100.0, 0.0, 1.0, 1.0],
                ),
                [1.0; 8],
            );
            assert_lane(jet.val, 2.6881171418161354e45);
            assert_eq!(jet.d1[1], -1.0);
            assert_eq!(jet.d2[1][1], 0.0);
            assert_eq!(jet.d2[1][7], 0.0);
        }
    }

    #[test]
    fn normal_density_curvature_survives_saturated_cash_cdf() {
        for (barrier_type, barrier) in [(BarrierType::DownIn, 101.0), (BarrierType::UpIn, 99.0)] {
            let jet = check_eight_modes(
                &extreme_spec(
                    barrier_type,
                    OptionType::Call,
                    [100.0, barrier, 100.0, 0.0, 16.5, 0.0, 1.0, 1.0],
                ),
                [1.0; 8],
            );
            assert_lane(jet.d2[1][1], 7.004182134318581e-66);
            assert_lane(jet.d2[7][7], 7.004182134318581e-66);
            assert_lane(jet.d2[1][7], -7.004182134318581e-66);
        }
    }

    #[test]
    fn saturated_knock_out_keeps_tiny_complementary_greeks() {
        let down = check_eight_modes(
            &extreme_spec(
                BarrierType::DownOut,
                OptionType::Call,
                [100.0, 90.0, 100.0, 0.0, 1000.0, 0.0, 1.0, 1.0],
            ),
            [1.0; 8],
        );
        assert_eq!(down.val, 100.0);
        assert_lane(down.d1[3], 5.793877000689097e-91);
        assert_lane(down.d1[5], -1.1587754001378193e-87);
        assert_eq!(down.d1[6], 0.0);
        let up = check_eight_modes(
            &extreme_spec(
                BarrierType::UpOut,
                OptionType::Put,
                [100.0, 110.0, 100.0, 0.0, 0.0, 1000.0, 1.0, 1.0],
            ),
            [1.0; 8],
        );
        assert_eq!(up.val, 100.0);
        assert_lane(up.d1[1], -2.9818382884696987e-80);
    }

    #[test]
    fn discrete_bgk_never_materializes_an_extreme_adjusted_barrier() {
        for (barrier_type, option_type, barrier, expected) in [
            (BarrierType::DownOut, OptionType::Call, 90.0, 100.0),
            (BarrierType::DownIn, OptionType::Call, 90.0, 0.0),
            (BarrierType::UpOut, OptionType::Put, 110.0, 100.0),
        ] {
            let base = BarrierOptionSpec {
                monitoring: MonitoringFrequency::Discrete { observations: 12 },
                ..extreme_spec(
                    barrier_type,
                    option_type,
                    [100.0, barrier, 100.0, 0.0, 0.0, 0.0, 1e5, 1.0],
                )
            };
            assert_eq!(check_eight_modes(&base, [1.0; 8]).val, expected);
        }
        for barrier_type in [
            BarrierType::DownIn,
            BarrierType::DownOut,
            BarrierType::UpIn,
            BarrierType::UpOut,
        ] {
            let down = matches!(barrier_type, BarrierType::DownIn | BarrierType::DownOut);
            let inc = matches!(barrier_type, BarrierType::DownIn | BarrierType::UpIn);
            for option_type in [OptionType::Call, OptionType::Put] {
                let base = BarrierOptionSpec {
                    monitoring: MonitoringFrequency::Discrete { observations: 12 },
                    ..extreme_spec(
                        barrier_type,
                        option_type,
                        [
                            100.0,
                            if down { 90.0 } else { 110.0 },
                            100.0,
                            0.0,
                            0.0,
                            0.0,
                            1e305,
                            1e305,
                        ],
                    )
                };
                let jet = check_eight_modes(&base, [1.0; 8]);
                assert_eq!(
                    jet.val,
                    if inc != (down == option_type.is_call()) {
                        100.0
                    } else {
                        0.0
                    }
                );
            }
        }
    }

    #[test]
    fn discrete_bgk_reflected_and_rebate_maturity_chain_rules() {
        // Independent 520-digit Gaussian/Laplace jets, including moving H_eff.
        for (barrier_type, option_type, value, vol_time, time_time, rebate_time) in [
            (
                BarrierType::DownIn,
                OptionType::Put,
                9.892488415258448,
                11.509659221065615,
                -0.8330960339613068,
                -0.06282557537612252,
            ),
            (
                BarrierType::DownIn,
                OptionType::Call,
                5.048273229381431,
                9.385199925371376,
                -0.28975730157219864,
                -0.06282557537612252,
            ),
            (
                BarrierType::DownOut,
                OptionType::Put,
                1.3531152379461113,
                -0.1683669650749359,
                -0.06474722621410899,
                0.05118742514180348,
            ),
            (
                BarrierType::DownOut,
                OptionType::Call,
                14.74956706399503,
                1.9560923306193028,
                -0.6788048394916029,
                0.05118742514180348,
            ),
            (
                BarrierType::UpIn,
                OptionType::Put,
                2.9939491509308565,
                8.541579583414011,
                -0.19470152628734608,
                -0.05305754181168065,
            ),
            (
                BarrierType::UpIn,
                OptionType::Call,
                18.204099103680544,
                10.667415405737952,
                -1.0366853092668993,
                -0.05305754181168065,
            ),
            (
                BarrierType::UpOut,
                OptionType::Put,
                8.251423572815439,
                2.758700329272087,
                -0.7037535618037004,
                0.040825996711799366,
            ),
            (
                BarrierType::UpOut,
                OptionType::Call,
                1.593510260237652,
                0.6328645069481457,
                0.0675113402874671,
                0.040825996711799366,
            ),
        ] {
            let down = matches!(barrier_type, BarrierType::DownIn | BarrierType::DownOut);
            let base = BarrierOptionSpec {
                monitoring: MonitoringFrequency::Discrete { observations: 12 },
                ..extreme_spec(
                    barrier_type,
                    option_type,
                    [
                        100.0,
                        if down { 90.0 } else { 110.0 },
                        95.0,
                        2.0,
                        0.03,
                        0.01,
                        0.25,
                        2.0,
                    ],
                )
            };
            let jet = check_eight_modes(&base, [1.0; 8]);
            assert_lane(jet.val, value);
            assert_lane(jet.d2[5][6], vol_time);
            assert_lane(jet.d2[6][6], time_time);
            assert_lane(jet.d2[0][6], rebate_time);
        }
    }

    fn check_discrete_scaled_time(vol: f64, expiry: f64, rate_seed: f64) {
        for rebate in [0.0, 2.0] {
            let base = BarrierOptionSpec {
                monitoring: MonitoringFrequency::Discrete { observations: 12 },
                ..extreme_spec(
                    BarrierType::DownOut,
                    OptionType::Call,
                    [100.0, 90.0, 100.0, rebate, 0.0, 0.0, vol, expiry],
                )
            };
            let jet = check_eight_modes(
                &base,
                [1.0, 100.0, 90.0, rate_seed, rate_seed, vol, expiry, 100.0],
            );
            assert!(jet.all_lanes_finite());
            assert_lane(
                jet.val,
                if rebate == 0.0 {
                    21.081316596791716
                } else {
                    22.83785159573818
                },
            );
            assert_lane(
                jet.d2[6][6],
                if rebate == 0.0 {
                    -4.341939077778693
                } else {
                    -4.503558735267743
                },
            );
            assert_lane(jet.d2[0][6], 0.06524481097873784);
        }
    }
    #[test]
    fn discrete_bgk_huge_expiry_retains_scaled_time_curvature() {
        check_discrete_scaled_time(1e-150, 1e300, 1e-300);
    }
    #[test]
    fn discrete_bgk_tiny_expiry_retains_scaled_time_curvature() {
        check_discrete_scaled_time(1e150, 1e-300, 9.999999999999999e299);
    }

    #[test]
    fn deterministic_barriers_pay_the_contractual_cashflow() {
        for barrier_type in [
            BarrierType::DownIn,
            BarrierType::DownOut,
            BarrierType::UpIn,
            BarrierType::UpOut,
        ] {
            let down = matches!(barrier_type, BarrierType::DownIn | BarrierType::DownOut);
            let inc = matches!(barrier_type, BarrierType::DownIn | BarrierType::UpIn);
            for (rate, expiry, monitoring) in [
                (0.03, 1.0, MonitoringFrequency::Continuous),
                (0.03, 0.0, MonitoringFrequency::Continuous),
                (
                    if down { -0.3 } else { 0.3 },
                    1.0,
                    MonitoringFrequency::Continuous,
                ),
                (
                    if down { -0.3 } else { 0.3 },
                    1.0,
                    MonitoringFrequency::Discrete { observations: 12 },
                ),
                (
                    if down { -0.3 } else { 0.3 },
                    1.0,
                    MonitoringFrequency::Discrete { observations: 0 },
                ),
            ] {
                let base = BarrierOptionSpec {
                    monitoring,
                    ..extreme_spec(
                        barrier_type,
                        OptionType::Call,
                        [
                            100.0,
                            if down { 90.0 } else { 110.0 },
                            95.0,
                            2.0,
                            rate,
                            0.01,
                            0.0,
                            expiry,
                        ],
                    )
                };
                let actual = check_eight_modes(&base, [1.0; 8]);
                let seven = full_inputs(&base);
                let x: [Dual2<8>; 8] = std::array::from_fn(|i| {
                    Dual2::variable(if i < 7 { seven[i] } else { base.strike }, i)
                });
                let [rebate, spot, barrier, r, q, _, t, strike] = x;
                let no_hit = rate == 0.03
                    || matches!(
                        monitoring,
                        MonitoringFrequency::Discrete { observations: 0 }
                    );
                let expected = if expiry == 0.0 {
                    if inc {
                        rebate
                    } else {
                        (spot - strike).max_val(Dual2::zero())
                    }
                } else if inc == no_hit {
                    let hit = if inc {
                        t
                    } else {
                        let continuous_hit = (barrier / spot).ln() / (r - q);
                        match monitoring {
                            MonitoringFrequency::Discrete { observations } => {
                                t * ((continuous_hit.val / expiry * observations as f64).ceil()
                                    / observations as f64)
                            }
                            _ => continuous_hit,
                        }
                    };
                    rebate * (-r * hit).exp()
                } else {
                    (spot * (-q * t).exp() - strike * (-r * t).exp()).max_val(Dual2::zero())
                };
                for (a, e) in jet_lanes(actual).zip(jet_lanes(expected)) {
                    assert_lane(a, e);
                }
            }
        }
    }

    fn check_panel_switch(down: bool, rate: f64) {
        // Retain the historical adjacent-rate panel-boundary witnesses. The
        // internal jet is now lifted onto a tape independently of quadrature work.
        let jets = [rate, rate.next_up()].map(|rate| {
            let base = rebate_only_spec(down, rate);
            let inputs = full_inputs(&base);
            let forward = price_barrier_option(&with_inputs(
                &base,
                std::array::from_fn(|i| Dual2::<7>::variable(inputs[i], i)),
            ));
            let reverse = tape_jet(inputs, |inputs| {
                price_barrier_option(&with_inputs(&base, inputs))
            });
            let expected = first_passage_full_jet(&base);
            for jet in [forward, reverse] {
                assert_jet(jet, expected, 1e-13);
            }
            [forward, reverse]
        });
        for mode in 0..2 {
            for (below, above) in jet_lanes(jets[0][mode]).zip(jet_lanes(jets[1][mode])) {
                assert_near(below, above, 1e-14 * (1.0 + above.abs()));
            }
        }
    }

    #[test]
    fn rebate_quadrature_down_panel_switch_is_c2() {
        check_panel_switch(true, -4.061163658769294);
    }
    #[test]
    fn rebate_quadrature_up_panel_switch_is_c2() {
        check_panel_switch(false, -4.002520756463882);
    }
    #[test]
    fn cross_scale_strip_keeps_strike_cash_and_density() {
        for (spot, barrier, strike) in [(1e150, 9e149, 1e-150), (100.0, 90.0, 1e-50)] {
            let base = extreme_spec(
                BarrierType::DownIn,
                OptionType::Call,
                [spot, barrier, strike, 0.0, 0.03, 0.01, 0.3, 2.0],
            );
            let inc = check_eight_modes(&base, [1.0; 8]);
            assert_lane(inc.d1[7], -0.7785852105775093);
            assert_lane(inc.d2[1][7], 1.5579934463154023 / spot);
            assert_lane(inc.d2[5][7], -0.7280645129914036);
            let out = check_eight_modes(
                &BarrierOptionSpec {
                    barrier_type: BarrierType::DownOut,
                    ..base
                },
                [1.0; 8],
            );
            let vanilla = check_eight_modes(
                &BarrierOptionSpec {
                    barrier: spot,
                    ..base
                },
                [1.0; 8],
            );
            assert_market_parity(inc, out, vanilla);
        }
        let jet = check_eight_modes(
            &extreme_spec(
                BarrierType::DownIn,
                OptionType::Call,
                [1e150, 9e149, 1e-150, 0.0, 0.0, 0.0, 100.0, 1.0],
            ),
            [1.0; 8],
        );
        assert_lane(jet.d2[7][7], 2.3505785476460544e-256);
        assert!(jet.d2[7][7] > 0.0);
    }

    fn assert_market_parity(inc: Dual2<8>, out: Dual2<8>, vanilla: Dual2<8>) {
        let check = |a: f64, b: f64, expected: f64| {
            let ulp = |v: f64| v.abs().next_up() - v.abs();
            assert!(
                (a + b - expected).abs()
                    <= 1e-13 * expected.abs() + 8.0 * (ulp(a) + ulp(b) + ulp(expected)),
                "{a:e} + {b:e} != {expected:e}"
            );
        };
        check(inc.val, out.val, vanilla.val);
        for i in 1..8 {
            check(inc.d1[i], out.d1[i], vanilla.d1[i]);
            for j in i..8 {
                check(inc.d2[i][j], out.d2[i][j], vanilla.d2[i][j]);
            }
        }
    }

    #[test]
    fn finite_strip_uses_the_tilted_share_peak() {
        let base = extreme_spec(
            BarrierType::UpOut,
            OptionType::Call,
            [100.0, 110.0, 1e-150, 0.0, -500.0, 0.0, 30.0, 1.0],
        );
        let out = check_eight_modes(&base, [1.0; 8]);
        assert_lane(out.val, 1.0659455518496886);
        assert_lane(out.d1[1], -0.10058900840689239);
        let inc = check_eight_modes(
            &BarrierOptionSpec {
                barrier_type: BarrierType::UpIn,
                ..base
            },
            [1.0; 8],
        );
        assert_lane(inc.val, 98.934_054_448_150_3);
        for (rate, expected) in [
            (-450.09531017980436, 0.25449602400743515),
            (-450.0953101798043, 0.25449602400743454),
        ] {
            assert_lane(
                check_eight_modes(&BarrierOptionSpec { rate, ..base }, [1.0; 8]).val,
                expected,
            );
        }
    }

    #[test]
    fn finite_survival_keeps_saturated_gaussian_complements() {
        let base = extreme_spec(
            BarrierType::UpOut,
            OptionType::Call,
            [1e150, 1.1e150, 1e-150, 0.0, 0.0, -600.0, 30.0, 1.0],
        );
        let jet = check_eight_modes(&base, [1.0; 8]);
        assert_lane(jet.val, 8.597450919778443e138);
        assert!(jet.val > 0.0 && jet.all_lanes_finite());
        let mirror = extreme_spec(
            BarrierType::DownOut,
            OptionType::Put,
            [1.0, 1.0 / 1.1, 1e300, 0.0, -600.0, 0.0, 30.0, 1.0],
        );
        let jet = check_eight_modes(&mirror, [1.0; 8]);
        assert!(jet.val > 0.0 && jet.all_lanes_finite());
    }

    // Independent 600-digit reflected-Gaussian jets at the shared-peak centers.
    fn check_shared_peak(
        barrier_type: BarrierType,
        option_type: OptionType,
        expected: [[f64; 4]; 3],
    ) {
        let down = matches!(barrier_type, BarrierType::DownIn | BarrierType::DownOut);
        let barrier: f64 = if down { 90.0 } else { 110.0 };
        let phi = if option_type == OptionType::Call {
            1.0
        } else {
            -1.0
        };
        for (vol, reference) in [25.0, 30.0, 40.0].into_iter().zip(expected) {
            let center = -(barrier / 100.0).ln() - phi * vol * vol * 0.5;
            for rate in [center.next_down(), center, center.next_up()] {
                let base = extreme_spec(
                    barrier_type,
                    option_type,
                    [
                        100.0,
                        barrier,
                        if phi > 0.0 { 1e-150 } else { 1e150 },
                        0.0,
                        rate,
                        0.0,
                        vol,
                        1.0,
                    ],
                );
                let jet = check_eight_modes(&base, [1.0; 8]);
                assert!(jet_lanes(jet).all(|lane| !lane.is_nan()));
                for (actual, expected) in [jet.val, jet.d1[7], jet.d2[1][7], jet.d2[5][7]]
                    .into_iter()
                    .zip(reference)
                {
                    assert_relative(actual, expected, 2e-12);
                }
                if (barrier_type == BarrierType::DownOut && phi > 0.0)
                    || (barrier_type == BarrierType::UpOut && phi < 0.0)
                {
                    assert_eq!(jet.d2[7][7], 0.0);
                }
            }
        }
    }
    #[test]
    fn shared_peak_adjacent_full_jets() {
        let cases = [
            (
                BarrierType::DownIn,
                OptionType::Call,
                [
                    [
                        99.66196576397985,
                        -9.36232984610551e+107,
                        -4.1514683575826764e+105,
                        5.813687969145026e+108,
                    ],
                    [
                        99.71855046370976,
                        -5.803732328487031e+120,
                        -3.5565836676206722e+118,
                        4.150512922722391e+121,
                    ],
                    [
                        99.78914335259537,
                        -2.9578450222943104e+133,
                        -2.312996350418019e+131,
                        2.0244401945369084e+134,
                    ],
                ],
            ),
            (
                BarrierType::DownIn,
                OptionType::Put,
                [
                    [
                        172086326454302.03,
                        1.7208632645430202e-136,
                        -5.539740782376192e-140,
                        7.511476705079366e-139,
                    ],
                    [
                        3.315137986547922e-46,
                        3.315137986547922e-196,
                        -8.880576678289318e-200,
                        1.198864891351471e-198,
                    ],
                    [3.2941265641186515e-198, 0.0, -0.0, 0.0],
                ],
            ),
            (
                BarrierType::DownOut,
                OptionType::Call,
                [
                    [
                        0.33803423602015364,
                        -5.95131145047077e-06,
                        -6.243452379429981e-07,
                        2.882781109384868e-07,
                    ],
                    [
                        0.28144953629023467,
                        -3.4487384699482405e-06,
                        -3.618067288515483e-07,
                        1.392031677210582e-07,
                    ],
                    [
                        0.21085664740462057,
                        -1.4569142963674492e-06,
                        -1.528461895062631e-07,
                        4.410169726268537e-08,
                    ],
                ],
            ),
            (
                BarrierType::DownOut,
                OptionType::Put,
                [
                    [
                        583683749829.4573,
                        5.8368374982945726e-139,
                        5.539740782376192e-140,
                        -7.511476705079366e-139,
                    ],
                    [
                        9.356775090624831e-49,
                        9.35677509062483e-199,
                        8.880576678289318e-200,
                        -1.198864891351471e-198,
                    ],
                    [6.960561641282947e-201, 0.0, 0.0, -0.0],
                ],
            ),
            (
                BarrierType::UpIn,
                OptionType::Call,
                [
                    [
                        99.69436343987769,
                        -9.414573073561222e+107,
                        -1.4657233140712132e+106,
                        5.838991111178176e+108,
                    ],
                    [
                        99.74550397599256,
                        -5.826242987059354e+120,
                        -8.083276684762445e+118,
                        4.162864623483736e+121,
                    ],
                    [
                        99.80931666853213,
                        -2.964299320025116e+133,
                        -3.610889671426381e+131,
                        2.0274029441442657e+134,
                    ],
                ],
            ),
            (
                BarrierType::UpIn,
                OptionType::Put,
                [
                    [
                        210396104752259.25,
                        2.1039610475225925e-136,
                        6.767444430938821e-140,
                        -7.786283647230656e-139,
                    ],
                    [
                        4.052930511241022e-46,
                        4.052930511241022e-196,
                        1.0849549428303549e-199,
                        -1.2562719046231577e-198,
                    ],
                    [4.026968614599068e-198, 0.0, 0.0, -0.0],
                ],
            ),
            (
                BarrierType::UpOut,
                OptionType::Call,
                [
                    [
                        0.3056365601223119,
                        -1.0537201289678466e+107,
                        1.0012021069571344e+106,
                        6.624035546642074e+107,
                    ],
                    [
                        0.25449602400743454,
                        -4.462673624551397e+119,
                        4.238026805441019e+118,
                        3.219480308127158e+120,
                    ],
                    [
                        0.190683331467866,
                        -1.257814189432793e+132,
                        1.1940995488893908e+131,
                        8.666985954150563e+132,
                    ],
                ],
            ),
            (
                BarrierType::UpOut,
                OptionType::Put,
                [
                    [
                        645018830562.0121,
                        6.450188305620121e-139,
                        -6.767444430938821e-140,
                        7.786283647230656e-139,
                    ],
                    [
                        1.0340864094862028e-48,
                        1.0340864094862028e-198,
                        -1.0849549428303549e-199,
                        1.2562719046231577e-198,
                    ],
                    [7.693427996290282e-201, 0.0, -0.0, 0.0],
                ],
            ),
        ];
        for (barrier_type, option_type, expected) in cases {
            check_shared_peak(barrier_type, option_type, expected);
        }
    }

    fn check_homogeneous_scale(spot: f64, strike: f64) {
        for (barrier_type, ratio) in [
            (BarrierType::DownIn, 0.9),
            (BarrierType::DownOut, 0.9),
            (BarrierType::UpIn, 1.1),
            (BarrierType::UpOut, 1.1),
        ] {
            for option_type in [OptionType::Call, OptionType::Put] {
                for rebate in [0.0, 2.0] {
                    let base = extreme_spec(
                        barrier_type,
                        option_type,
                        [spot, spot * ratio, strike, rebate, 0.03, 0.01, 0.3, 2.0],
                    );
                    let values = [
                        rebate,
                        spot,
                        base.barrier,
                        base.rate,
                        base.div_yield,
                        base.vol,
                        base.expiry,
                        strike,
                    ];
                    let scaled = |u: Dual2<1>| {
                        with_eight_inputs(
                            &base,
                            std::array::from_fn(|i| {
                                if [1, 2, 7].contains(&i) {
                                    (u + 1.0) * values[i]
                                } else {
                                    Dual2::from_value(values[i])
                                }
                            }),
                        )
                    };
                    let jet = price_barrier_option(&scaled(Dual2::variable(0.0, 0)));
                    let reverse = tape_jet([0.0], |[u]| {
                        price_barrier_option(&with_eight_inputs(
                            &base,
                            std::array::from_fn(|i| {
                                if [1, 2, 7].contains(&i) {
                                    (u + 1.0) * values[i]
                                } else {
                                    TapeVar::from_f64(values[i])
                                }
                            }),
                        ))
                    });
                    assert_eq!(jet.d2[0][0], 0.0, "{barrier_type:?} {option_type:?}");
                    assert_eq!(reverse.d2[0][0], 0.0);
                    assert_lane(reverse.d1[0], jet.d1[0]);
                    let u = Dual2::<1>::variable(0.0, 0);
                    let curved = price_barrier_option(&scaled(u + u * u * 0.5));
                    assert_lane(curved.d2[0][0], jet.d1[0]);
                    let curved_reverse = tape_jet([0.0], |[u]| {
                        let common = u + u * u * 0.5 + 1.0;
                        price_barrier_option(&with_eight_inputs(
                            &base,
                            std::array::from_fn(|i| {
                                if [1, 2, 7].contains(&i) {
                                    common * values[i]
                                } else {
                                    TapeVar::from_f64(values[i])
                                }
                            }),
                        ))
                    });
                    assert_lane(curved_reverse.d2[0][0], jet.d1[0]);
                    assert_lane(
                        jet.d1[0],
                        price_barrier_option(&BarrierOptionSpec {
                            rebate: 0.0,
                            ..base
                        }),
                    );
                }
            }
        }
    }
    #[test]
    fn common_large_share_scale_has_exactly_zero_curvature() {
        check_homogeneous_scale(1e150, 1e-150);
    }
    #[test]
    fn common_large_strike_scale_has_exactly_zero_curvature() {
        check_homogeneous_scale(1e-150, 1e150);
    }

    #[test]
    fn deterministic_zero_dividend_crossing_has_exact_zero_rate_lanes() {
        let base = extreme_spec(
            BarrierType::DownOut,
            OptionType::Put,
            [100.0, 95.0, 100.0, 2.0, -0.1, 0.0, 0.0, 1.0],
        );
        let jet = check_eight_modes(&base, [1.0, 1.0, 1.0, 1e150, 1.0, 1.0, 1.0, 1.0]);
        assert_eq!(jet.d1[3], 0.0);
        for i in [0, 1, 2, 3, 6, 7] {
            assert_eq!(jet.d2[3][i], 0.0);
        }
        assert_lane(
            jet.d1[4],
            -base.rebate * base.spot / base.barrier * (base.barrier / base.spot).ln() / base.rate,
        );
        assert_ne!(jet.d2[3][4], 0.0);
    }
}

mod basket_rainbow_suite {
    use ql_ad::Dual;
    use ql_exotics::{DengLiZhouSpreadBasketEngine, RainbowKind, StulzRainbowEngine};
    use ql_vol::black_scholes_price;

    #[test]
    fn rainbow_min_max_and_spread_limits_are_finite() {
        let min = StulzRainbowEngine::price(
            100.0,
            95.0,
            100.0,
            0.03,
            0.01,
            0.02,
            0.2,
            0.25,
            0.4,
            1.0,
            RainbowKind::CallOnMin,
        );
        let max = StulzRainbowEngine::price(
            100.0,
            95.0,
            100.0,
            0.03,
            0.01,
            0.02,
            0.2,
            0.25,
            0.4,
            1.0,
            RainbowKind::CallOnMax,
        );
        let c1 = black_scholes_price(100.0, 100.0, 0.2, 1.0, 0.03, 0.01, true);
        let c2 = black_scholes_price(95.0, 100.0, 0.25, 1.0, 0.03, 0.02, true);
        assert!((min + max - c1 - c2).abs() < 1e-10);
        assert!(
            DengLiZhouSpreadBasketEngine::price_spread(
                100.0, 95.0, 0.0, 0.03, 0.01, 0.02, 0.2, 0.25, 0.4, 1.0, true
            )
            .is_finite()
        );
    }

    #[test]
    fn rainbow_expiry_deterministic_assets_and_nonpositive_strikes() {
        use RainbowKind::*;
        let prices = |k, v1, v2, rho, t| {
            [CallOnMin, CallOnMax, PutOnMin, PutOnMax].map(|kind| {
                StulzRainbowEngine::price(100., 100., k, 0.03, 0.03, 0.03, v1, v2, rho, t, kind)
            })
        };
        assert_eq!(prices(100., 0.2, 0.3, 0.5, 0.), [0.; 4]);
        assert_eq!(prices(100., 0., 0., 0.5, 1.), [0.; 4]);
        let vanilla = black_scholes_price(100., 100., 0.2, 1., 0.03, 0.03, true);
        for (v1, v2, rho, expected) in [
            (0., 0.2, 0.5, [0., vanilla, vanilla, 0.]),
            (0.2, 0., 0.5, [0., vanilla, vanilla, 0.]),
            (0.2, 0.2, 1., [vanilla; 4]),
        ] {
            for (p, e) in prices(100., v1, v2, rho, 1.).into_iter().zip(expected) {
                assert!((p - e).abs() < 1e-12);
            }
        }
        let zero = prices(0., 0.2, 0.3, 0.5, 1.);
        let negative = prices(-5., 0.2, 0.3, 0.5, 1.);
        for i in 0..2 {
            assert!((negative[i] - zero[i] - 5. * (-0.03_f64).exp()).abs() < 1e-12);
            assert_eq!(negative[i + 2], 0.);
        }
        for (rho, v2) in [
            (-1., 0.05),
            ((-1_f64).next_up(), 0.16),
            (1_f64.next_down(), 0.03),
        ] {
            let min = StulzRainbowEngine::price(
                110., 105., 100., 0., 0., 0., 0.01, v2, rho, 1., CallOnMin,
            );
            let cap = black_scholes_price(105., 100., v2, 1., 0., 0., true);
            assert!((0. ..=cap + 1e-12).contains(&min));
        }
        let almost_identical = |kind| {
            StulzRainbowEngine::price(
                100.,
                100.,
                100.,
                0.03,
                0.01,
                0.01,
                0.1,
                0.1,
                1_f64.next_down(),
                1.,
                kind,
            )
        };
        assert!(almost_identical(PutOnMin) >= almost_identical(PutOnMax));
        assert!(almost_identical(CallOnMin) <= almost_identical(CallOnMax));
    }

    #[test]
    fn deterministic_rainbow_leg_retains_exchange_vega() {
        let c = Dual::<1>::from_value;
        let p = StulzRainbowEngine::price(
            c(100.),
            c(100.),
            c(90.),
            c(0.),
            c(0.),
            c(0.),
            Dual::variable(0., 0),
            c(0.2),
            c(0.5),
            c(1.),
            RainbowKind::CallOnMin,
        );
        let vanilla = |k| black_scholes_price(100., k, 0.2, 1., 0., 0., true);
        assert!((p.val - (vanilla(90.) - vanilla(100.))).abs() < 1e-12);
        let expected = 0.5 * 100. * (-0.005_f64).exp() / std::f64::consts::TAU.sqrt();
        assert!((p.d[0] - expected).abs() < 1e-12);
    }
}

mod double_barrier_and_compound_suite {
    use ql_ad::Real;
    use ql_exotics::*;
    use ql_instruments::OptionType;
    use ql_vol::black_scholes_price;

    fn double_spec(
        option_type: OptionType,
        barrier_lo: f64,
        barrier_hi: f64,
        barrier_type: DoubleBarrierType,
    ) -> DoubleBarrierOptionSpec<f64> {
        DoubleBarrierOptionSpec {
            option_type,
            barrier_type,
            spot: 100.0,
            strike: 100.0,
            barrier_lo,
            barrier_hi,
            rate: 0.03,
            div_yield: 0.01,
            vol: 0.25,
            expiry: 1.0,
            series_terms: 20,
        }
    }

    fn compound_spec(
        mother_type: OptionType,
        daughter_type: OptionType,
    ) -> CompoundOptionSpec<f64> {
        CompoundOptionSpec {
            mother_type,
            daughter_type,
            spot: 100.0,
            strike_mother: 5.0,
            strike_daughter: 100.0,
            rate: 0.03,
            div_yield: 0.01,
            vol: 0.20,
            expiry_mother: 0.50,
            expiry_daughter: 1.0,
        }
    }

    #[test]
    fn double_barrier_in_out_parity_and_single_barrier_limits() {
        for &option_type in &[OptionType::Call, OptionType::Put] {
            let vanilla =
                black_scholes_price(100.0, 100.0, 0.25, 1.0, 0.03, 0.01, option_type.is_call());
            let ko = price_double_barrier_option(&double_spec(
                option_type,
                90.0,
                120.0,
                DoubleBarrierType::KnockOut,
            ));
            let ki = price_double_barrier_option(&double_spec(
                option_type,
                90.0,
                120.0,
                DoubleBarrierType::KnockIn,
            ));
            assert!((ko + ki - vanilla).abs() < 1e-12);

            let high = price_double_barrier_option(&double_spec(
                option_type,
                90.0,
                1000.0,
                DoubleBarrierType::KnockOut,
            ));
            let down = price_barrier_option(&BarrierOptionSpec {
                option_type,
                barrier_type: BarrierType::DownOut,
                spot: 100.0,
                strike: 100.0,
                barrier: 90.0,
                rebate: 0.0,
                rate: 0.03,
                div_yield: 0.01,
                vol: 0.25,
                expiry: 1.0,
                monitoring: MonitoringFrequency::Continuous,
            });
            assert!((high - down).abs() < 1e-10);

            let low = price_double_barrier_option(&double_spec(
                option_type,
                0.01,
                115.0,
                DoubleBarrierType::KnockOut,
            ));
            let up = price_barrier_option(&BarrierOptionSpec {
                option_type,
                barrier_type: BarrierType::UpOut,
                spot: 100.0,
                strike: 100.0,
                barrier: 115.0,
                rebate: 0.0,
                rate: 0.03,
                div_yield: 0.01,
                vol: 0.25,
                expiry: 1.0,
                monitoring: MonitoringFrequency::Continuous,
            });
            assert!((low - up).abs() < 1e-10);
        }
    }

    #[test]
    fn double_barrier_dual_greeks_match_central_fd() {
        let base = double_spec(OptionType::Call, 85.0, 120.0, DoubleBarrierType::KnockOut);
        check_ad_vs_fd!(
            [base.spot, base.vol, base.rate, base.div_yield, base.expiry],
            [1e-4; 5],
            |p| price_double_barrier_option(&DoubleBarrierOptionSpec {
                option_type: base.option_type,
                barrier_type: base.barrier_type,
                spot: p[0],
                strike: Real::from_f64(base.strike),
                barrier_lo: Real::from_f64(base.barrier_lo),
                barrier_hi: Real::from_f64(base.barrier_hi),
                rate: p[2],
                div_yield: p[3],
                vol: p[1],
                expiry: p[4],
                series_terms: base.series_terms,
            }),
            1e-6,
            1e-4,
            "double_barrier",
        );
    }

    #[test]
    fn compound_put_call_parity_and_complex_chooser_reduction() {
        for &daughter_type in &[OptionType::Call, OptionType::Put] {
            let call = price_compound_option(&compound_spec(OptionType::Call, daughter_type));
            let put = price_compound_option(&compound_spec(OptionType::Put, daughter_type));
            let daughter =
                black_scholes_price(100.0, 100.0, 0.20, 1.0, 0.03, 0.01, daughter_type.is_call());
            let rhs = daughter - 5.0 * (-0.03_f64 * 0.5).exp();
            assert!((call - put - rhs).abs() < 1e-10);
        }

        let complex = ComplexChooserSpec {
            spot: 100.0,
            strike_call: 100.0,
            strike_put: 100.0,
            choosing_time: 0.5,
            call_expiry: 1.0,
            put_expiry: 1.0,
            rate: 0.03,
            div_yield: 0.01,
            vol: 0.20,
        };
        let expected = price_simple_chooser(100.0, 100.0, 0.03, 0.01, 0.20, 1.0, 0.5);
        assert!((price_complex_chooser(&complex) - expected).abs() < 1e-10);
        let normalized = |spot| {
            price_complex_chooser(&ComplexChooserSpec {
                spot,
                strike_call: 0.918 * spot,
                strike_put: 1.122 * spot,
                choosing_time: 0.1,
                call_expiry: 1.25,
                put_expiry: 1.5,
                ..complex
            }) / spot
        };
        assert!((normalized(1e-12) - normalized(100.)).abs() < 1e-12);
        for (tc, vol, kp, tp) in [
            (0., 0.2, 100., 1.),
            (0.5, 0., 100., 1.),
            (0., 0.2, 110., 2.),
        ] {
            let s = ComplexChooserSpec {
                choosing_time: tc,
                vol,
                strike_put: kp,
                put_expiry: tp,
                rate: 0.01,
                ..complex
            };
            let call = black_scholes_price(
                s.spot,
                s.strike_call,
                vol,
                s.call_expiry,
                s.rate,
                s.div_yield,
                true,
            );
            let put = black_scholes_price(s.spot, kp, vol, tp, s.rate, s.div_yield, false);
            assert!((price_complex_chooser(&s) - call.max(put)).abs() < 1e-12);
        }
    }

    #[test]
    fn compound_same_expiry_uses_single_discounted_terminal_partition() {
        let mut spec = compound_spec(OptionType::Call, OptionType::Call);
        spec.expiry_daughter = spec.expiry_mother;
        let compound = price_compound_option(&spec);
        let expected = black_scholes_price(
            spec.spot,
            spec.strike_mother + spec.strike_daughter,
            spec.vol,
            spec.expiry_mother,
            spec.rate,
            spec.div_yield,
            true,
        );
        assert!((compound - expected).abs() < 1e-12);

        let negative_interval = CompoundOptionSpec {
            expiry_daughter: 0.25,
            ..spec
        };
        assert!(price_compound_option(&negative_interval).is_finite());
    }

    #[test]
    fn compound_and_complex_chooser_dual_greeks_match_fd() {
        let base = compound_spec(OptionType::Call, OptionType::Call);
        check_ad_vs_fd!(
            [
                base.spot,
                base.strike_mother,
                base.rate,
                base.vol,
                base.expiry_mother,
            ],
            [1e-4; 5],
            |p| price_compound_option(&CompoundOptionSpec {
                mother_type: base.mother_type,
                daughter_type: base.daughter_type,
                spot: p[0],
                strike_mother: p[1],
                strike_daughter: Real::from_f64(base.strike_daughter),
                rate: p[2],
                div_yield: Real::from_f64(base.div_yield),
                vol: p[3],
                expiry_mother: p[4],
                expiry_daughter: Real::from_f64(base.expiry_daughter),
            }),
            1e-6,
            1e-4,
            "compound",
        );

        check_ad_vs_fd!(
            [100.0, 0.03, 0.01, 0.20],
            [1e-4; 4],
            |p| price_complex_chooser(&ComplexChooserSpec {
                spot: p[0],
                strike_call: Real::from_f64(100.0),
                strike_put: Real::from_f64(100.0),
                choosing_time: Real::from_f64(0.5),
                call_expiry: Real::from_f64(1.0),
                put_expiry: Real::from_f64(1.0),
                rate: p[1],
                div_yield: p[2],
                vol: p[3],
            }),
            1e-6,
            1e-4,
            "complex_chooser",
        );
    }
}

mod exotics_suite {
    use ql_ad::{Dual, Real};
    use ql_exotics::*;
    use ql_instruments::OptionType;
    use ql_vol::black_scholes_price;

    fn spec(bt: BarrierType, call: bool, k: f64) -> BarrierOptionSpec<f64> {
        BarrierOptionSpec {
            option_type: if call {
                OptionType::Call
            } else {
                OptionType::Put
            },
            barrier_type: bt,
            spot: 100.,
            strike: k,
            barrier: 95.,
            rebate: 0.,
            rate: 0.03,
            div_yield: 0.01,
            vol: 0.25,
            expiry: 1.,
            monitoring: MonitoringFrequency::Continuous,
        }
    }
    #[test]
    fn barrier_in_out_parity_all_branches() {
        for &call in &[true, false] {
            for &k in &[90., 95., 110.] {
                let v = black_scholes_price(100., k, 0.25, 1., 0.03, 0.01, call);
                let di = price_barrier_option(&spec(BarrierType::DownIn, call, k));
                let do_ = price_barrier_option(&spec(BarrierType::DownOut, call, k));
                let ui = price_barrier_option(&spec(BarrierType::UpIn, call, k));
                let uo = price_barrier_option(&spec(BarrierType::UpOut, call, k));
                assert!(
                    (di + do_ - v).abs() < 1e-10,
                    "down {call} {k} {}",
                    di + do_ - v
                );
                assert!((ui + uo - v).abs() < 1e-10, "up {call} {k} {}", ui + uo - v);
            }
        }
    }
    #[test]
    fn asian_and_heston_variance() {
        let g = price_geometric_asian_continuous(100., 100., 0.03, 0., 0.2, 1., OptionType::Call);
        let a = price_turnbull_wakeman_arithmetic_asian(
            100.,
            100.,
            0.03,
            0.,
            0.2,
            &[0.25, 0.5, 0.75, 1.],
            1.,
            0,
            0.,
            OptionType::Call,
        );
        assert!(g > 0. && a > g);
        let v = heston_analytical_fair_variance(0.09, 1., 0.04, 1.);
        assert!(v > 0.04 && v < 0.09);
        let small = heston_integrated_variance_var(0.04, 1e-8, 0.04, 0.3, 1.0);
        assert!((small - 0.04 * 0.3 * 0.3 / 3.).abs() < 1e-11);
    }
    #[test]
    fn barrier_dual_greeks_live() {
        let s = spec(BarrierType::DownOut, true, 110.);
        check_ad_vs_fd!(
            [s.spot, s.vol, s.rate, s.div_yield, s.expiry],
            [1e-4; 5],
            |p| price_barrier_option(&BarrierOptionSpec {
                spot: p[0],
                strike: Real::from_f64(s.strike),
                barrier: Real::from_f64(s.barrier),
                rebate: Real::from_f64(s.rebate),
                rate: p[2],
                div_yield: p[3],
                vol: p[1],
                expiry: p[4],
                option_type: s.option_type,
                barrier_type: s.barrier_type,
                monitoring: s.monitoring,
            }),
            1e-6,
            1e-4,
            "barrier_down_out",
        );
        let d = BarrierOptionSpec {
            spot: Dual::<5>::variable(s.spot, 0),
            strike: Dual::from_value(s.strike),
            barrier: Dual::from_value(s.barrier),
            rebate: Dual::from_value(0.),
            rate: Dual::variable(s.rate, 2),
            div_yield: Dual::variable(s.div_yield, 3),
            vol: Dual::variable(s.vol, 1),
            expiry: Dual::variable(s.expiry, 4),
            option_type: s.option_type,
            barrier_type: s.barrier_type,
            monitoring: s.monitoring,
        };
        let dual_res = price_barrier_option(&d);
        let (p, greeks) = barrier_option_greeks_dual5(&s);
        crate::common::assert_close(p, dual_res.val, 1e-12, "barrier dual5 primal");
        for (j, &greek) in greeks.iter().enumerate() {
            let expected = if j == 4 {
                -dual_res.d[4]
            } else {
                dual_res.d[j]
            };
            crate::common::assert_close(greek, expected, 1e-12, &format!("barrier dual5 lane {j}"));
        }
    }

    #[test]
    fn bgk_monitoring_and_variance_swap() {
        let mut s = spec(BarrierType::DownOut, true, 100.);
        let cont = price_barrier_option(&s);
        let mut previous = cont;
        for n in [4, 12, 52, 252, 100_000] {
            s.monitoring = MonitoringFrequency::Discrete { observations: n };
            let p = price_barrier_option(&s);
            assert!(p.is_finite());
            previous = p;
        }
        assert!(previous > 0.0 && cont > 0.0);
        let mut q = Vec::new();
        for i in 1..=101 {
            let k = 50.0 + i as f64;
            q.push(VarianceSwapStrikeQuote {
                strike: k,
                implied_vol: 0.2,
            });
        }
        let (_, vol) = replicate_variance_swap_fair_strike(100., 0.03, 0., 1., 100., &q);
        assert!((vol - 0.2).abs() < 5e-4);
        assert!(volatility_swap_convexity_adjustment(0.04, 0.0001) < 0.2);
    }

    fn swap_strip<T: Real>(spot: T, cut: T, vols: [T; 3]) -> GammaSwapAndVarOptionSpec<T> {
        GammaSwapAndVarOptionSpec {
            spot,
            rate: T::from_f64(0.04),
            div_yield: T::from_f64(0.015),
            expiry: T::from_f64(1.25),
            cut_strike: cut,
            variance_strike: T::from_f64(0.04),
            quotes: [80., 100., 120.]
                .into_iter()
                .zip(vols)
                .map(|(k, implied_vol)| VarianceSwapStrikeQuote {
                    strike: T::from_f64(k),
                    implied_vol,
                })
                .collect(),
            heston: ql_models::HestonParams {
                v0: T::from_f64(0.04),
                kappa: T::one(),
                theta: T::from_f64(0.04),
                sigma_v: T::from_f64(0.3),
                rho: T::zero(),
            },
            is_variance_call: true,
        }
    }

    fn corridor<T: Real>(s: &GammaSwapAndVarOptionSpec<T>, lo: T, hi: T) -> T {
        replicate_corridor_variance_swap_fair_strike(
            s.spot,
            s.rate,
            s.div_yield,
            s.expiry,
            s.cut_strike,
            lo,
            hi,
            &s.quotes,
        )
        .0
    }

    #[test]
    fn variance_and_gamma_strips_preserve_flat_and_zero_volatility() {
        for vol in [0., 0.2] {
            for cut in [60., 88., 100., 115., 150.] {
                let spec = swap_strip(100., cut, [vol; 3]);
                let report = price_gamma_swap_and_variance_option(&spec);
                assert!((report.fair_variance_strike - vol * vol).abs() < 1e-14);
                assert!((report.fair_gamma_swap_strike - vol * vol).abs() < 1e-14);
                assert!((corridor(&spec, 0., 1e6) - report.fair_variance_strike).abs() < 1e-14);
                let parts = corridor(&spec, 70., 100.) + corridor(&spec, 100., 140.);
                assert!((parts - corridor(&spec, 70., 140.)).abs() < 1e-12);
            }
        }
        let quotes = swap_strip(100., 100., [0.2; 3]).quotes;
        let (left, _) = replicate_corridor_variance_swap_fair_strike(
            100., 0., 0., 1e-24, 100., 0., 100., &quotes,
        );
        assert!((left - 0.02).abs() < 1e-14);
    }

    #[test]
    fn variance_swaps_keep_small_jump_moments_and_deterministic_limits() {
        type D = ql_ad::Dual2<1>;
        let c = D::from_value;
        let heston = ql_models::HestonParams {
            v0: c(0.),
            kappa: c(1.),
            theta: c(0.),
            sigma_v: c(0.),
            rho: c(0.),
        };
        for (mu, sigma) in [(1e-20, 0.), (-1e-16, 0.), (0., 1e-10), (-5e15, 1e8)] {
            let p = ql_models::BatesParams {
                heston,
                lambda: c(1.),
                mu_j: D::variable(mu, 0),
                sigma_j: c(sigma),
            };
            let v = bates_analytical_fair_variance_log(&p, c(1.));
            let x = mu + 0.5 * sigma * sigma;
            // E[J] and E[exp(J)-1] cancel to first order in a small log jump.
            let want = sigma * sigma + x * x;
            assert!((v.val / want - 1.).abs() < 1e-14, "{v:?}");
            assert!((v.d1[0] - 2. * x.exp_m1()).abs() <= 1e-14 * x.abs());
            assert!((v.d2[0][0] - 2. * x.exp()).abs() < 1e-14);
        }
        let mut bates = ql_models::BatesParams {
            heston,
            lambda: c(0.),
            mu_j: c(0.),
            sigma_j: c(1e200),
        };
        assert_eq!(bates_analytical_fair_variance_log(&bates, c(1.)).val, 0.);
        assert_eq!(bates_analytical_fair_variance_qv(&bates, c(1.)).val, 0.);
        bates.lambda = c(1e-200);
        assert!((bates_analytical_fair_variance_qv(&bates, c(1.)).val / 1e200 - 1.).abs() < 1e-14);
        for v in [0., 1e-240, 1e-32, 0.04] {
            assert_eq!(
                heston_volatility_swap_fair_strike(v, 1., v, 0., 1.),
                v.sqrt()
            );
        }
        let v = volatility_swap_convexity_adjustment(D::variable(1e-20, 0), c(1e-41));
        assert!((v.val / 1e-10 - 0.9875).abs() < 1e-15);
        assert!((v.d1[0] / 1e10 - 0.51875).abs() < 1e-15);
    }

    #[test]
    fn variance_notional_scaling_avoids_overflow_in_strike_squared_and_cash() {
        let tiny = variance_swap_npv(1e80, 1e-250, 1e-320, 1.);
        assert!((tiny / (1e-320 / 1e-250 * 5e79) - 1.).abs() < 1e-14);
        assert_eq!(variance_swap_npv(1e-200, 1e200, 0., 1.), -0.5);
        let k = Dual::<1>::variable(0.2, 0);
        let npv = variance_swap_npv(
            Dual::from_value(40.),
            k,
            Dual::from_value(k.val * k.val),
            Dual::from_value(0.95),
        );
        assert_eq!(npv.val, 0.);
        assert!((npv.d[0] + 38.).abs() < 1e-14);
    }

    #[test]
    fn near_zero_reversion_preserves_initial_variance_and_the_drift_term() {
        let c = ql_ad::Dual2::<1>::from_value;
        for (v0, k, theta) in [(1e-40, 0., 1.), (0., 1e-20, 1.), (0., 1e-16, 1e16)] {
            let kappa = ql_ad::Dual2::variable(k, 0);
            let v = heston_integrated_variance_var(c(v0), kappa, c(theta), c(1.), c(1.));
            let m = heston_analytical_fair_variance(c(v0), kappa, c(theta), c(1.));
            assert!((m.val / (v0 + k * theta * 0.5) - 1.).abs() < 1e-14);
            assert!((v.val / (v0 / 3. + k * theta / 12.) - 1.).abs() < 1e-14);
            assert!((v.d1[0] / theta - 1. / 12.).abs() < 1e-14);
            assert!((v.d2[0][0] / theta + 2. / 15.).abs() < 1e-14);
        }
    }

    #[test]
    fn heston_variance_moment_curvatures_match_integrated_variance_weights() {
        type D = ql_ad::Dual2<1>;
        let c = D::from_value;
        let rule = ql_math::quadrature::gauss_legendre(16);
        let points = || {
            rule.nodes()
                .iter()
                .zip(rule.weights())
                .map(|(&x, &w)| (0.5 * (1. + x), 0.5 * w))
        };
        for kappa in [0., 1e-6, 1e-3, 0.5, 0.5001, 2.] {
            let k = D::variable(kappa, 0);
            let (mut mean, mut variance) = (c(0.), c(0.));
            for (s, w) in points() {
                let expected_v = c(0.04) + (-k * s).exp() * 0.05;
                let remaining = 1. - s;
                let exposure = points().fold(c(0.), |b, (x, p)| {
                    b + (-k * (remaining * x)).exp() * (remaining * p)
                });
                mean += expected_v * w;
                variance += expected_v * exposure * exposure * w;
            }
            let m = heston_analytical_fair_variance(c(0.09), k, c(0.04), c(1.));
            let v = heston_integrated_variance_var(c(0.09), k, c(0.04), c(1.), c(1.));
            for (got, reference) in [(m, mean), (v, variance)] {
                assert!((got.val - reference.val).abs() < 1e-13);
                assert!((got.d1[0] - reference.d1[0]).abs() < 1e-13);
                assert!(
                    (got.d2[0][0] - reference.d2[0][0]).abs() < 1e-13,
                    "kappa={kappa}, {got:?} vs {reference:?}"
                );
            }
        }
    }

    #[test]
    fn deterministic_variance_option_has_only_intrinsic_and_right_vega() {
        let c = Dual::<1>::from_value;
        let mut s = swap_strip(c(100.), c(100.), [c(0.2); 3]);
        s.heston.kappa = c(0.);
        s.heston.sigma_v = Dual::variable(0., 0);
        let discount = (-s.rate.val * s.expiry.val).exp();
        let right_vega = discount * (0.04 * s.expiry.val / (3. * std::f64::consts::TAU)).sqrt();
        for call in [true, false] {
            s.is_variance_call = call;
            s.variance_strike = c(0.04);
            let report = price_gamma_swap_and_variance_option(&s);
            assert_eq!(report.std_realized_variance.val, 0.);
            assert_eq!(report.variance_option_price.val, 0.);
            assert!((report.variance_option_price.d[0] - right_vega).abs() < 1e-14);
            s.variance_strike = c(if call { 0.03 } else { 0.05 });
            let price = price_gamma_swap_and_variance_option(&s).variance_option_price;
            assert!((price.val - discount * 0.01).abs() < 1e-14);
            assert_eq!(price.d[0], 0.);
        }
    }

    #[test]
    fn corridor_bound_deltas_equal_signed_option_premiums_at_smile_knots() {
        let c = Dual::<2>::from_value;
        let s = swap_strip(c(100.), c(100.), [c(0.31), c(0.22), c(0.19)]);
        for i in 0..2 {
            let lo = s.quotes[i].strike.val;
            let hi = s.quotes[i + 1].strike.val;
            let value = corridor(&s, Dual::variable(lo, 0), Dual::variable(hi, 1));
            for (j, sign) in [-1., 1.].into_iter().enumerate() {
                let q = s.quotes[i + j];
                let k = q.strike.val;
                let t = s.expiry.val;
                let f = s.spot.val * ((s.rate.val - s.div_yield.val) * t).exp();
                let premium = ql_vol::black76_undiscounted(f, k, q.implied_vol.val, t, k >= f);
                let expected = sign * 2. * premium / (t * k * k);
                assert!((value.d[j] - expected).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn smile_strips_match_direct_discounted_option_quadrature() {
        for expiry in [1.25, 1e-5] {
            let s = GammaSwapAndVarOptionSpec {
                expiry,
                ..swap_strip(100., 100., [0.31, 0.22, 0.19])
            };
            let f = s.spot * ((s.rate - s.div_yield) * s.expiry).exp();
            // Integrate OTM premiums in log strikes scaled by sqrt(T) to resolve short expiries.
            let integrate = |bounds: &[f64], gamma: bool| {
                let z = |k: f64| ((k / f).ln() / expiry.sqrt()).clamp(-4., 4.);
                let integrand = |u: f64| {
                    let k = f * (u * expiry.sqrt()).exp();
                    let m = (k - 100.).clamp(-20., 20.);
                    let vol = 0.22 - m * if m < 0. { 0.0045 } else { 0.0015 };
                    let price =
                        black_scholes_price(s.spot, k, vol, s.expiry, s.rate, s.div_yield, k >= f);
                    price / if gamma { f } else { k }
                };
                let sum: f64 = bounds
                    .windows(2)
                    .map(|p| {
                        ql_math::gauss_kronrod_integrate(integrand, z(p[0]), z(p[1]), 1e-13, 4096)
                            .unwrap()
                    })
                    .sum();
                sum * 2. * (s.rate * s.expiry).exp() / expiry.sqrt()
            };
            let all = [0.01, 80., 100., f, 120., 1000.];
            let variance = integrate(&all, false);
            let gamma = integrate(&all, true);
            for cut in [55., 95., 115., 165.] {
                let strip = GammaSwapAndVarOptionSpec {
                    cut_strike: cut,
                    ..s.clone()
                };
                let report = price_gamma_swap_and_variance_option(&strip);
                assert!((report.fair_variance_strike - variance).abs() < 1e-10);
                assert!((report.fair_gamma_swap_strike - gamma).abs() < 1e-10);
                let value = |a, b| corridor(&strip, a, b);
                for bounds in [[55., 80., 93.], [107., 120., 150.]] {
                    assert!(
                        (value(bounds[0], bounds[2]) - integrate(&bounds, false)).abs() < 1e-10
                    );
                }
                assert!((value(55., 93.) + value(93., 150.) - value(55., 150.)).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn steep_linear_smile_is_invariant_to_redundant_quotes() {
        let price = |panels: usize| {
            let mut s = swap_strip(51., 51., [0.2; 3]);
            s.expiry = 0.1;
            s.rate = 0.;
            s.div_yield = 0.;
            s.quotes = (0..=panels)
                .map(|i| {
                    let u = i as f64 / panels as f64;
                    VarianceSwapStrikeQuote {
                        strike: 50. + 100. * u,
                        implied_vol: 0.01 + 0.39 * u,
                    }
                })
                .collect();
            let r = price_gamma_swap_and_variance_option(&s);
            [
                r.fair_variance_strike,
                r.fair_gamma_swap_strike,
                corridor(&s, 50.5, 65.),
            ]
        };
        for (coarse, refined) in price(1).into_iter().zip(price(100)) {
            assert!((coarse - refined).abs() < 1e-10, "{coarse} vs {refined}");
        }
    }

    #[test]
    fn strip_risk_keeps_independent_flat_quote_derivatives() {
        check_ad_vs_fd!(
            [100., 0.2, 0.2, 0.2],
            [1e-4; 4],
            |p| {
                let s = swap_strip(p[0], Real::from_f64(95.), [p[1], p[2], p[3]]);
                let report = price_gamma_swap_and_variance_option(&s);
                report.fair_gamma_swap_strike + report.fair_variance_strike
            },
            1e-7,
            1e-5,
            "variance and gamma strip"
        );
    }

    fn autocallable_spec() -> WorstOfAutocallableSpec<f64> {
        WorstOfAutocallableSpec {
            notional: 1.0,
            spots: vec![100.25, 100.0],
            vols: vec![0.2, 0.2],
            divs: vec![0.0, 0.0],
            rate: 0.02,
            correlation: vec![vec![1.0, 0.2], vec![0.2, 1.0]],
            observation_times: vec![0.5, 1.0],
            autocall_barriers: vec![1.1, 1.05],
            redemption_bonuses: vec![0.0, 0.0],
            coupon_barriers: vec![0.8, 0.8],
            coupon_rates: vec![0.01, 0.01],
            memory_coupon: true,
            knock_in_barrier: 0.6,
            put_strike: 1.0,
            observe_ki_all_dates: true,
            smoothing_half_width: 0.02,
            smooth_min_temp: 0.01,
        }
    }

    #[test]
    fn autocallable_errors_scale_with_notional_in_both_ad_modes() {
        let mut s = autocallable_spec();
        assert!(try_price_worst_of_autocallable_aad(&s, usize::MAX, usize::MAX, 7).is_err());
        assert!(
            price_worst_of_autocallable_reverse_aad_typed(&s, usize::MAX, usize::MAX, 7).is_err()
        );
        let [a, b] =
            [7, 8].map(|seed| try_price_worst_of_autocallable_aad(&s, 1, 1, seed).unwrap());
        assert_eq!(a.stderr, 0.0);
        // Price uses population dispersion. Correlation risk uses sample dispersion over bins.
        let price_se = (a.price - b.price).abs() / (2.0 * 2.0_f64.sqrt());
        let cega_se = (a.corr_cega[1][0] - b.corr_cega[1][0]).abs() / 2.0;
        assert!(price_se > 0.0 && cega_se > 0.0);
        for scale in [1.0, 1e165, f64::MAX] {
            s.notional = scale;
            let price = try_price_worst_of_autocallable(&s, 2, 7).unwrap();
            assert!((price / scale - (a.price + b.price) * 0.5).abs() < 1e-14);
            for report in [
                try_price_worst_of_autocallable_aad(&s, 2, 2, 7).unwrap(),
                price_worst_of_autocallable_reverse_aad_typed(&s, 2, 2, 7).unwrap(),
            ] {
                assert!((report.price / price - 1.).abs() < 1e-14);
                assert!((report.rate_rho / scale - (a.rate_rho + b.rate_rho) * 0.5).abs() < 1e-12);
                assert!((report.stderr / scale - price_se).abs() < 1e-12);
                assert!((report.corr_cega_stderr[0][1] / scale - cega_se).abs() < 1e-12);
            }
        }
        // The extra coupon now puts the actual mean outside the finite range.
        s.coupon_rates.fill(1.);
        assert!(try_price_worst_of_autocallable_aad(&s, 2, 2, 7).is_err());
        assert!(price_worst_of_autocallable_reverse_aad_typed(&s, 2, 2, 7).is_err());
    }

    fn single_date_autocallable() -> WorstOfAutocallableSpec<f64> {
        WorstOfAutocallableSpec {
            spots: vec![1.],
            vols: vec![0.],
            divs: vec![0.],
            rate: 0.,
            correlation: vec![vec![1.]],
            observation_times: vec![1.],
            autocall_barriers: vec![1.1],
            redemption_bonuses: vec![1.],
            coupon_barriers: vec![1.5],
            coupon_rates: vec![0.],
            smoothing_half_width: 0.,
            ..autocallable_spec()
        }
    }

    #[test]
    fn autocallable_reference_is_an_exact_fixing_at_any_quote_precision() {
        let mut s = single_date_autocallable();
        s.coupon_rates[0] = 0.25;
        s.autocall_barriers[0] = 1.;
        s.coupon_barriers[0] = 1.;
        for spot in [99.99999, 99.99997, 100.123456, 0.9999999, 1e-150] {
            s.spots[0] = spot;
            assert_eq!(try_price_worst_of_autocallable(&s, 2, 7).unwrap(), 2.25);
            for p in [
                try_price_worst_of_autocallable_aad(&s, 2, 1, 7).unwrap(),
                price_worst_of_autocallable_reverse_aad_typed(&s, 2, 1, 7).unwrap(),
            ] {
                assert_eq!(p.price, 2.25);
                assert_eq!(p.autocall_probabilities, [1.]);
            }
        }
        s.knock_in_barrier = 0.1;
        for (spot, fixing) in [(90., 110.), (1.5, 10.)] {
            s.spots[0] = spot;
            let ratio = spot / fixing;
            for (trigger, price) in [(ratio, 2.25), (ratio.next_up(), 1.)] {
                s.autocall_barriers[0] = trigger;
                s.coupon_barriers[0] = trigger;
                assert_eq!(
                    try_price_worst_of_autocallable_with_reference(&s, &[fixing], 2, 7).unwrap(),
                    price
                );
                let forward =
                    try_price_worst_of_autocallable_aad_with_reference(&s, &[fixing], 2, 1, 7)
                        .unwrap();
                let reverse = try_price_worst_of_autocallable_reverse_aad_with_reference(
                    &s,
                    &[fixing],
                    2,
                    1,
                    7,
                )
                .unwrap();
                assert_eq!(forward.price, price);
                assert_eq!(reverse.report.price, price);
            }
        }
    }

    #[test]
    fn autocallable_does_not_pay_or_discount_after_a_certain_call() {
        let mut s = single_date_autocallable();
        s.rate = -1.;
        s.divs[0] = -1.;
        s.autocall_barriers = vec![0.9; 2];
        s.coupon_barriers = vec![0.9; 2];
        s.coupon_rates = vec![0.05; 2];
        s.redemption_bonuses = vec![0.1; 2];
        s.observation_times = vec![0.1, 1000.];
        let expected = 1.15 * 0.1_f64.exp();
        for width in [0., 0.01] {
            s.smoothing_half_width = width;
            let value = try_price_worst_of_autocallable(&s, 3, 7).unwrap();
            assert!((value - expected).abs() < 1e-14);
            for p in [
                try_price_worst_of_autocallable_aad(&s, 3, 1, 7).unwrap(),
                price_worst_of_autocallable_reverse_aad_typed(&s, 3, 1, 7).unwrap(),
            ] {
                assert!((p.price - expected).abs() < 1e-14);
                assert!((p.rate_rho + 0.1 * expected).abs() < 1e-14);
                assert_eq!(p.autocall_probabilities, [1., 0.]);
            }
        }
    }

    #[test]
    fn autocallable_subnormal_cash_and_spot_keep_the_normalized_delta() {
        let mut s = single_date_autocallable();
        s.spots[0] = f64::from_bits(1);
        s.notional = s.spots[0];
        s.autocall_barriers[0] = 1.;
        s.smoothing_half_width = 0.1;
        s.redemption_bonuses[0] = 0.15;
        let expected = (15. / 16.) * 0.15 / 0.1;
        for p in [
            try_price_worst_of_autocallable_aad(&s, 3, 1, 7).unwrap(),
            price_worst_of_autocallable_reverse_aad_typed(&s, 3, 1, 7).unwrap(),
        ] {
            assert!((p.spot_deltas[0] - expected).abs() < 1e-14);
        }
    }

    #[test]
    fn autocallable_long_time_rescaling_preserves_integrated_variance() {
        let mut s = single_date_autocallable();
        s.autocall_barriers[0] = 1.;
        s.vols[0] = 2f64.powi(-30);
        s.smoothing_half_width = 2. * s.vols[0];
        let reference = try_price_worst_of_autocallable(&s, 17, 0).unwrap();
        s.vols[0] *= 2f64.powi(-511);
        s.observation_times[0] = 2f64.powi(1022);
        assert_eq!(
            try_price_worst_of_autocallable(&s, 17, 0).unwrap(),
            reference
        );
    }

    #[test]
    fn autocallable_spot_bumps_hold_the_observed_references_fixed() {
        let mut s = single_date_autocallable();
        let initial = [100.123456];
        s.spots[0] = initial[0] * 0.93;
        s.coupon_rates[0] = 0.25;
        s.coupon_barriers[0] = 0.93;
        s.smoothing_half_width = 0.1;
        let price = |spot| {
            let mut bumped = s.clone();
            bumped.spots[0] = spot;
            try_price_worst_of_autocallable_with_reference(&bumped, &initial, 3, 7).unwrap()
        };
        let h = 1e-5;
        let fd = (price(s.spots[0] + h) - price(s.spots[0] - h)) / (2. * h);
        assert!((price(s.spots[0]) - 1.125).abs() < 1e-14);
        for p in [
            try_price_worst_of_autocallable_aad_with_reference(&s, &initial, 3, 1, 7).unwrap(),
            try_price_worst_of_autocallable_reverse_aad_with_reference(&s, &initial, 3, 1, 7)
                .unwrap()
                .report,
        ] {
            assert!((p.price - 1.125).abs() < 1e-14);
            assert!((p.spot_deltas[0] - fd).abs() < 1e-10);
        }
        for r in [&[][..], &[f64::NAN], &[0.], &[-1.], &[1., 2.]] {
            assert!(try_price_worst_of_autocallable_with_reference(&s, r, 1, 7).is_err());
            assert!(try_price_worst_of_autocallable_aad_with_reference(&s, r, 1, 1, 7).is_err());
            assert!(
                try_price_worst_of_autocallable_reverse_aad_with_reference(&s, r, 1, 1, 7).is_err()
            );
        }
    }

    #[test]
    fn autocallable_near_par_returns_decide_hard_triggers_before_rounding() {
        let mut s = single_date_autocallable();
        s.coupon_rates[0] = 0.25;
        s.autocall_barriers[0] = 1.;
        s.coupon_barriers[0] = 1.;
        s.knock_in_barrier = 1.;
        for (r, price, call, delta) in [
            (-1e-20, 1., 0., 1.),
            (0., 2.25, 1., 0.),
            (1e-20, 2.25, 1., 0.),
        ] {
            s.rate = r;
            assert_eq!(try_price_worst_of_autocallable(&s, 3, 7).unwrap(), price);
            for p in [
                try_price_worst_of_autocallable_aad(&s, 3, 2, 7).unwrap(),
                price_worst_of_autocallable_reverse_aad_typed(&s, 3, 2, 7).unwrap(),
            ] {
                assert_eq!(p.price, price);
                assert_eq!(p.autocall_probabilities, [call]);
                assert_eq!(p.spot_deltas, [delta]);
            }
        }
    }

    #[test]
    fn autocallable_tied_performances_share_smooth_trigger_risk() {
        let mut s = single_date_autocallable();
        s.spots = vec![1.; 2];
        s.vols = vec![0.; 2];
        s.divs = vec![0.; 2];
        s.correlation = vec![vec![1., 0.], vec![0., 1.]];
        s.autocall_barriers[0] = 1.;
        s.smoothing_half_width = 0.25;
        for temp in [0., 1e-200, 1e-20, 1e200] {
            s.smooth_min_temp = temp;
            for r in [
                try_price_worst_of_autocallable_aad(&s, 3, 2, 7).unwrap(),
                price_worst_of_autocallable_reverse_aad_typed(&s, 3, 2, 7).unwrap(),
            ] {
                assert_eq!(r.price, 1.5);
                let d = if temp == 0. { 3.75 } else { 1.875 };
                assert!((r.spot_deltas[0] - d).abs() < 1e-13);
                assert!((r.spot_deltas[1] - (3.75 - d)).abs() < 1e-13);
            }
        }
    }

    #[test]
    fn autocallable_positive_time_steps_and_expected_life_use_the_given_clock() {
        let mut s = single_date_autocallable();
        for (rate, time) in [(1e12, 1e-14), (0., 1e308)] {
            s.rate = rate;
            s.observation_times[0] = time;
            // Deterministic growth is below the call barrier on both clocks.
            let df = (-rate * time).exp();
            assert_eq!(try_price_worst_of_autocallable(&s, 4, 7).unwrap(), df);
            for r in [
                try_price_worst_of_autocallable_aad(&s, 4, 2, 7).unwrap(),
                price_worst_of_autocallable_reverse_aad_typed(&s, 4, 2, 7).unwrap(),
            ] {
                assert_eq!(r.price, df);
                assert_eq!(r.expected_life, time);
                assert_eq!(r.autocall_probabilities, [0.]);
                assert_eq!(r.rate_rho, -time * df);
            }
        }
    }

    #[test]
    fn autocallable_short_time_rescaling_preserves_integrated_variance() {
        let mut s = single_date_autocallable();
        s.smoothing_half_width = 0.2;
        s.vols[0] = 1.;
        let reference = try_price_worst_of_autocallable_aad(&s, 17, 3, 0).unwrap();
        s.vols[0] = 2f64.powi(530);
        s.observation_times[0] = f64::from_bits(1 << 14);
        let value = try_price_worst_of_autocallable(&s, 17, 0).unwrap();
        assert!((value - reference.price).abs() < 1e-14);
        for r in [
            try_price_worst_of_autocallable_aad(&s, 17, 3, 0).unwrap(),
            price_worst_of_autocallable_reverse_aad_typed(&s, 17, 3, 0).unwrap(),
        ] {
            assert_eq!(r.price, reference.price);
            assert_eq!(r.stderr, reference.stderr);
            assert!((r.vegas[0] * s.vols[0] - reference.vegas[0]).abs() < 1e-13);
            assert!((r.spot_deltas[0] - reference.spot_deltas[0]).abs() < 1e-13);
        }
    }

    #[test]
    fn autocallable_extreme_spot_units_preserve_the_same_trigger_path() {
        let mut s = single_date_autocallable();
        s.vols[0] = 0.4;
        s.knock_in_barrier = 0.;
        s.put_strike = 0.;
        let reference = try_price_worst_of_autocallable_aad(&s, 256, 2, 7).unwrap();
        assert!(reference.price > 1. && reference.price < 2.);
        for spot in [f64::from_bits(1), f64::MAX] {
            s.spots[0] = spot;
            assert_eq!(
                try_price_worst_of_autocallable(&s, 256, 7).unwrap(),
                reference.price
            );
            for r in [
                try_price_worst_of_autocallable_aad(&s, 256, 2, 7).unwrap(),
                price_worst_of_autocallable_reverse_aad_typed(&s, 256, 2, 7).unwrap(),
            ] {
                assert_eq!(r, reference);
            }
        }
    }

    #[test]
    fn autocallable_preserves_the_small_surviving_redemption_and_its_risks() {
        let mut s = single_date_autocallable();
        s.smoothing_half_width = 0.25;
        s.autocall_barriers[0] = 0.75 + 2f64.powi(-32);
        s.redemption_bonuses[0] = -1.;
        let t = 2f64.powi(-31);
        let p = t.powi(3) * (10. - 15. * t + 6. * t * t);
        let delta = -60. * t.powi(2) * (1. - t).powi(2);
        assert!((try_price_worst_of_autocallable(&s, 4, 7).unwrap() / p - 1.).abs() < 1e-14);
        for r in [
            try_price_worst_of_autocallable_aad(&s, 4, 2, 7).unwrap(),
            price_worst_of_autocallable_reverse_aad_typed(&s, 4, 2, 7).unwrap(),
        ] {
            assert!((r.price / p - 1.).abs() < 1e-14);
            assert!((r.spot_deltas[0] / delta - 1.).abs() < 1e-14);
            assert!((r.rate_rho / (delta - p) - 1.).abs() < 1e-14);
        }
        s.smoothing_half_width = 0.;
        s.autocall_barriers[0] = 1.;
        assert_eq!(try_price_worst_of_autocallable(&s, 4, 7).unwrap(), 0.);
    }

    #[test]
    fn autocallable_price_greeks_and_life_invariants() {
        let s = autocallable_spec();
        let r = price_worst_of_autocallable_aad(&s, 64, 4, 7).unwrap();
        assert!(r.price.is_finite() && r.stderr.is_finite());
        assert_eq!(r.autocall_probabilities.len(), s.observation_times.len());
        assert!(
            r.autocall_probabilities
                .iter()
                .all(|p| *p >= 0.0 && *p <= 1.0)
        );
        assert!(r.autocall_probabilities.iter().sum::<f64>() <= 1.0 + 1e-12);
        assert!(r.expected_life >= 0.0 && r.expected_life <= 1.0 + 1e-12);
        let h = 1e-5;
        let mut up = s.clone();
        let mut dn = s.clone();
        up.spots[0] += h;
        dn.spots[0] -= h;
        let price = |x| try_price_worst_of_autocallable_with_reference(x, &s.spots, 64, 7).unwrap();
        let fd_spot = (price(&up) - price(&dn)) / (2. * h);
        assert!((r.spot_deltas[0] - fd_spot).abs() < 1e-6);
        up = s.clone();
        dn = s.clone();
        up.vols[0] += h;
        dn.vols[0] -= h;
        let fd_vega = (price_worst_of_autocallable(&up, 64, 7).unwrap()
            - price_worst_of_autocallable(&dn, 64, 7).unwrap())
            / (2.0 * h);
        assert!((r.vegas[0] - fd_vega).abs() < 1e-5);
        up = s.clone();
        dn = s.clone();
        up.correlation[0][1] += h;
        up.correlation[1][0] += h;
        dn.correlation[0][1] -= h;
        dn.correlation[1][0] -= h;
        let fd_cega = (price_worst_of_autocallable(&up, 64, 7).unwrap()
            - price_worst_of_autocallable(&dn, 64, 7).unwrap())
            / (2.0 * h);
        assert!((r.corr_cega[1][0] - fd_cega).abs() < 1e-5);
        let mut five = s.clone();
        five.spots = vec![100.25; 5];
        five.vols = vec![0.2; 5];
        five.divs = vec![0.0; 5];
        five.correlation = (0..5)
            .map(|i| (0..5).map(|j| if i == j { 1.0 } else { 0.15 }).collect())
            .collect();
        let r5 = price_worst_of_autocallable_aad(&five, 32, 2, 9).unwrap();
        assert!(r5.spot_deltas[0] != r5.corr_cega[1][0]);
        assert!(r5.vegas[4].abs() > 0.0);
    }

    #[test]
    fn autocallable_rejects_ragged_correlation_rows() {
        let s = WorstOfAutocallableSpec {
            notional: 1.0,
            spots: vec![100.0, 100.0],
            vols: vec![0.2, 0.2],
            divs: vec![0.0, 0.0],
            rate: 0.01,
            correlation: vec![vec![1.0, 0.2], vec![0.2]],
            observation_times: vec![1.0],
            autocall_barriers: vec![1.1],
            redemption_bonuses: vec![0.0],
            coupon_barriers: vec![0.8],
            coupon_rates: vec![0.01],
            memory_coupon: false,
            knock_in_barrier: 0.6,
            put_strike: 1.0,
            observe_ki_all_dates: false,
            smoothing_half_width: 0.02,
            smooth_min_temp: 0.01,
        };
        assert!(price_worst_of_autocallable(&s, 2, 1).is_err());
        assert!(price_worst_of_autocallable_aad(&s, 2, 1, 1).is_err());
    }
}

mod lookback_suite {
    use ql_ad::{Dual, Real};
    use ql_exotics::*;
    use ql_instruments::OptionType;
    use ql_vol::black_scholes_price;

    #[test]
    fn lookback_lambda_limit_and_vanilla_bound() {
        for rate in [0.03, 0.0] {
            let floating = price_floating_lookback_continuous(
                100.0,
                90.0,
                rate,
                0.0,
                0.2,
                1.0,
                OptionType::Call,
            );
            let fixed = price_fixed_lookback_continuous(
                100.0,
                90.0,
                100.0,
                rate,
                0.0,
                0.2,
                1.0,
                OptionType::Call,
            );
            let vanilla = black_scholes_price(100.0, 100.0, 0.2, 1.0, rate, 0.0, true);
            assert!(floating > vanilla);
            assert!(fixed > vanilla);
            assert!(floating.is_finite() && fixed.is_finite());
        }
    }

    #[test]
    fn quantlib_reference_fixed_value() {
        let x = price_fixed_lookback_continuous(
            120.0,
            100.0,
            0.0,
            0.10,
            0.06,
            0.30,
            0.50,
            OptionType::Call,
        );
        assert!(x.is_finite());
        for &(m, k, call, expected) in &[
            (110.0, 95.0, true, 31.163_867_260_487_72),
            (100.0, 105.0, true, 20.604_933_499_041_01),
            (90.0, 105.0, false, 26.573_222_724_055_15),
            (100.0, 95.0, false, 16.226_584_162_874_66),
        ] {
            let v = price_fixed_lookback_continuous(
                100.0,
                m,
                k,
                0.05,
                0.05,
                0.3,
                1.0,
                if call {
                    OptionType::Call
                } else {
                    OptionType::Put
                },
            );
            assert!((v - expected).abs() < 1e-10, "{m} {k} {call}: {v}");
        }
    }

    #[test]
    fn chooser_and_quanto_are_ad_safe() {
        let c = price_simple_chooser(100.0, 100.0, 0.03, 0.01, 0.2, 1.0, 1e-8);
        let call = black_scholes_price(100.0, 100.0, 0.2, 1.0, 0.03, 0.01, true);
        let put = black_scholes_price(100.0, 100.0, 0.2, 1.0, 0.03, 0.01, false);
        assert!((c - call.max(put)).abs() < 1e-8);
        let x = price_quanto_option(
            Dual::<5>::variable(100.0, 0),
            Dual::from_f64(100.0),
            Dual::<5>::variable(0.2, 1),
            Dual::variable(1.0, 2),
            Dual::variable(0.03, 3),
            Dual::from_f64(0.01),
            Dual::variable(0.15, 4),
            Dual::from_f64(-0.25),
            true,
        );
        assert!(x.val().is_finite());
        assert!(x.d.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn bgk_discrete_lookback_converges_monotonically() {
        let continuous =
            price_floating_lookback_continuous(100.0, 90.0, 0.03, 0.0, 0.2, 1.0, OptionType::Call);
        let mut previous = f64::NEG_INFINITY;
        for observations in [4, 12, 52, 252, 100_000] {
            let value = price_floating_lookback_discrete(
                100.0,
                90.0,
                0.03,
                0.0,
                0.2,
                1.0,
                OptionType::Call,
                observations,
            );
            assert!(value + 1e-10 >= previous);
            previous = value;
        }
        assert!((continuous - previous).abs() < 2e-2);
    }

    #[test]
    fn discrete_lookbacks_reject_negative_expiry_without_nan() {
        let floating = price_floating_lookback_discrete(
            100.0,
            90.0,
            0.03,
            0.01,
            0.2,
            -1.0,
            OptionType::Call,
            12,
        );
        let fixed = price_fixed_lookback_discrete(
            100.0,
            110.0,
            100.0,
            0.03,
            0.01,
            0.2,
            -1.0,
            OptionType::Call,
            12,
        );
        assert_eq!(floating, 10.0);
        assert_eq!(fixed, 10.0);
    }

    #[test]
    fn lookback_dual5_greeks_match_fd_including_zero_carry() {
        for &(rate, dividend) in &[(0.03, 0.01), (0.03, 0.03)] {
            let base = [100.0, 0.2, rate, dividend, 1.0];
            check_ad_vs_fd!(
                base,
                [1e-4; 5],
                |p| price_floating_lookback_continuous(
                    p[0],
                    Real::from_f64(90.0),
                    p[2],
                    p[3],
                    p[1],
                    p[4],
                    OptionType::Call,
                ),
                1e-5,
                1e-3,
                &format!("floating_lookback rate={rate} div={dividend}"),
            );
            check_ad_vs_fd!(
                base,
                [1e-4; 5],
                |p| price_fixed_lookback_continuous(
                    p[0],
                    Real::from_f64(110.0),
                    Real::from_f64(95.0),
                    p[2],
                    p[3],
                    p[1],
                    p[4],
                    OptionType::Call,
                ),
                1e-5,
                1e-3,
                &format!("fixed_lookback rate={rate} div={dividend}"),
            );
        }
    }
}

#[test]
fn autocallable_ordered_shape_errors_and_compatibility_clamps() {
    use ql_exotics::*;
    let base = WorstOfAutocallableSpec {
        notional: 1.0,
        spots: vec![100.25, 100.0],
        vols: vec![0.2; 2],
        divs: vec![0.0; 2],
        rate: 0.02,
        correlation: vec![vec![1.0, 0.2], vec![0.2, 1.0]],
        observation_times: vec![0.5, 1.0],
        autocall_barriers: vec![1.1],
        redemption_bonuses: vec![0.0],
        coupon_barriers: vec![0.8],
        coupon_rates: vec![0.01],
        memory_coupon: true,
        knock_in_barrier: 0.6,
        put_strike: 1.0,
        observe_ki_all_dates: true,
        smoothing_half_width: 0.02,
        smooth_min_temp: 0.01,
    };
    for case in 0..16 {
        let mut s = base.clone();
        let expected = match case {
            0 => {
                s.observation_times.clear();
                s.spots.clear();
                "empty observation_times"
            }
            1 => {
                s.spots.clear();
                "dimension mismatch"
            }
            2 => {
                s.vols.pop();
                "dimension mismatch"
            }
            3 => {
                s.divs.clear();
                "dimension mismatch"
            }
            4 => {
                s.correlation.clear();
                "dimension mismatch"
            }
            5 => {
                s.correlation[1].pop();
                "dimension mismatch"
            }
            6 => {
                s.autocall_barriers.clear();
                "dimension mismatch"
            }
            7 => {
                s.redemption_bonuses.clear();
                "dimension mismatch"
            }
            8 => {
                s.coupon_barriers.clear();
                "dimension mismatch"
            }
            9 => {
                s.coupon_rates.clear();
                "dimension mismatch"
            }
            10 => {
                s.correlation[0][0] = 0.0;
                "non positive correlation"
            }
            11 => {
                s.correlation[1][0] = 2.0;
                "non positive correlation"
            }
            12 => {
                s.correlation[0][0] = -1.0;
                s.coupon_rates.clear();
                "dimension mismatch"
            }
            13 => {
                s.vols.clear();
                "dimension mismatch"
            }
            14 => {
                s.divs.pop();
                "dimension mismatch"
            }
            _ => {
                s.observation_times.clear();
                "empty observation_times"
            }
        };
        assert_eq!(price_worst_of_autocallable(&s, 0, 7).unwrap_err(), expected);
        assert_eq!(
            price_worst_of_autocallable_aad(&s, 0, 0, 7).unwrap_err(),
            expected
        );
        assert_eq!(
            price_worst_of_autocallable_typed(&s, 0, 7).unwrap_err(),
            AutocallableError::InvalidInput(expected.into())
        );
        assert_eq!(
            price_worst_of_autocallable_aad_typed(&s, 0, 0, 7).unwrap_err(),
            AutocallableError::InvalidInput(expected.into())
        );
    }
    let mut repeated = base.clone();
    repeated.autocall_barriers.push(1.1);
    repeated.redemption_bonuses.push(0.0);
    repeated.coupon_barriers.push(0.8);
    repeated.coupon_rates.push(0.01);
    for paths in [0, 1, 17] {
        for bins in [0, 1, 4, usize::MAX] {
            let a = price_worst_of_autocallable_aad(&base, paths, bins, 7).unwrap();
            assert_eq!(
                a,
                price_worst_of_autocallable_aad(&repeated, paths, bins, 7).unwrap()
            );
            assert_eq!(
                a,
                price_worst_of_autocallable_aad(
                    &base,
                    paths.max(1),
                    bins.clamp(1, paths.max(1)),
                    7
                )
                .unwrap()
            );
            assert!(
                (a.price - price_worst_of_autocallable(&base, paths, 7).unwrap()).abs() < 1e-14
            );
        }
    }
    let mut nonfinite = base;
    nonfinite.correlation[0][0] = f64::NAN;
    let scalar = price_worst_of_autocallable(&nonfinite, 2, 7);
    let ad = price_worst_of_autocallable_aad(&nonfinite, 2, 1, 7);
    assert!(scalar.is_ok() && ad.is_ok());
}

#[test]
fn curran_zero_variance_prices_exact_fixing_averages_and_marks_atm_delta() {
    use ql_ad::{Dual, Dual2, Real, TapeScope, TapeVar};
    use ql_exotics::{
        CurranRogersShiArithmeticAsianSpec, price_curran_rogers_shi_arithmetic_asian,
    };
    let c = Dual2::<2>::from_value;
    for spot in [80.0, 120.0] {
        let spec = CurranRogersShiArithmeticAsianSpec {
            spot: Dual2::variable(spot, 0),
            strike: c(100.0),
            risk_free_rate: c(0.03),
            dividend_yield: c(0.01),
            vol: Dual2::variable(0.0, 1),
            fixing_times: vec![c(0.0), c(0.5), c(1.0)],
        };
        let got = price_curran_rogers_shi_arithmetic_asian(&spec);
        let average = (1.0 + 0.01_f64.exp() + 0.02_f64.exp()) / 3.0;
        let df = (-0.03_f64).exp();
        let expected = df * (spot * average - 100.0).max(0.0);
        let delta = if spot > 100.0 { df * average } else { 0.0 };
        for price in [
            got.curran_jensen_lower_bound_i1,
            got.curran_full_conditioned_price,
            got.rogers_shi_upper_bound,
        ] {
            assert!((price.val - expected).abs() < 1e-13);
            assert!((price.d1[0] - delta).abs() < 1e-15);
            assert_eq!(price.d1[1], 0.0);
            assert_eq!(price.d2, [[0.0; 2]; 2]);
        }
        assert!(
            (got.geometric_asian_call_price.val - df * (spot * 0.01_f64.exp() - 100.0).max(0.0))
                .abs()
                < 1e-13
        );
        assert!((got.delta.val - delta).abs() < 1e-15);
        assert_eq!(got.vega.val, 0.0);
        assert_eq!(got.rogers_shi_bound_spread.val, 0.0);
    }
    let spec = CurranRogersShiArithmeticAsianSpec {
        spot: c(100.0),
        strike: c(100.0),
        risk_free_rate: c(0.0),
        dividend_yield: c(0.0),
        vol: Dual2::variable(0.0, 0),
        fixing_times: vec![c(0.25), c(1.0)],
    };
    let got = price_curran_rogers_shi_arithmetic_asian(&spec);
    let expected = 100.0 * (0.4375 / std::f64::consts::TAU).sqrt();
    assert_eq!(got.curran_full_conditioned_price.val, 0.0);
    assert_eq!(got.geometric_asian_call_price.val, 0.0);
    assert!((got.curran_full_conditioned_price.d1[0] - expected).abs() < 1e-13);
    assert_eq!(got.curran_full_conditioned_price.d2[0][0], 0.0);
    assert!((got.vega.val - expected).abs() < 1e-13);
    assert!(got.delta.val.is_nan());
    let mut moving = spec.clone();
    moving.spot.d2[1][1] = 1.0;
    let moving = price_curran_rogers_shi_arithmetic_asian(&moving);
    assert!(moving.delta.val.is_nan() && moving.vega.val.is_nan());
    assert_eq!(moving.curran_full_conditioned_price.d1[0], 0.0);
    for vol in [0.0, 0.2] {
        let instant = CurranRogersShiArithmeticAsianSpec {
            vol: Dual2::variable(vol, 0),
            fixing_times: vec![c(0.0), c(0.0)],
            ..spec.clone()
        };
        let instant = price_curran_rogers_shi_arithmetic_asian(&instant);
        assert_eq!(
            (
                instant.curran_full_conditioned_price.val,
                instant.geometric_asian_call_price.val,
                instant.vega.val
            ),
            (0.0, 0.0, 0.0)
        );
        assert_eq!(instant.curran_full_conditioned_price.d1, [0.0; 2]);
    }
    let first = price_curran_rogers_shi_arithmetic_asian(&CurranRogersShiArithmeticAsianSpec {
        spot: Dual::<1>::from_value(100.0),
        strike: Dual::from_value(100.0),
        risk_free_rate: Dual::zero(),
        dividend_yield: Dual::zero(),
        vol: Dual::variable(0.0, 0),
        fixing_times: vec![Dual::from_value(0.25), Dual::one()],
    });
    assert!((first.curran_full_conditioned_price.d[0] - expected).abs() < 1e-13);
    let scalar = price_curran_rogers_shi_arithmetic_asian(&CurranRogersShiArithmeticAsianSpec {
        spot: 100.0,
        strike: 100.0,
        risk_free_rate: 0.0,
        dividend_yield: 0.0,
        vol: 0.0,
        fixing_times: vec![1.0],
    });
    assert_eq!(scalar.curran_full_conditioned_price, 0.0);
    assert_eq!(scalar.geometric_asian_call_price, 0.0);
    TapeScope::start_recording();
    let v = TapeScope::with_active(|t| t.input(0.0));
    let c = TapeVar::from_f64;
    let taped = price_curran_rogers_shi_arithmetic_asian(&CurranRogersShiArithmeticAsianSpec {
        spot: c(100.0),
        strike: c(100.0),
        risk_free_rate: c(0.0),
        dividend_yield: c(0.0),
        vol: v,
        fixing_times: vec![c(0.25), c(1.0)],
    });
    assert!(
        (TapeScope::gradient_from(taped.curran_full_conditioned_price).gradient(v) - expected)
            .abs()
            < 1e-13
    );
    TapeScope::stop_recording();
}

#[test]
fn deterministic_curran_retains_tiny_carry_and_the_large_schedule_limit() {
    use ql_exotics::{
        CurranRogersShiArithmeticAsianSpec, price_curran_rogers_shi_arithmetic_asian as evaluate,
    };
    let s = CurranRogersShiArithmeticAsianSpec {
        spot: 1e20,
        strike: 1e20,
        risk_free_rate: 1e-20,
        dividend_yield: 0.,
        vol: 0.,
        fixing_times: vec![1., 0.5],
    };
    let v = evaluate(&s);
    for pv in [
        v.geometric_asian_call_price,
        v.curran_jensen_lower_bound_i1,
        v.curran_full_conditioned_price,
        v.rogers_shi_upper_bound,
    ] {
        assert!((pv - 0.75).abs() < 1e-14, "{v:?}");
    }
    let n = 4096;
    let v = evaluate(&CurranRogersShiArithmeticAsianSpec {
        risk_free_rate: 0.,
        fixing_times: (1..=n).map(|i| f64::from(i) / f64::from(n)).collect(),
        ..s
    });
    let n = f64::from(n);
    let average_time = (n + 1.) * (2. * n + 1.) / (6. * n * n);
    assert!((v.vega / 1e20 - (average_time / std::f64::consts::TAU).sqrt()).abs() < 1e-14);
}

#[test]
fn curran_single_fixing_negative_rate_has_one_discount_factor() {
    use ql_ad::Dual2;
    use ql_exotics::{
        CurranRogersShiArithmeticAsianSpec, price_curran_rogers_shi_arithmetic_asian,
    };
    type D = Dual2<1>;
    let c = D::from_value;
    let s = CurranRogersShiArithmeticAsianSpec {
        spot: D::variable(100.0, 0),
        strike: c(90.0),
        risk_free_rate: c(-0.08),
        dividend_yield: c(0.01),
        vol: c(0.25),
        fixing_times: vec![c(1.2)],
    };
    let r = price_curran_rogers_shi_arithmetic_asian(&s);
    let expected = ql_vol::black_scholes_price(
        s.spot,
        s.strike,
        s.vol,
        c(1.2),
        s.risk_free_rate,
        s.dividend_yield,
        true,
    );
    assert!((r.curran_full_conditioned_price.val - expected.val).abs() < 2e-12);
    assert!((r.curran_full_conditioned_price.d1[0] - expected.d1[0]).abs() < 1e-13);
    assert!((r.curran_full_conditioned_price.d2[0][0] - expected.d2[0][0]).abs() < 1e-13);
}

#[test]
fn timer_option_analytic_extreme_jets() {
    use ql_ad::{Dual, Dual2, Real};
    use ql_exotics::{
        TimerOptionSpec, price_timer_option_analytic, try_price_timer_option_analytic,
    };
    use ql_models::HestonParams;

    fn timer_inputs<T: Real>(
        [kappa, theta, v0, sigma_v, rho, variance_budget, rate]: [T; 7],
    ) -> (TimerOptionSpec<T>, HestonParams<T>) {
        (
            TimerOptionSpec {
                spot: T::from_f64(100.0),
                strike: T::from_f64(100.0),
                rate,
                div_yield: T::from_f64(0.01),
                variance_budget,
                is_call: true,
            },
            HestonParams {
                kappa,
                theta,
                v0,
                sigma_v,
                rho,
            },
        )
    }

    for (d1, d2) in [(1e150, 0.0), (1.0, 1e300)] {
        type D = Dual2<7>;
        let values = [1e150, 0.04, 0.06, 0.3, -0.5, 0.05, 0.03];
        let mut inputs: [D; 7] = std::array::from_fn(|i| {
            let mut x = D::from_value(values[i]);
            x.d1[i] = d1;
            x
        });
        inputs[0].d2[0][0] = d2;
        let (spec, heston) = timer_inputs(inputs);
        let got = price_timer_option_analytic(&spec, &heston);
        for output in [got.npv, got.effective_expiry, got.variance_budget] {
            assert!(output.all_lanes_finite(), "d1={d1}, d2={d2}: {output:?}");
        }
    }

    let values = [1e150, 0.06, 0.04, 0.1, -0.5, 0.04, 0.03];
    let (spec, mut heston) = timer_inputs(values.map(Dual2::<1>::from_value));
    heston.theta.d2[0][0] = 1e300;
    let curvature = try_price_timer_option_analytic(&spec, &heston).unwrap();
    let expected = -9.653101702339725e300;
    assert!((curvature.npv.d2[0][0] / expected - 1.0).abs() < 1e-13);
    let (spec, mut heston) = timer_inputs(values.map(Dual::<1>::from_value));
    heston.theta.d[0] = 1e300;
    let first = try_price_timer_option_analytic(&spec, &heston).unwrap();
    assert!((first.npv.d[0] / expected - 1.0).abs() < 1e-13);

    let (spec, mut heston) = timer_inputs(values.map(Dual2::<1>::from_value));
    heston.kappa = Dual2::from_value(1e-4);
    heston.sigma_v.d1[0] = 1e150;
    let curvature = try_price_timer_option_analytic(&spec, &heston).unwrap();
    assert!((curvature.npv.d2[0][0] / 9.872854210916822e307 - 1.0).abs() < 1e-13);

    for kappa in [0.0, 1e-300, 1e-12, 1e-4] {
        let values = [kappa, 0.06, 0.04, 0.0, -0.5, 0.04, 0.03];
        let inputs = std::array::from_fn(|i| {
            let mut x = Dual2::<7>::from_value(values[i]);
            x.d1[i] = 1e150;
            x
        });
        let (spec, heston) = timer_inputs(inputs);
        let got = price_timer_option_analytic(&spec, &heston);
        for output in [got.npv, got.effective_expiry, got.variance_budget] {
            assert!(output.all_lanes_finite(), "kappa={kappa}: {output:?}");
        }
        assert!(try_price_timer_option_analytic(&spec, &heston).is_ok());
    }
}

#[test]
fn quanto_domestic_measure_drift_matches_reiner_haug_exact_values() {
    use ql_exotics::price_quanto_option;
    use ql_vol::black_scholes_price;

    // S=K=100, vol=0.2, T=1, r_d=0.05, r_f=0.01, fx_vol=0.1
    // Effective dividend yield q_eff = r_d - r_f + rho * vol * fx_vol
    // => drift r_d - q_eff = r_f - rho * vol * fx_vol.
    let call_rho0 = price_quanto_option(100.0, 100.0, 0.2, 1.0, 0.05, 0.01, 0.1, 0.0, true);
    let expected_rho0 = black_scholes_price(100.0, 100.0, 0.2, 1.0, 0.05, 0.04, true);
    assert!(
        (call_rho0 - expected_rho0).abs() < 1e-13,
        "rho=0: got={call_rho0}, expected={expected_rho0}"
    );
    assert!(
        (call_rho0 - 8.102_643_534_463_203).abs() < 1e-12,
        "rho=0 exact value: {call_rho0}"
    );

    let call_rho_pos = price_quanto_option(100.0, 100.0, 0.2, 1.0, 0.05, 0.01, 0.1, 0.5, true);
    let expected_rho_pos = black_scholes_price(100.0, 100.0, 0.2, 1.0, 0.05, 0.05, true);
    assert!(
        (call_rho_pos - expected_rho_pos).abs() < 1e-13,
        "rho=0.5: got={call_rho_pos}, expected={expected_rho_pos}"
    );
    assert!(call_rho_pos < call_rho0);
}

#[test]
fn double_barrier_zero_expiry_and_zero_vol_continuity() {
    use ql_exotics::{DoubleBarrierOptionSpec, DoubleBarrierType, price_double_barrier_option};
    use ql_instruments::OptionType;
    use ql_vol::black_scholes_price;

    // T = 0 strictly inside barriers: KO = intrinsic, KI = 0.
    for (option_type, strike, expected_intrinsic) in [
        (OptionType::Call, 95.0, 5.0),
        (OptionType::Call, 105.0, 0.0),
        (OptionType::Put, 105.0, 5.0),
        (OptionType::Put, 95.0, 0.0),
    ] {
        let ko = price_double_barrier_option(&DoubleBarrierOptionSpec {
            option_type,
            barrier_type: DoubleBarrierType::KnockOut,
            spot: 100.0,
            strike,
            barrier_lo: 80.0,
            barrier_hi: 120.0,
            rate: 0.05,
            div_yield: 0.01,
            vol: 0.2,
            expiry: 0.0,
            series_terms: 10,
        });
        let ki = price_double_barrier_option(&DoubleBarrierOptionSpec {
            option_type,
            barrier_type: DoubleBarrierType::KnockIn,
            spot: 100.0,
            strike,
            barrier_lo: 80.0,
            barrier_hi: 120.0,
            rate: 0.05,
            div_yield: 0.01,
            vol: 0.2,
            expiry: 0.0,
            series_terms: 10,
        });
        assert!((ko - expected_intrinsic).abs() < 1e-14);
        assert!(ki.abs() < 1e-14);
    }

    // vol = 0 with T > 0 matches vol = 1e-9 both when deterministic forward stays inside and breaches.
    for (rate, div_yield, barrier_hi, stays_inside) in [
        (0.05, 0.01, 120.0, true),  // fwd ~ 104.08 < 120
        (0.25, 0.00, 120.0, false), // fwd ~ 128.40 > 120
    ] {
        for option_type in [OptionType::Call, OptionType::Put] {
            let strike = if option_type.is_call() { 95.0 } else { 115.0 };
            for barrier_type in [DoubleBarrierType::KnockOut, DoubleBarrierType::KnockIn] {
                let p_zero = price_double_barrier_option(&DoubleBarrierOptionSpec {
                    option_type,
                    barrier_type,
                    spot: 100.0,
                    strike,
                    barrier_lo: 80.0,
                    barrier_hi,
                    rate,
                    div_yield,
                    vol: 0.0,
                    expiry: 1.0,
                    series_terms: 10,
                });
                let p_tiny = price_double_barrier_option(&DoubleBarrierOptionSpec {
                    option_type,
                    barrier_type,
                    spot: 100.0,
                    strike,
                    barrier_lo: 80.0,
                    barrier_hi,
                    rate,
                    div_yield,
                    vol: 1e-9,
                    expiry: 1.0,
                    series_terms: 10,
                });
                let vanilla = black_scholes_price(
                    100.0,
                    strike,
                    0.0,
                    1.0,
                    rate,
                    div_yield,
                    option_type.is_call(),
                );
                let expected = match (barrier_type, stays_inside) {
                    (DoubleBarrierType::KnockOut, true) | (DoubleBarrierType::KnockIn, false) => {
                        vanilla
                    }
                    _ => 0.0,
                };
                assert!(
                    (p_zero - expected).abs() < 1e-12,
                    "vol=0 mismatch: got={p_zero}, expected={expected}"
                );
                assert!(
                    (p_zero - p_tiny).abs() < 1e-7,
                    "vol=0 vs 1e-9 discontinuity: zero={p_zero}, tiny={p_tiny}"
                );
            }
        }
    }
}

#[test]
fn seasoned_turnbull_wakeman_empty_future_fixings_returns_discounted_intrinsic() {
    use ql_exotics::price_turnbull_wakeman_arithmetic_asian;
    use ql_instruments::OptionType;

    let call = price_turnbull_wakeman_arithmetic_asian(
        100.0,
        90.0,
        0.05,
        0.01,
        0.2,
        &[],
        0.5,
        4,
        105.0,
        OptionType::Call,
    );
    let expected_call = 15.0 * (-0.05_f64 * 0.5).exp();
    assert!((call - expected_call).abs() < 1e-14);

    let put = price_turnbull_wakeman_arithmetic_asian(
        100.0,
        115.0,
        0.05,
        0.01,
        0.2,
        &[],
        0.5,
        4,
        105.0,
        OptionType::Put,
    );
    let expected_put = 10.0 * (-0.05_f64 * 0.5).exp();
    assert!((put - expected_put).abs() < 1e-14);

    let unseasoned = price_turnbull_wakeman_arithmetic_asian(
        100.0,
        90.0,
        0.05,
        0.01,
        0.2,
        &[],
        0.5,
        0,
        105.0,
        OptionType::Call,
    );
    assert_eq!(unseasoned, 0.0);
}

#[test]
fn lookback_zero_vol_positive_expiry_matches_small_vol_limit() {
    use ql_exotics::{
        price_fixed_lookback_continuous, price_fixed_lookback_discrete,
        price_floating_lookback_continuous, price_floating_lookback_discrete,
    };
    use ql_instruments::OptionType;

    for (rate, div) in [(0.05, 0.01), (0.01, 0.05)] {
        for option_type in [OptionType::Call, OptionType::Put] {
            let ext_fl = if option_type.is_call() { 95.0 } else { 105.0 };
            let ext_fx = if option_type.is_call() { 105.0 } else { 95.0 };
            let strike = 98.0;

            let fl_c0 =
                price_floating_lookback_continuous(100.0, ext_fl, rate, div, 0.0, 1.0, option_type);
            let fl_ct = price_floating_lookback_continuous(
                100.0,
                ext_fl,
                rate,
                div,
                1e-7,
                1.0,
                option_type,
            );
            assert!(
                (fl_c0 - fl_ct).abs() < 1e-4,
                "floating cont r={rate} q={div} {option_type:?}: zero={fl_c0}, tiny={fl_ct}"
            );

            let fl_d0 = price_floating_lookback_discrete(
                100.0,
                ext_fl,
                rate,
                div,
                0.0,
                1.0,
                option_type,
                12,
            );
            let fl_dt = price_floating_lookback_discrete(
                100.0,
                ext_fl,
                rate,
                div,
                1e-7,
                1.0,
                option_type,
                12,
            );
            assert!(
                (fl_d0 - fl_dt).abs() < 1e-4,
                "floating disc r={rate} q={div} {option_type:?}: zero={fl_d0}, tiny={fl_dt}"
            );

            let fx_c0 = price_fixed_lookback_continuous(
                100.0,
                ext_fx,
                strike,
                rate,
                div,
                0.0,
                1.0,
                option_type,
            );
            let fx_ct = price_fixed_lookback_continuous(
                100.0,
                ext_fx,
                strike,
                rate,
                div,
                1e-7,
                1.0,
                option_type,
            );
            assert!(
                (fx_c0 - fx_ct).abs() < 1e-4,
                "fixed cont r={rate} q={div} {option_type:?}: zero={fx_c0}, tiny={fx_ct}"
            );

            let fx_d0 = price_fixed_lookback_discrete(
                100.0,
                ext_fx,
                strike,
                rate,
                div,
                0.0,
                1.0,
                option_type,
                12,
            );
            let fx_dt = price_fixed_lookback_discrete(
                100.0,
                ext_fx,
                strike,
                rate,
                div,
                1e-7,
                1.0,
                option_type,
                12,
            );
            assert!(
                (fx_d0 - fx_dt).abs() < 1e-4,
                "fixed disc r={rate} q={div} {option_type:?}: zero={fx_d0}, tiny={fx_dt}"
            );
        }
    }
}

#[test]
fn compound_put_daughter_unreachable_strike_and_zero_mother_expiry_ad() {
    use ql_ad::{Dual, Dual2, Real};
    use ql_exotics::{CompoundOptionSpec, price_compound_option};
    use ql_instruments::OptionType;
    use ql_vol::black_scholes_price;

    // Put daughter when K1 >= K2 * exp(-r * tau12) must not produce NaN.
    let base = CompoundOptionSpec {
        mother_type: OptionType::Call,
        daughter_type: OptionType::Put,
        spot: 100.0,
        strike_mother: 100.0,
        strike_daughter: 100.0,
        rate: 0.05,
        div_yield: 0.0,
        vol: 0.20,
        expiry_mother: 0.5,
        expiry_daughter: 1.0,
    };
    let call_on_put = price_compound_option(&base);
    assert_eq!(call_on_put, 0.0);
    let put_on_put = price_compound_option(&CompoundOptionSpec {
        mother_type: OptionType::Put,
        ..base
    });
    let expected_pop = 100.0 * (-0.05_f64 * 0.5).exp()
        - black_scholes_price(100.0, 100.0, 0.20, 1.0, 0.05, 0.0, false);
    assert!((put_on_put - expected_pop).abs() < 1e-12);

    let pop_ad = price_compound_option(&CompoundOptionSpec {
        mother_type: OptionType::Put,
        daughter_type: OptionType::Put,
        spot: Dual2::<1>::variable(100.0, 0),
        strike_mother: Dual2::from_value(100.0),
        strike_daughter: Dual2::from_value(100.0),
        rate: Dual2::from_value(0.05),
        div_yield: Dual2::from_value(0.0),
        vol: Dual2::from_value(0.20),
        expiry_mother: Dual2::from_value(0.5),
        expiry_daughter: Dual2::from_value(1.0),
    });
    let bs_put_ad = black_scholes_price(
        Dual2::<1>::variable(100.0, 0),
        Dual2::from_value(100.0),
        Dual2::from_value(0.20),
        Dual2::from_value(1.0),
        Dual2::from_value(0.05),
        Dual2::from_value(0.0),
        false,
    );
    assert!(pop_ad.all_lanes_finite());
    assert!((pop_ad.d1[0] + bs_put_ad.d1[0]).abs() < 1e-12);
    assert!((pop_ad.d2[0][0] + bs_put_ad.d2[0][0]).abs() < 1e-12);

    // expiry_mother == 0.0 must preserve finite AD spot delta without 0/0 NaN.
    let t0_ad = price_compound_option(&CompoundOptionSpec {
        mother_type: OptionType::Call,
        daughter_type: OptionType::Call,
        spot: Dual::<1>::variable(100.0, 0),
        strike_mother: Dual::from_value(5.0),
        strike_daughter: Dual::from_value(100.0),
        rate: Dual::from_value(0.05),
        div_yield: Dual::from_value(0.0),
        vol: Dual::from_value(0.20),
        expiry_mother: Dual::from_value(0.0),
        expiry_daughter: Dual::from_value(1.0),
    });
    let bs_call_ad = black_scholes_price(
        Dual::<1>::variable(100.0, 0),
        Dual::from_value(100.0),
        Dual::from_value(0.20),
        Dual::from_value(1.0),
        Dual::from_value(0.05),
        Dual::from_value(0.0),
        true,
    );
    assert!(t0_ad.all_lanes_finite());
    assert!((t0_ad.val - (bs_call_ad.val - 5.0)).abs() < 1e-12);
    assert!((t0_ad.d[0] - bs_call_ad.d[0]).abs() < 1e-12);
}

#[test]
fn shepp_shiryaev_perpetual_russian_normal_reflection_and_boundary() {
    use ql_ad::Dual;
    use ql_exotics::{
        SheppShiryaevRussianSpec, SheppShiryaevShrevePerpetualRussianSpec,
        evaluate_shepp_shiryaev_russian_perpetual_lookback,
        price_shepp_shiryaev_shreve_perpetual_russian_and_mckean,
    };

    let rep = price_shepp_shiryaev_shreve_perpetual_russian_and_mckean(
        &SheppShiryaevShrevePerpetualRussianSpec {
            spot: 100.0,
            running_max: 100.0,
            fixed_put_strike: 100.0,
            risk_free_rate: 0.05,
            dividend_yield: 0.03,
            volatility: 0.20,
        },
    );
    let ref_rep = evaluate_shepp_shiryaev_russian_perpetual_lookback(&SheppShiryaevRussianSpec {
        spot_price: 100.0,
        running_maximum: 100.0,
        discount_rate: 0.05,
        dividend_yield: 0.03,
        volatility: 0.20,
    });
    assert!(
        (rep.russian_optimal_stopping_ratio_z_star - 1.0 / ref_rep.optimal_stopping_ratio_alpha)
            .abs()
            < 1e-12
    );
    assert!((rep.perpetual_russian_option_value - ref_rep.russian_option_value).abs() < 1e-11);
    assert!((rep.russian_optimal_stopping_ratio_z_star - 0.624_069_445).abs() < 1e-6);
    assert!((rep.perpetual_russian_option_value - 129.099_445).abs() < 1e-5);

    // Normal reflection condition dV/dM|_{S=M} == 0 via AD.
    let rep_ad = price_shepp_shiryaev_shreve_perpetual_russian_and_mckean(
        &SheppShiryaevShrevePerpetualRussianSpec {
            spot: Dual::<1>::from_value(100.0),
            running_max: Dual::<1>::variable(100.0, 0),
            fixed_put_strike: Dual::from_value(100.0),
            risk_free_rate: Dual::from_value(0.05),
            dividend_yield: Dual::from_value(0.03),
            volatility: Dual::from_value(0.20),
        },
    );
    assert!(
        rep_ad.perpetual_russian_option_value.d[0].abs() < 1e-11,
        "normal reflection violated: dV/dM = {}",
        rep_ad.perpetual_russian_option_value.d[0]
    );

    // Zero dividend yield (g2 == 1) stays finite without 1 / (g2 - 1) division by zero.
    let zero_q = price_shepp_shiryaev_shreve_perpetual_russian_and_mckean(
        &SheppShiryaevShrevePerpetualRussianSpec {
            spot: 100.0,
            running_max: 100.0,
            fixed_put_strike: 100.0,
            risk_free_rate: 0.05,
            dividend_yield: 0.0,
            volatility: 0.20,
        },
    );
    assert!(zero_q.russian_optimal_stopping_ratio_z_star.is_finite());
    assert!(zero_q.perpetual_russian_option_value.is_finite());
}

#[test]
fn lookback_carry_quotient_dual_and_dual2_smooth_across_lambda_crossover() {
    use ql_ad::{Dual2, Real};
    use ql_exotics::{price_fixed_lookback_continuous, price_floating_lookback_continuous};
    use ql_instruments::OptionType;

    let q = 0.03_f64;
    let vol = 0.20_f64;
    let t = 1.0_f64;
    let h = 1e-5_f64;

    // Small carry-ratio lambda = 1.05e-7 and crossover neighborhood around |lambda| = 5e-3.
    for opt in [OptionType::Call, OptionType::Put] {
        let ext_fl = if opt.is_call() { 95.0 } else { 105.0 };
        let ext_fx = if opt.is_call() { 105.0 } else { 95.0 };
        for &lam in &[0.0, 1.05e-7, -1.05e-7, 4.99e-3, 5.01e-3, -4.99e-3, -5.01e-3] {
            let r = q + 0.5 * vol * vol * lam;
            let fl_ad = price_floating_lookback_continuous(
                Dual2::<1>::from_value(100.0),
                Dual2::from_value(ext_fl),
                Dual2::<1>::variable(r, 0),
                Dual2::from_value(q),
                Dual2::from_value(vol),
                Dual2::from_value(t),
                opt,
            );
            let fl_f =
                |rv: f64| price_floating_lookback_continuous(100.0, ext_fl, rv, q, vol, t, opt);
            let fl_d1_fd = (fl_f(r + h) - fl_f(r - h)) / (2.0 * h);
            let fl_d2_fd = (fl_f(r + h) - 2.0 * fl_f(r) + fl_f(r - h)) / (h * h);
            assert!(fl_ad.all_lanes_finite());
            assert!(
                (fl_ad.d1[0] - fl_d1_fd).abs() < 1e-5,
                "floating {opt:?} lam={lam}: d1 {} vs fd {fl_d1_fd}",
                fl_ad.d1[0]
            );
            assert!(
                (fl_ad.d2[0][0] - fl_d2_fd).abs() < 1e-3 * fl_d2_fd.abs().max(1.0),
                "floating {opt:?} lam={lam}: d2 {} vs fd {fl_d2_fd}",
                fl_ad.d2[0][0]
            );

            let fx_ad = price_fixed_lookback_continuous(
                Dual2::<1>::from_value(100.0),
                Dual2::from_value(ext_fx),
                Dual2::from_value(100.0),
                Dual2::<1>::variable(r, 0),
                Dual2::from_value(q),
                Dual2::from_value(vol),
                Dual2::from_value(t),
                opt,
            );
            let fx_f =
                |rv: f64| price_fixed_lookback_continuous(100.0, ext_fx, 100.0, rv, q, vol, t, opt);
            let fx_d1_fd = (fx_f(r + h) - fx_f(r - h)) / (2.0 * h);
            let fx_d2_fd = (fx_f(r + h) - 2.0 * fx_f(r) + fx_f(r - h)) / (h * h);
            assert!(fx_ad.all_lanes_finite());
            assert!(
                (fx_ad.d1[0] - fx_d1_fd).abs() < 1e-5,
                "fixed {opt:?} lam={lam}: d1 {} vs fd {fx_d1_fd}",
                fx_ad.d1[0]
            );
            assert!(
                (fx_ad.d2[0][0] - fx_d2_fd).abs() < 1e-3 * fx_d2_fd.abs().max(1.0),
                "fixed {opt:?} lam={lam}: d2 {} vs fd {fx_d2_fd}",
                fx_ad.d2[0][0]
            );
        }
    }
}

#[test]
fn autocallable_small_spot_scale_invariance_fd_no_cliff_and_tape_rollback() {
    use ql_ad::{Real, TapeScope, TapeVar};
    use ql_exotics::{
        WorstOfAutocallableSpec, price_worst_of_autocallable, try_price_worst_of_autocallable,
    };

    // Small spots like 0.00014 must not quantize onto a fixed 1e-4 grid.
    let mk_1d = |spot: f64, vol: f64| WorstOfAutocallableSpec {
        notional: 100.0,
        spots: vec![spot],
        vols: vec![vol],
        divs: vec![0.0],
        rate: 0.0,
        correlation: vec![vec![1.0]],
        observation_times: vec![1.0],
        autocall_barriers: vec![1.10],
        redemption_bonuses: vec![0.25],
        coupon_barriers: vec![0.80],
        coupon_rates: vec![0.0],
        memory_coupon: false,
        knock_in_barrier: 0.50,
        put_strike: 1.0,
        observe_ki_all_dates: false,
        smoothing_half_width: 0.01,
        smooth_min_temp: 0.01,
    };
    for &spot in &[100.0, 0.00014, 0.00074, 1.08346, 100.00005] {
        let p = price_worst_of_autocallable(&mk_1d(spot, 1e-8), 32, 7).unwrap();
        assert!(
            (p - 100.0).abs() < 1e-8,
            "false autocall or moneyness distortion at spot={spot}: price={p}"
        );
    }

    // Central FD around 100.00005 has no half-tick discontinuity cliff.
    let h = 1e-5;
    let p_up = price_worst_of_autocallable(&mk_1d(100.00005 + h, 0.20), 64, 7).unwrap();
    let p_dn = price_worst_of_autocallable(&mk_1d(100.00005 - h, 0.20), 64, 7).unwrap();
    let fd = (p_up - p_dn) / (2.0 * h);
    assert!(
        fd.abs() < 1e-6,
        "unexpected half-tick FD cliff at 100.00005: fd={fd}"
    );

    // try_price_worst_of_autocallable rolls back ArenaTape on non-SPD correlation.
    let guard = TapeScope::guard();
    let (s0, s1, s2, r01) =
        TapeScope::with_active(|t| (t.input(100.0), t.input(100.0), t.input(100.0), t.input(0.9)));
    let before = TapeScope::with_active(|t| t.len());
    let bad = WorstOfAutocallableSpec {
        notional: TapeVar::from_f64(100.0),
        spots: vec![s0, s1, s2],
        vols: vec![TapeVar::from_f64(0.2); 3],
        divs: vec![TapeVar::zero(); 3],
        rate: TapeVar::from_f64(0.02),
        correlation: vec![
            vec![TapeVar::one(), r01, r01],
            vec![r01, TapeVar::one(), TapeVar::from_f64(-0.9)],
            vec![r01, TapeVar::from_f64(-0.9), TapeVar::one()],
        ],
        observation_times: vec![1.0],
        autocall_barriers: vec![TapeVar::from_f64(1.05)],
        redemption_bonuses: vec![TapeVar::zero()],
        coupon_barriers: vec![TapeVar::from_f64(0.8)],
        coupon_rates: vec![TapeVar::from_f64(0.02)],
        memory_coupon: false,
        knock_in_barrier: TapeVar::from_f64(0.6),
        put_strike: TapeVar::one(),
        observe_ki_all_dates: false,
        smoothing_half_width: 0.02,
        smooth_min_temp: 0.01,
    };
    assert!(try_price_worst_of_autocallable(&bad, 16, 7).is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
    drop(guard.stop());
}

#[test]
fn autocallable_checked_typed_boundaries_validation_and_tape_rollback() {
    use ql_ad::{Dual, Real, TapeScope, TapeVar};
    use ql_exotics::{
        AutocallableError, WorstOfAutocallableSpec, price_worst_of_autocallable_aad_typed,
        price_worst_of_autocallable_reverse_aad_with_diagnostics,
        price_worst_of_autocallable_typed, try_price_worst_of_autocallable_aad_typed,
        try_price_worst_of_autocallable_reverse_aad_with_diagnostics,
        try_price_worst_of_autocallable_typed,
    };

    let base = WorstOfAutocallableSpec {
        notional: 100.0,
        spots: vec![100.0, 95.0],
        vols: vec![0.20, 0.25],
        divs: vec![0.01, 0.0],
        rate: 0.03,
        correlation: vec![vec![1.0, 0.4], vec![0.4, 1.0]],
        observation_times: vec![0.5, 1.0],
        autocall_barriers: vec![1.05, 1.00],
        redemption_bonuses: vec![0.0, 0.0],
        coupon_barriers: vec![0.80, 0.80],
        coupon_rates: vec![0.02, 0.02],
        memory_coupon: true,
        knock_in_barrier: 0.65,
        put_strike: 1.0,
        observe_ki_all_dates: true,
        smoothing_half_width: 0.02,
        smooth_min_temp: 0.01,
    };

    // Valid inputs match legacy typed entry points identically.
    let p_ok = try_price_worst_of_autocallable_typed(&base, 64, 11).unwrap();
    assert_eq!(
        p_ok,
        price_worst_of_autocallable_typed(&base, 64, 11).unwrap()
    );
    let aad_ok = try_price_worst_of_autocallable_aad_typed(&base, 64, 4, 11).unwrap();
    assert_eq!(
        aad_ok,
        price_worst_of_autocallable_aad_typed(&base, 64, 4, 11).unwrap()
    );
    let rev_ok =
        try_price_worst_of_autocallable_reverse_aad_with_diagnostics(&base, 64, 4, 11).unwrap();
    assert_eq!(
        rev_ok,
        price_worst_of_autocallable_reverse_aad_with_diagnostics(&base, 64, 4, 11).unwrap()
    );

    // Invalid paths == 0 and bins == 0.
    assert!(matches!(
        try_price_worst_of_autocallable_typed(&base, 0, 11),
        Err(AutocallableError::InvalidInput(_))
    ));
    assert!(matches!(
        try_price_worst_of_autocallable_aad_typed(&base, 0, 4, 11),
        Err(AutocallableError::InvalidInput(_))
    ));
    assert!(matches!(
        try_price_worst_of_autocallable_aad_typed(&base, 64, 0, 11),
        Err(AutocallableError::InvalidInput(_))
    ));
    assert!(matches!(
        try_price_worst_of_autocallable_reverse_aad_with_diagnostics(&base, 0, 4, 11),
        Err(AutocallableError::InvalidInput(_))
    ));
    assert!(matches!(
        try_price_worst_of_autocallable_reverse_aad_with_diagnostics(&base, 64, 0, 11),
        Err(AutocallableError::InvalidInput(_))
    ));

    // Invalid economic/matrix inputs rejected by all three checked typed entry points.
    let mut bad_cases: Vec<WorstOfAutocallableSpec<f64>> = Vec::new();
    let mut c = base.clone();
    c.spots[0] = -10.0;
    bad_cases.push(c);
    let mut c = base.clone();
    c.spots[1] = 0.0;
    bad_cases.push(c);
    let mut c = base.clone();
    c.vols[0] = -0.1;
    bad_cases.push(c);
    let mut c = base.clone();
    c.observation_times = vec![1.0, 0.5];
    bad_cases.push(c);
    let mut c = base.clone();
    c.observation_times = vec![0.5, 0.5];
    bad_cases.push(c);
    let mut c = base.clone();
    c.observation_times = vec![0.0, 1.0];
    bad_cases.push(c);
    let mut c = base.clone();
    c.correlation[0][0] = 0.99;
    bad_cases.push(c);
    let mut c = base.clone();
    c.correlation[0][1] = 0.2;
    c.correlation[1][0] = 0.5;
    bad_cases.push(c);
    let mut c = base.clone();
    c.correlation[0][1] = 1.0;
    c.correlation[1][0] = 1.0;
    bad_cases.push(c);

    for bad in &bad_cases {
        assert!(matches!(
            try_price_worst_of_autocallable_typed(bad, 32, 11),
            Err(AutocallableError::InvalidInput(_))
        ));
        assert!(matches!(
            try_price_worst_of_autocallable_aad_typed(bad, 32, 2, 11),
            Err(AutocallableError::InvalidInput(_))
        ));
        assert!(matches!(
            try_price_worst_of_autocallable_reverse_aad_with_diagnostics(bad, 32, 2, 11),
            Err(AutocallableError::InvalidInput(_))
        ));
    }

    // Non-finite Dual tangent lanes rejected.
    let bad_dual = WorstOfAutocallableSpec {
        notional: Dual::<1>::from_value(100.0),
        spots: vec![
            Dual {
                val: 100.0,
                d: [f64::NAN],
            },
            Dual::from_value(95.0),
        ],
        vols: vec![Dual::from_value(0.20), Dual::from_value(0.25)],
        divs: vec![Dual::from_value(0.01), Dual::from_value(0.0)],
        rate: Dual::from_value(0.03),
        correlation: vec![
            vec![Dual::one(), Dual::from_value(0.4)],
            vec![Dual::from_value(0.4), Dual::one()],
        ],
        observation_times: vec![0.5, 1.0],
        autocall_barriers: vec![Dual::from_value(1.05), Dual::from_value(1.0)],
        redemption_bonuses: vec![Dual::zero(), Dual::zero()],
        coupon_barriers: vec![Dual::from_value(0.8), Dual::from_value(0.8)],
        coupon_rates: vec![Dual::from_value(0.02), Dual::from_value(0.02)],
        memory_coupon: true,
        knock_in_barrier: Dual::from_value(0.65),
        put_strike: Dual::one(),
        observe_ki_all_dates: true,
        smoothing_half_width: 0.02,
        smooth_min_temp: 0.01,
    };
    assert!(matches!(
        try_price_worst_of_autocallable_typed(&bad_dual, 16, 11),
        Err(AutocallableError::InvalidInput(_))
    ));

    // Zero ArenaTape growth on Err (both late Cholesky failure and non-finite output overflow).
    let guard = TapeScope::guard();
    let (s0, s1, s2, r01) =
        TapeScope::with_active(|t| (t.input(100.0), t.input(100.0), t.input(100.0), t.input(0.9)));
    let before = TapeScope::with_active(|t| t.len());
    let bad_spd = WorstOfAutocallableSpec {
        notional: TapeVar::from_f64(100.0),
        spots: vec![s0, s1, s2],
        vols: vec![TapeVar::from_f64(0.2); 3],
        divs: vec![TapeVar::zero(); 3],
        rate: TapeVar::from_f64(0.02),
        correlation: vec![
            vec![TapeVar::one(), r01, r01],
            vec![r01, TapeVar::one(), TapeVar::from_f64(-0.9)],
            vec![r01, TapeVar::from_f64(-0.9), TapeVar::one()],
        ],
        observation_times: vec![1.0],
        autocall_barriers: vec![TapeVar::from_f64(1.05)],
        redemption_bonuses: vec![TapeVar::zero()],
        coupon_barriers: vec![TapeVar::from_f64(0.8)],
        coupon_rates: vec![TapeVar::from_f64(0.02)],
        memory_coupon: false,
        knock_in_barrier: TapeVar::from_f64(0.6),
        put_strike: TapeVar::one(),
        observe_ki_all_dates: false,
        smoothing_half_width: 0.02,
        smooth_min_temp: 0.01,
    };
    assert!(matches!(
        try_price_worst_of_autocallable_typed(&bad_spd, 16, 7),
        Err(AutocallableError::InvalidInput(_))
    ));
    assert_eq!(TapeScope::with_active(|t| t.len()), before);

    let overflow_spec = WorstOfAutocallableSpec {
        notional: TapeVar::from_f64(1e308),
        spots: vec![s0],
        vols: vec![TapeVar::from_f64(0.2)],
        divs: vec![TapeVar::zero()],
        rate: TapeVar::from_f64(-1000.0),
        correlation: vec![vec![TapeVar::one()]],
        observation_times: vec![1.0],
        autocall_barriers: vec![TapeVar::from_f64(1.05)],
        redemption_bonuses: vec![TapeVar::zero()],
        coupon_barriers: vec![TapeVar::from_f64(0.8)],
        coupon_rates: vec![TapeVar::from_f64(0.02)],
        memory_coupon: false,
        knock_in_barrier: TapeVar::from_f64(0.6),
        put_strike: TapeVar::one(),
        observe_ki_all_dates: false,
        smoothing_half_width: 0.02,
        smooth_min_temp: 0.01,
    };
    assert!(matches!(
        try_price_worst_of_autocallable_typed(&overflow_spec, 16, 7),
        Err(AutocallableError::InvalidInput(_))
    ));
    assert_eq!(TapeScope::with_active(|t| t.len()), before);

    // Reverse AAD checked entry point also leaves active outer tape untouched on Err.
    assert!(try_price_worst_of_autocallable_reverse_aad_with_diagnostics(&base, 16, 0, 7).is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
    drop(guard.stop());
}

#[test]
fn everest_option_multi_scale_spot_homogeneity_guards_and_ad() {
    use ql_ad::{Dual, Real};
    use ql_exotics::{EverestOptionSpec, price_everest_option_mc_ad};

    // Everest relative performance is S_i(T) / S_i(0), so initial price scale of each
    // asset MUST NOT affect the option value (`[100, 200, 50]` == `[100, 100, 100]` == `[1, 1000, 0.01]`).
    let mk = |spots: Vec<f64>| EverestOptionSpec {
        spots,
        vols: vec![0.20, 0.25, 0.30],
        correlation: 0.40,
        rate: 0.03,
        expiry: 2.0,
        strike: 0.0,
        notional: 100.0,
        tau_temp: 0.01,
    };
    let unit = price_everest_option_mc_ad(&mk(vec![100.0, 100.0, 100.0]), 512);
    let multi = price_everest_option_mc_ad(&mk(vec![100.0, 200.0, 50.0]), 512);
    let extreme = price_everest_option_mc_ad(&mk(vec![1.0, 1000.0, 0.01]), 512);
    assert!(unit > 0.0 && unit < 100.0);
    assert!(
        (unit - multi).abs() < 1e-13,
        "Everest spot scale leak: unit={unit} multi={multi}"
    );
    assert!(
        (unit - extreme).abs() < 1e-13,
        "Everest extreme scale leak: unit={unit} extreme={extreme}"
    );

    // Non-positive spot in any asset returns 0.0 safely (no div-by-zero / NaN).
    assert_eq!(
        price_everest_option_mc_ad(&mk(vec![100.0, 0.0, 50.0]), 64),
        0.0
    );
    assert_eq!(
        price_everest_option_mc_ad(&mk(vec![100.0, -5.0, 50.0]), 64),
        0.0
    );

    // Dual AD: d(price)/d(spot_i) == 0 (scale invariance), d(price)/d(vol_0) < 0 (worst-of short vega),
    // matching central FD.
    let eval_v0 = |v0: f64| {
        price_everest_option_mc_ad(
            &EverestOptionSpec {
                spots: vec![100.0, 200.0, 50.0],
                vols: vec![v0, 0.25, 0.30],
                correlation: 0.40,
                rate: 0.03,
                expiry: 2.0,
                strike: 0.0,
                notional: 100.0,
                tau_temp: 0.01,
            },
            256,
        )
    };
    let ad = price_everest_option_mc_ad(
        &EverestOptionSpec {
            spots: vec![
                Dual::<3>::variable(100.0, 0),
                Dual::variable(200.0, 1),
                Dual::from_value(50.0),
            ],
            vols: vec![
                Dual::variable(0.20, 2),
                Dual::from_value(0.25),
                Dual::from_value(0.30),
            ],
            correlation: Dual::from_value(0.40),
            rate: Dual::from_value(0.03),
            expiry: Dual::from_value(2.0),
            strike: Dual::from_value(0.0),
            notional: Dual::from_value(100.0),
            tau_temp: Dual::from_value(0.01),
        },
        256,
    );
    assert!(ad.all_lanes_finite());
    assert!(
        ad.d[0].abs() < 1e-13,
        "spot_0 sensitivity should be 0, got {}",
        ad.d[0]
    );
    assert!(
        ad.d[1].abs() < 1e-13,
        "spot_1 sensitivity should be 0, got {}",
        ad.d[1]
    );
    let h = 1e-6;
    let fd_v0 = (eval_v0(0.20 + h) - eval_v0(0.20 - h)) / (2.0 * h);
    assert!((ad.d[2] - fd_v0).abs() < 1e-6);
}

#[test]
fn timer_option_checked_rolls_back_arena_tape_on_err() {
    use ql_ad::{Real, TapeScope, TapeVar};
    use ql_exotics::{TimerOptionSpec, try_price_timer_option_analytic};
    use ql_models::HestonParams;

    let guard = TapeScope::guard();
    let (s_tv, v0_tv) = TapeScope::with_active(|t| (t.input(100.0), t.input(0.04)));
    let before = TapeScope::with_active(|t| t.len());

    // 1. Trigger a late solver/output failure (Put with huge negative rate overflows K * exp(-r*T)
    //    to +inf after recording intermediate Brent/IFT tape nodes) -> Err AND full rollback.
    let overflow_spec = TimerOptionSpec {
        spot: s_tv,
        strike: TapeVar::from_f64(100.0),
        rate: TapeVar::from_f64(-1000.0),
        div_yield: TapeVar::zero(),
        variance_budget: TapeVar::from_f64(0.04),
        is_call: false,
    };
    let h_ok = HestonParams {
        v0: v0_tv,
        kappa: TapeVar::from_f64(2.0),
        theta: TapeVar::from_f64(0.04),
        sigma_v: TapeVar::from_f64(0.3),
        rho: TapeVar::from_f64(-0.5),
    };
    assert!(try_price_timer_option_analytic(&overflow_spec, &h_ok).is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), before);

    // 2. Also reject non-positive variance budget without leaving nodes on tape.
    let bad_budget = TimerOptionSpec {
        variance_budget: TapeVar::from_f64(-0.01),
        ..overflow_spec
    };
    assert!(try_price_timer_option_analytic(&bad_budget, &h_ok).is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
    drop(guard.stop());
}

#[test]
fn asian_moment_matching_is_invariant_to_fixing_order_and_currency_scale() {
    use ql_exotics::{
        price_geometric_asian_discrete as geometric,
        price_turnbull_wakeman_arithmetic_asian as arithmetic,
    };
    use ql_instruments::OptionType::Call;
    use ql_vol::black_scholes_price;
    let (r, q, v, t) = (0.04_f64, 0.015_f64, 0.29_f64, 1.5_f64);
    let times = [0.2, 0.55, 0.9, 1.5];
    let mut first = 0.;
    let mut second = 0.;
    let mut avg_time = 0.;
    let mut geo_time = 0.;
    for a in times {
        first += ((r - q) * a).exp() / 4.;
        avg_time += a / 4.;
        for b in times {
            second += ((r - q) * (a + b) + v * v * a.min(b)).exp() / 16.;
            geo_time += a.min(b) / 16.;
        }
    }
    let mean = (r - q - v * v * 0.5) * avg_time + v * v * geo_time * 0.5;
    let geo = black_scholes_price(
        100.,
        99.,
        v * (geo_time / t).sqrt(),
        t,
        r,
        r - mean / t,
        true,
    );
    let tw = black_scholes_price(
        100.,
        99.,
        ((second / first.powi(2)).ln() / t).sqrt(),
        t,
        r,
        r - first.ln() / t,
        true,
    );
    for fixings in [times, [0.9, 0.2, 1.5, 0.55]] {
        for unit in [1., 1e-200, 1e200] {
            let g = geometric(100. * unit, 99. * unit, r, q, v, &fixings, t, Call) / unit;
            let a = arithmetic(100. * unit, 99. * unit, r, q, v, &fixings, t, 0, 0., Call) / unit;
            assert!((g - geo).abs() < 2e-12, "{g} vs {geo} at {unit:e}");
            assert!((a - tw).abs() < 2e-12, "{a} vs {tw} at {unit:e}");
        }
    }
    // One remaining observation after three historical prices.
    let locked = arithmetic(100., 99., r, q, v, &[t], t, 3, 101., Call);
    assert!((locked - 0.25 * black_scholes_price(100., 93., v, t, r, q, true)).abs() < 2e-13);
}

#[test]
fn turnbull_wakeman_time_zero_is_spot_before_matching_live_moments() {
    use ql_ad::Dual2;
    use ql_exotics::price_turnbull_wakeman_arithmetic_asian as asian;
    use ql_instruments::OptionType::{Call, Put};
    for vol in [2., 30.] {
        for (side, expected) in [(Call, 50.), (Put, 0.)] {
            assert_eq!(
                asian(100., 50., 0., 0., vol, &[0., 2.], 2., 0, 0., side),
                expected
            );
        }
    }

    type D = Dual2<1>;
    let c = D::from_value;
    let spot = D::variable(100., 0);
    // Two valuation-date prints and one past print leave one vanilla,
    // struck at 4K − 2S − history. Payment is six months after the fixing.
    for side in [Call, Put] {
        let v = asian(
            spot,
            c(100.),
            c(0.03),
            c(0.01),
            c(0.4),
            &[c(0.), c(1.), c(0.)],
            c(1.5),
            1,
            c(97.),
            side,
        );
        let exact = ql_vol::black_scholes_price(
            spot,
            c(303.) - spot * 2.,
            c(0.4),
            c(1.),
            c(0.03),
            c(0.01),
            side.is_call(),
        ) * (0.25 * (-0.015_f64).exp());
        assert!((v.val - exact.val).abs() < 1e-12);
        assert!((v.d1[0] - exact.d1[0]).abs() < 1e-13);
        assert!((v.d2[0][0] - exact.d2[0][0]).abs() < 1e-13);
    }
}

#[test]
fn asian_atm_retains_the_right_vega_and_geometric_curvature_at_zero_variance() {
    use ql_ad::{Dual2, Real, TapeScope, TapeVar};
    use ql_exotics::{
        price_geometric_asian_discrete as geometric,
        price_turnbull_wakeman_arithmetic_asian as arithmetic,
    };
    use ql_instruments::OptionType::Call;
    let vega = 100. * (0.625 / std::f64::consts::TAU).sqrt();
    type D = Dual2<1>;
    let c = D::from_value;
    for v in [0., 1e-12, 1e-18] {
        let times = [c(0.5), c(1.)];
        let g = geometric(
            c(100.),
            c(100.),
            c(0.),
            c(0.),
            D::variable(v, 0),
            &times,
            c(1.),
            Call,
        );
        let a = arithmetic(
            c(100.),
            c(100.),
            c(0.),
            c(0.),
            D::variable(v, 0),
            &times,
            c(1.),
            0,
            c(0.),
            Call,
        );
        for p in [g, a] {
            assert!(p.all_lanes_finite());
            assert!((p.val - v * vega).abs() <= 1e-10 * v, "{p:?}");
            assert!((p.d1[0] - vega).abs() < 1e-10, "{p:?}");
        }
        // E[G] = 100 exp(−sigma² / 16). Half of that displacement
        // enters the small-volatility ATM call expansion.
        assert!((g.d2[0][0] + 6.25).abs() < 1e-8, "{g:?}");
        assert!(a.d2[0][0].abs() < 1e-8, "{a:?}");
    }
    TapeScope::start_recording();
    let v = TapeScope::with_active(|t| t.input(0.));
    let c = TapeVar::from_f64;
    let value = arithmetic(
        c(100.),
        c(100.),
        c(0.),
        c(0.),
        v,
        &[c(0.5), c(1.)],
        c(1.),
        0,
        c(0.),
        Call,
    );
    let slope = TapeScope::gradient_from(value).gradient(v);
    TapeScope::stop_recording();
    assert!((slope - vega).abs() < 1e-12);
}

#[test]
fn lookback_report_agrees_with_integrated_extrema_and_historical_minimum_risk() {
    use ql_ad::{Dual2, Real};
    use ql_exotics::{
        GoldmanSosinGattoLookbackSpec, evaluate_goldman_sosin_gatto_lookback_reflection as evaluate,
    };
    type D = Dual2<1>;
    let c = D::from_f64;
    // Integrate the upper and lower first-passage probabilities over
    // possible extremes. The minimum sensitivity is discounted survival.
    for (r, q, v, call, put, fixed, slope) in [
        (
            0.05,
            0.015,
            0.25,
            20.610_496_154_792_166,
            19.767_112_855_265_37,
            23.155_364_365_500_233,
            -0.252_045_962_045_516_16,
        ),
        (
            0.05,
            0.05,
            0.2,
            15.364_255_046_057_732,
            16.893_878_786_760_8,
            16.893_878_786_760_816,
            -0.281_011_442_310_825_3,
        ),
        (
            0.01,
            0.07,
            0.2,
            12.567_464_397_085_73,
            20.450_014_049_806_093,
            14.684_412_665_484_11,
            -0.215_643_471_290_004_38,
        ),
    ] {
        for unit in [1., 1e-100, 1e100] {
            let report = evaluate(&GoldmanSosinGattoLookbackSpec {
                spot_price_s0: c(100. * unit),
                realized_minimum_smin: D::variable(92., 0) * unit,
                realized_maximum_smax: c(106. * unit),
                fixed_strike_k: c(100. * unit),
                risk_free_rate_r: c(r),
                dividend_yield_q: c(q),
                volatility_sigma: c(v),
                maturity_years_t: c(1.),
            });
            assert!(
                (report.floating_strike_lookback_call.val / unit - call).abs() < 2e-11,
                "{report:?}"
            );
            assert!((report.floating_strike_lookback_put.val / unit - put).abs() < 2e-11);
            assert!((report.fixed_strike_lookback_call.val / unit - fixed).abs() < 2e-11);
            assert!((report.minimum_reset_sensitivity.val - slope).abs() < 2e-13);
            assert!((report.floating_strike_lookback_call.d1[0] / unit - slope).abs() < 2e-13);
            assert!(
                (report.floating_strike_lookback_call.d2[0][0] / unit
                    - report.minimum_reset_sensitivity.d1[0])
                    .abs()
                    < 2e-13
            );
            assert!(report.reflection_principle_bonus_value.val > 0.);
            assert!(report.lookback_over_vanilla_ratio.val > 1.);
        }
    }
}

#[test]
fn lookback_prices_resolve_dispersion_below_the_spot_ulp_and_large_carry() {
    use ql_ad::Dual2;
    use ql_exotics::{price_fixed_lookback_continuous, price_floating_lookback_continuous};
    use ql_instruments::{
        LookbackOptionValuationSpec, OptionType::*,
        evaluate_lookback_floating_and_fixed_strike_option,
    };
    for call in [Call, Put] {
        let v = 1e-18;
        let expected = 100. * (2. / std::f64::consts::PI).sqrt();
        let fixed = price_fixed_lookback_continuous(100., 100., 100., 0., 0., v, 1., call);
        let floating = price_floating_lookback_continuous(100., 100., 0., 0., v, 1., call);
        assert!((fixed / v - expected).abs() < 1e-12, "{fixed:e}");
        assert!((floating / v - expected).abs() < 1e-12, "{floating:e}");
        let c = Dual2::<1>::from_value;
        let zero = Dual2::variable(0., 0);
        for (rate, dividend) in [(0., 0.), (0.05, 0.01), (0.01, 0.05)] {
            let fixed = price_fixed_lookback_continuous(
                c(100.),
                c(100.),
                c(100.),
                c(rate),
                c(dividend),
                zero,
                c(1.),
                call,
            );
            let floating = price_floating_lookback_continuous(
                c(100.),
                c(100.),
                c(rate),
                c(dividend),
                zero,
                c(1.),
                call,
            );
            let side = if call.is_call() { 1. } else { -1. };
            for (price, sign) in [(floating, side), (fixed, -side)] {
                if rate == dividend {
                    assert!((price.d1[0] - expected).abs() < 1e-12);
                    assert!((price.d2[0][0] + 50. * sign).abs() < 1e-12);
                } else {
                    let r = if (rate - dividend) * sign > 0. {
                        rate
                    } else {
                        dividend
                    };
                    let curvature = 100. * (-r).exp() / (rate - dividend).abs();
                    assert_eq!(price.d1[0], 0.);
                    assert!((price.d2[0][0] / curvature - 1.).abs() < 1e-14);
                }
            }
        }
    }
    for (r, q) in [(0.01, 0.25), (0.25, 0.01)] {
        let report =
            evaluate_lookback_floating_and_fixed_strike_option(&LookbackOptionValuationSpec {
                spot: 100.,
                realized_running_min_spot: 92.,
                realized_running_max_spot: 106.,
                fixed_strike: 100.,
                risk_free_rate: r,
                dividend_yield: q,
                volatility: 0.001,
                expiry_time_years: 1.,
            })
            .unwrap();
        let value = if r > q {
            report.floating_strike_lookback_put_price
        } else {
            report.floating_strike_lookback_call_price
        };
        let expected = 100. * (-q).exp() * 1e-6 / (2. * (r - q).abs());
        assert!((value - expected).abs() < 1e-13);
    }
}

#[test]
fn fractional_partial_and_extreme_spread_prices_match_their_monitoring_windows() {
    use ql_exotics::{
        HeynenKatPartialFractionalLookbackSpec as Spec,
        evaluate_heynen_kat_partial_fractional_lookback_and_extreme_spread as evaluate,
    };
    let spec = Spec {
        spot: 100.,
        running_min: 92.,
        running_max: 106.,
        fixed_strike: 100.,
        rate: 0.05,
        dividend_yield: 0.015,
        volatility: 0.25,
        maturity_t2: 1.,
        monitoring_end_t1: 0.5,
        fractional_multiplier_lambda: 1.15,
    };
    let r = evaluate(&spec);
    // Condition on the stock at the monitoring end, integrate over its
    // Brownian-bridge minimum, and value the residual vanilla.
    assert!(
        (r.fractional_floating_lookback_call - 11.176_655_398_917_34).abs() < 1e-10,
        "{r:?}"
    );
    assert!((r.heynen_kat_partial_window_call - 18.681_330_644_509_78).abs() < 1e-10);
    assert!((r.hindsight_extreme_spread_option - 7.248_630_414_283_248).abs() < 1e-10);
    let same = evaluate(&Spec {
        monitoring_end_t1: 1.,
        fractional_multiplier_lambda: 1.,
        ..spec
    });
    assert_eq!(same.hindsight_extreme_spread_option, 0.);
    assert_eq!(
        same.full_floating_lookback_call,
        same.heynen_kat_partial_window_call
    );
    assert_eq!(
        same.full_floating_lookback_call,
        same.fractional_floating_lookback_call
    );
    let rising = evaluate(&Spec {
        running_max: 100.,
        rate: 0.1,
        dividend_yield: 0.,
        volatility: 0.,
        ..spec
    });
    assert!(
        (rising.hindsight_extreme_spread_option - 100. * (-(-0.05_f64).exp_m1())).abs() < 1e-12
    );
    let flat = evaluate(&Spec {
        running_max: 100.,
        rate: 0.,
        dividend_yield: 0.,
        volatility: 0.,
        ..spec
    });
    assert_eq!(flat.hindsight_extreme_spread_option, 0.);
    assert_eq!(flat.full_floating_lookback_call, 8.);
    assert_eq!(flat.fractional_floating_lookback_call, 0.);
    assert_eq!(flat.heynen_kat_partial_window_call, 8.);
}

#[test]
fn curran_moments_preserve_signed_covariances_and_price_between_valid_bounds() {
    use ql_exotics::{
        CurranRogersShiArithmeticAsianSpec as Spec,
        price_curran_rogers_shi_arithmetic_asian as evaluate,
    };
    // Exact two-fixing references integrate the vanilla continuation
    // with strike 2K−S(t1) against the first lognormal fixing.
    // The full and upper columns independently integrate the conditional
    // moment fit and evaluate the Deelstra–Diallo–Vanmaele bound.
    for (k, r, q, v, t1, exact, full, upper) in [
        (
            100.,
            0.,
            0.,
            0.2,
            0.5,
            6.300_733_879_877_731,
            6.300_732_835_032_613,
            6.381_425_918_305_505,
        ),
        (
            112.,
            0.03,
            0.01,
            0.3,
            0.25,
            4.078_262_715_120_107,
            4.078_067_224_941_499,
            4.380_361_518_605_500_5,
        ),
        (
            80.,
            0.03,
            0.01,
            0.3,
            0.25,
            21.564_163_368_809_15,
            21.563_933_089_254_352,
            21.638_713_904_058_697,
        ),
    ] {
        for unit in [1., 1e200, 1e-200] {
            let a = evaluate(&Spec {
                spot: 100. * unit,
                strike: k * unit,
                risk_free_rate: r,
                dividend_yield: q,
                vol: v,
                fixing_times: vec![t1, 1.],
            });
            assert!(
                a.curran_jensen_lower_bound_i1 / unit <= exact
                    && a.rogers_shi_upper_bound / unit >= exact
            );
            assert!(
                (a.rogers_shi_upper_bound / unit - upper).abs() < 2e-11,
                "{a:?}"
            );
            assert!(
                (a.curran_full_conditioned_price / unit - full).abs() < 1e-5,
                "{a:?}"
            );
            assert!((a.curran_full_conditioned_price / unit - exact).abs() < 3e-4);
        }
    }
}

#[test]
fn curran_low_vol_and_deterministic_fixings_preserve_limits_and_risk() {
    use ql_ad::{Dual2, Real};
    use ql_exotics::{
        CurranRogersShiArithmeticAsianSpec as Spec,
        price_curran_rogers_shi_arithmetic_asian as evaluate,
    };
    type D = Dual2<2>;
    let c = D::from_f64;
    let spec = |vol, fixing_times| Spec {
        spot: D::variable(100., 0),
        strike: c(100.),
        risk_free_rate: c(0.),
        dividend_yield: c(0.),
        vol: D::variable(vol, 1),
        fixing_times,
    };
    let exact = ql_vol::black_scholes_price(100., 100., 0.2, 1., 0., 0., true);
    for (times, weight) in [(vec![c(0.), c(1.)], 0.5), (vec![c(1.), c(1.)], 1.)] {
        let a = evaluate(&spec(0.2, times));
        assert_eq!(a.rogers_shi_bound_spread.val, 0.);
        assert!((a.curran_full_conditioned_price.val - exact * weight).abs() < 1e-12);
    }
    let right = 100. * (0.625 / std::f64::consts::TAU).sqrt();
    for sigma in [0.2, 1e-12, 1e-18] {
        let a = evaluate(&spec(sigma, vec![c(0.5), c(1.)]));
        assert!(a.curran_full_conditioned_price.all_lanes_finite(), "{a:?}");
        let lower = a.curran_jensen_lower_bound_i1;
        assert!((a.delta.val - lower.d1[0]).abs() < 1e-10, "{a:?}");
        assert!((a.vega.val - lower.d1[1]).abs() < 1e-10, "{a:?}");
        if sigma < 1e-10 {
            assert!(
                (a.curran_full_conditioned_price.val / sigma - right).abs() < 1e-10,
                "{a:?}"
            );
        }
    }
    check_ad_vs_fd!(
        [100., 100., 0.2],
        [1e-3, 1e-3, 1e-4],
        |p| evaluate(&Spec {
            spot: p[0],
            strike: p[1],
            vol: p[2],
            risk_free_rate: Real::from_f64(0.03),
            dividend_yield: Real::zero(),
            fixing_times: [0.25, 0.5, 0.75, 1.].map(Real::from_f64).to_vec()
        })
        .curran_full_conditioned_price,
        1e-6,
        1e-4,
        "conditioned Asian"
    );
}

#[test]
fn bgk_reports_match_discounted_down_out_with_an_active_contractual_barrier() {
    use ql_ad::Dual;
    use ql_exotics::*;
    type D = Dual<1>;
    let c = D::from_value;
    for (r, q, k, h, sigma, t) in [
        (0., 0., 100., 90., 1e-20, 1.),
        (0., 0., 100., 100_f64.next_down(), 1e-15, 1.),
        (0., 0., 100., 99.99998, 1e-6, 1.),
        (-0.08, 0.01, 70., 92., 0.001, 1.),
        (0.03, 0., 95., 90., 0., 2.),
        (0.02, 0.01, 70., 80., 0.2, 0.),
        (0.01, 0., 100., 80., 0.2, 1e-7),
        (0.025, 0., 100., 90., 0.21, 1.),
        (0.04, 0.01, 60., 90., 0.22, 1.),
    ] {
        let barrier = D::variable(h, 0);
        let b = BarrierOptionSpec {
            option_type: OptionType::Call,
            barrier_type: BarrierType::DownOut,
            spot: c(100.),
            strike: c(k),
            barrier,
            rebate: c(0.),
            rate: c(r),
            div_yield: c(q),
            vol: c(sigma),
            expiry: c(t),
            monitoring: MonitoringFrequency::Continuous,
        };
        let report = evaluate_broadie_glasserman_kou_discrete_barrier_continuity_correction(
            &BroadieGlassermanKouDiscreteBarrierSpec {
                spot_price_s0: b.spot,
                strike_price_k: b.strike,
                contractual_down_barrier_h: barrier,
                discrete_monitoring_dates_m: c(52.),
                risk_free_rate_r: b.rate,
                dividend_yield_q: b.div_yield,
                volatility_sigma: b.vol,
                maturity_years_t: b.expiry,
            },
        );
        let pair = [
            report.continuous_down_and_out_call_price,
            report.bgk_discrete_down_and_out_call_price,
        ];
        for (price, monitoring) in pair.into_iter().zip([
            MonitoringFrequency::Continuous,
            MonitoringFrequency::Discrete { observations: 52 },
        ]) {
            let expected = price_barrier_option(&BarrierOptionSpec { monitoring, ..b });
            assert!(
                (price.val - expected.val).abs() <= 2e-11 * expected.val.abs(),
                "{b:?} {price:?} vs {expected:?}"
            );
            assert!(
                (price.d[0] - expected.d[0]).abs() <= 2e-10 * (1. + expected.d[0].abs()),
                "{b:?} {price:?} vs {expected:?}"
            );
        }
        if q == 0. {
            let no_div = evaluate_broadie_glasserman_kou_discrete_barrier_call(
                &BroadieGlassermanKouDiscreteBarrierCallSpec {
                    spot_price_s0: b.spot,
                    strike_price_k: b.strike,
                    lower_barrier_h: barrier,
                    risk_free_rate_r: b.rate,
                    volatility_sigma: b.vol,
                    maturity_years_t: b.expiry,
                    monitoring_intervals_m: c(52.),
                },
            );
            assert_eq!(
                no_div.continuous_down_and_out_call.into_parts(),
                pair[0].into_parts()
            );
            assert_eq!(
                no_div.discrete_bgk_down_and_out_call.into_parts(),
                pair[1].into_parts()
            );
        }
    }
}

#[test]
fn exponential_down_out_and_excursion_shift_match_conditioned_terminal_payoffs() {
    use ql_ad::Dual2;
    use ql_exotics::*;
    type D = Dual2<1>;
    let c = D::from_value;
    // Integrated the discounted call times the survival and crossing weights
    // of a conditional log-price bridge with moving terminal boundary H(T).
    for (h, k, r, q, vol, delta, out, hit) in [
        (
            99.95,
            103.,
            0.04,
            0.015,
            0.22,
            0.02,
            0.04933463497792555,
            8.375825588817532,
        ),
        (
            90.,
            100.,
            0.01,
            0.,
            0.01,
            0.03,
            1.0779159002642033,
            6.412572809864122e-73,
        ),
        (
            80.,
            100.,
            0.03,
            0.01,
            0.05,
            0.,
            3.089640061778289,
            1.196320880800296e-19,
        ),
        (
            99.99,
            100.,
            0.02,
            0.,
            0.2,
            -1000.,
            8.856054520684198,
            0.05998275788834011,
        ),
        (
            99.95,
            95.,
            0.02,
            0.,
            0.2,
            -0.1,
            0.096_327_297_386_362_9,
            11.517442334735085,
        ),
        (90., 100., 0.02, 0., 1e-200, 0., 1.9801326693244699, 0.),
    ] {
        let v = evaluate_kunitomo_ikeda_curved_exponential_barrier_option(
            &KunitomoIkedaCurvedBarrierSpec {
                spot_price_s0: c(100.),
                strike_price_k: c(k),
                initial_down_barrier_h0: c(h),
                barrier_curvature_rate_delta_h: D::variable(delta, 0),
                risk_free_rate_r: c(r),
                dividend_yield_q: c(q),
                volatility_sigma: c(vol),
                maturity_years_t: c(1.),
            },
        );
        let (price, discount) = (
            v.kunitomo_ikeda_down_and_out_call_price,
            v.curved_barrier_knockout_discount,
        );
        assert!((price.val / out - 1.).abs() < 5e-14, "{price:?}");
        if hit == 0. {
            assert_eq!(discount.into_parts(), c(0.).into_parts());
            assert_eq!(price.into_parts(), c(price.val).into_parts());
            continue;
        }
        assert!((discount.val / hit - 1.).abs() < 5e-13, "{discount:?}");
        // For K > H(T), differentiation leaves a constant bridge loading.
        let slope = 2. * ((100. - h) / h).ln_1p() / (vol * vol);
        assert!((discount.d1[0] / (slope * hit) - 1.).abs() < 1e-12);
        assert!(
            (discount.d2[0][0] / (slope * slope * hit) - 1.).abs() < 1e-12,
            "{discount:?} target {}",
            slope * slope * hit
        );
        assert!(
            (price.d1[0] / (-slope * hit) - 1.).abs() < 1e-12,
            "{price:?}"
        );
    }
    // The tilt alone underflows at exp(-790.2), while hit cash stays finite.
    let tail = evaluate_kunitomo_ikeda_curved_exponential_barrier_option(
        &KunitomoIkedaCurvedBarrierSpec {
            spot_price_s0: c(1e202),
            strike_price_k: c(1e202),
            initial_down_barrier_h0: c(9e201),
            barrier_curvature_rate_delta_h: D::variable(-150., 0),
            risk_free_rate_r: c(0.02),
            dividend_yield_q: c(0.),
            volatility_sigma: c(0.2),
            maturity_years_t: c(1.),
        },
    )
    .curved_barrier_knockout_discount;
    assert!((tail.val / 1.0645154152559542e-143 - 1.).abs() < 5e-13);
    assert!((tail.d1[0] / 5.607894653853615e-143 - 1.).abs() < 5e-13);
    for (window, target) in [(0., 18.6284584674018_f64), (0.06, 25.43888680186004)] {
        let p = evaluate_chesney_jeanblanc_yor_parisian_excursion_barrier_call(
            &ChesneyJeanblancYorParisianBarrierSpec {
                spot_price_s0: 100.,
                strike_k: 70.,
                down_barrier_h: 90.,
                excursion_window_years_d: window,
                risk_free_rate_r: 0.04,
                dividend_yield_q: 0.01,
                volatility_sigma: 0.22,
                maturity_years_t: 1.,
            },
        );
        assert!((p.parisian_down_and_out_call_value - target).abs() < 2e-13);
        assert!(
            (p.parisian_excursion_survival_premium - (target - 18.6284584674018)).abs() < 2e-13
        );
    }
}

mod mountain_range_and_cliquets {
    use ql_ad::{Dual, Real, smooth_positive_part};
    use ql_exotics::*;

    #[test]
    fn himalaya_removes_selected_mass_and_considers_every_name() {
        let mut h = HimalayaOptionSpec {
            spots: vec![100., 100.],
            vols: vec![0.; 2],
            div_yields: vec![-0.2, 0.],
            correlation: 0.,
            rate: 0.,
            observation_times: vec![1., 2.],
            strike: 0.,
            notional: 1.,
            temperature: 0.001,
        };
        let eval = |s: &HimalayaOptionSpec| price_himalaya_option_mc_ad(s, 4, 7);
        let first = 0.2f64.exp_m1();
        assert!((eval(&h) - smooth_positive_part(first * 0.5, 1e-4).0).abs() < 1e-14);
        h.observation_times.pop();
        h.div_yields.reverse();
        assert!((eval(&h) - smooth_positive_part(first, 1e-4).0).abs() < 1e-14);
        h.observation_times.push(2.);
        h.temperature = 0.2;
        // Soft selection may split a name, but cannot select more than one whole name.
        let p = 1. / (1. + (-first / h.temperature).exp());
        let locked = p * first + (1. - p) * 0.4f64.exp_m1();
        assert!((eval(&h) - smooth_positive_part(locked * 0.5, 1e-4).0).abs() < 1e-14);
        h.div_yields.fill(-0.2);
        let tied = smooth_positive_part((first + 0.4f64.exp_m1()) * 0.5, 1e-4).0;
        for temp in [0., 1e-6, 0.2] {
            h.temperature = temp;
            assert!((eval(&h) - tied).abs() < 1e-14);
        }
    }

    #[test]
    fn perfect_correlation_and_zero_expiry_do_not_create_rank_dispersion() {
        let mut a = AtlasOptionSpec {
            spots: vec![100., 100.],
            vols: vec![0.4; 2],
            div_yields: vec![0.; 2],
            correlation: 1.,
            rate: 0.,
            expiry: 1.,
            strike: 0.,
            notional: 1.,
            remove_best: 1,
            remove_worst: 0,
        };
        let value = |a: &AtlasOptionSpec| price_atlas_option_mc_ad(a, 128, 43);
        for expiry in [1., 0.] {
            a.expiry = expiry;
            let worst = value(&a);
            std::mem::swap(&mut a.remove_best, &mut a.remove_worst);
            assert_eq!(worst, value(&a));
            if expiry == 0. {
                assert!((worst - 5e-5).abs() < 1e-16);
            }
        }
        a.remove_best = usize::MAX;
        a.remove_worst = 1;
        assert_eq!(value(&a), 0.);
    }

    #[test]
    fn parisian_companion_rainbow_reduces_to_a_single_asset() {
        let mut s = ChesneyYorCumulativeParisianRainbowSpec {
            spot_1: 100.,
            spot_2: 100.,
            strike: 100.,
            par_barrier: 80.,
            excursion_window_d: 0.1,
            vol_1: 0.2,
            vol_2: 0.2,
            div_1: 0.,
            div_2: 0.,
            correlation: 1.,
            risk_free_rate: 0.,
            expiry: 1.,
            is_up_and_out: false,
        };
        let v = 100. * (2. * 0.1f64.norm_cdf() - 1.);
        for vol in [0.2, 0.] {
            s.vol_1 = vol;
            let r = price_chesney_yor_cumulative_parisian_and_rainbow(&s);
            assert!((r.rainbow_call_on_max - v).abs() < 1e-12);
            assert!((r.rainbow_call_on_min - r.vanilla_call_1).abs() < 1e-12);
            assert!((r.rainbow_put_on_min - v).abs() < 1e-12);
            assert!(r.stulz_rainbow_parity_error < 1e-12);
        }
    }

    #[test]
    fn forward_start_and_global_cliquet_use_relative_prices() {
        let mut c = CliquetOptionSpec {
            spot: 100.,
            rate: 0.,
            div: -0.2,
            vol: 0.,
            reset_times: vec![0., 1., 2.],
            local_floor: 0.,
            local_cap: f64::INFINITY,
            notional: 1.,
            global_cap: 1.,
            global_floor: 0.,
        };
        for s in [100., f64::MAX, 1e-310] {
            c.spot = s;
            let expected = 2. * 0.2f64.exp_m1();
            assert!((AnalyticCliquetEngine::price_mc_global(&c, 4, 7) - expected).abs() < 1e-15);
            assert!((AnalyticCliquetEngine::price(&c, true) - expected).abs() < 1e-15);
        }
        let x = Dual::<1>::variable(1., 0);
        let d = Dual::from_value;
        let v = ForwardStartOptionEngine::price(
            d(100.),
            d(1.),
            x,
            d(0.),
            d(0.),
            d(1000.),
            d(1001.),
            true,
        );
        assert!((v.val - 100. * (1. - (-1f64).exp())).abs() < 1e-13);
        assert!((v.d[0] - 100. * (-1f64).exp()).abs() < 1e-13);
    }

    #[test]
    fn local_returns_pay_on_each_reset_and_discount_only_once() {
        let bl = |sig, rate, count, cap| {
            evaluate_bernard_li_locally_capped_cliquet_convexity(
                &BernardLiLocallyCappedCliquetSpec {
                    periodic_local_cap: cap,
                    asset_volatility: sig,
                    risk_free_rate: rate,
                    reset_period_years: 0.5,
                    number_of_resets: count,
                },
            )
        };
        let unit = bl(0.22, 0.04, 1., 0.065);
        assert!((unit.single_period_capped_value - 2.855531805304057_f64).abs() < 2e-13);
        assert!((unit.multi_period_cliquet_value - 2.79898848714428_f64).abs() < 2e-13);
        let four = bl(0.22, 0.04, 4., 0.065);
        let times = vec![0., 0.5, 1., 1.5, 2.];
        let mut c = CliquetOptionSpec {
            spot: 100.,
            rate: 0.04,
            div: 0.,
            vol: 0.22,
            reset_times: times,
            local_floor: 0.,
            local_cap: 0.065,
            notional: 100.,
            global_cap: 1.,
            global_floor: 0.,
        };
        assert!(
            (four.multi_period_cliquet_value - AnalyticCliquetEngine::price(&c, true)).abs()
                < 2e-13
        );
        let v = |sig| bl(sig, 0.04, 4., 0.065).multi_period_cliquet_value;
        let h = 1e-5;
        let fd = (v(0.22 + h) - v(0.22 - h)) / (2. * h);
        assert!((four.analytical_cliquet_vega - fd).abs() < 1e-7);
        let uncapped = bl(0.22, 0.04, 4., f64::INFINITY);
        assert!(
            (four.local_cap_truncation_discount + four.multi_period_cliquet_value
                - uncapped.multi_period_cliquet_value)
                .abs()
                < 2e-13
        );
        for r in [0., 0.04] {
            c.rate = r;
            c.div = 0.015;
            let wil =
                evaluate_wilmott_cliquet_gamma_sensitivity_pricing(&WilmottCliquetGammaSpec {
                    notional: c.notional,
                    local_period_cap: c.local_cap,
                    forward_atm_volatility: c.vol,
                    forward_skew_slope: 0.,
                    risk_free_rate: r,
                    reset_period_years: 0.5,
                });
            assert!(
                (wil.total_cliquet_value - AnalyticCliquetEngine::price(&c, true)).abs() < 2e-13
            );
            assert_eq!(wil.forward_skew_valuation_impact, 0.);
        }
    }

    #[test]
    fn annual_cliquets_respect_support_and_recover_exact_local_moments() {
        let value = |vol, global| {
            evaluate_wilmott_windcliff_cliquet_forward_skew_valuation(
                &WilmottWindcliffCliquetForwardSkewSpec {
                    notional_amount: 100.,
                    local_floor_f_loc: -0.04,
                    local_cap_c_loc: 0.08,
                    global_floor_f_glob: global,
                    risk_free_rate_r: 0.035,
                    atm_reset_volatility_sigma: vol,
                    upper_cap_skew_slope_beta: 0.,
                    reset_periods_m: 4.,
                },
            )
        };
        let v = value(0.16, 0.06);
        let ordinary = evaluate_wilmott_carr_globally_floored_locally_capped_cliquet(
            &WilmottCarrCliquetSpec {
                notional_n: 100.,
                local_return_floor_f_loc: -0.04,
                local_return_cap_c_loc: 0.08,
                global_cumulative_floor_f_glob: 0.06,
                risk_free_rate_r: 0.035,
                dividend_yield_q: 0.,
                forward_atm_volatility_sigma: 0.16,
                forward_skew_slope_eta: 0.,
                maturity_years_t: 4.,
            },
        );
        assert!((v.single_period_expected_cliquet_return - 0.02086728322334181_f64).abs() < 2e-13);
        assert!(
            (ordinary.total_cliquet_present_value - v.cliquet_forward_skew_fair_value).abs()
                < 2e-12
        );
        assert!(
            (value(0., 0.06).cliquet_forward_skew_fair_value - 12.38651487498392).abs() < 2e-12
        );
        assert!(
            (value(0.2, 0.32).cliquet_forward_skew_fair_value - 32. * (-0.14f64).exp()).abs()
                < 2e-12
        );
    }

    #[test]
    fn jump_cliquet_risk_includes_rare_counts_and_the_no_diffusion_limit() {
        use ql_ad::{Dual2, Jet1};
        type J = Jet1<Jet1<Dual2<1>>>;
        let c = J::from_f64;
        for rate in [0., 1e-22, 1e-12] {
            let lambda = J::variable(Jet1::variable(Dual2::variable(rate, 0)));
            let mut cfg = WindcliffForsythVetzalJumpCliquetConfig {
                notional_principal: c(100.),
                local_floor_rate: c(-1.),
                local_cap_rate: c(f64::INFINITY),
                global_floor_rate: c(0.06),
                diffusive_volatility: c(0.16),
                jump_arrival_intensity: lambda,
                downward_jump_mean: c(0.09),
            };
            let eval = evaluate_windcliff_forsyth_vetzal_jump_diffusion_cliquet;
            let uncapped = eval(&cfg).expected_periodic_capped_return;
            // The risk-neutral uncapped mean is independent of intensity.
            assert!((uncapped.val() - 0.035_f64.exp_m1()).abs() < 1e-14);
            assert!(uncapped.v.v.d1[0].abs() < 1e-14);
            assert!(uncapped.v.v.d2[0][0].abs() < 1e-14);
            cfg.local_floor_rate = c(-0.04);
            cfg.local_cap_rate = c(0.08);
            let capped = eval(&cfg).expected_periodic_capped_return;
            // 75-digit conditional Gaussian call spreads, differentiated at λ=0.
            assert!((capped.v.v.d1[0] + 2.427_229_390_192_512e-6).abs() < 1e-14);
            assert!((capped.v.v.d2[0][0] + 0.000_625_004_851_258_656_5).abs() < 1e-14);
            assert!((capped.dv.v.d2[0][0] - 0.000_635_497_051_029_930_1).abs() < 1e-14);
            assert!((capped.dv.dv.d2[0][0] + 0.000_566_670_200_845_283_1).abs() < 1e-14);
            cfg.diffusive_volatility = c(0.);
            cfg.global_floor_rate = c(0.13);
            let report = eval(&cfg);
            // Only four resets without a jump beat the guarantee.
            let coupon = (c(0.035) - lambda * (-0.09_f64).exp_m1()).exp_m1();
            let exact = (c(0.13) + (-lambda * 4.).exp() * (coupon * 4. - 0.13))
                * (100. * (-0.14_f64).exp());
            let diff = report.jump_diffusion_cliquet_price - exact;
            assert!(diff.v.v.d1[0].abs() < 1e-9);
            assert!(diff.v.v.d2[0][0].abs() < 1e-8);
            assert!(diff.dv.dv.d2[0][0].abs() < 1e-6);
            assert!(report.gaussian_matched_vol_cliquet_price.v.v.d1[0].abs() < 1e-10);
        }
    }

    #[test]
    fn pure_jump_global_floor_preserves_the_no_jump_atom() {
        let intensity = 0.07;
        let no_jump = (0.035 - intensity * (-0.09_f64).exp_m1()).exp_m1();
        let floor = 4. * no_jump - 1e-5;
        let report = evaluate_windcliff_forsyth_vetzal_jump_diffusion_cliquet(
            &WindcliffForsythVetzalJumpCliquetConfig {
                diffusive_volatility: 0.,
                jump_arrival_intensity: intensity,
                global_floor_rate: floor,
                ..Default::default()
            },
        );
        let expected = 100. * (-0.14_f64).exp() * (floor + 1e-5 * (-4. * intensity).exp());
        assert!((report.jump_diffusion_cliquet_price - expected).abs() < 3e-13);
    }

    #[test]
    fn narrow_jump_laws_preserve_the_gaussian_limit_and_rare_count_risk() {
        use ql_ad::Dual2;
        type D = Dual2<1>;
        let c = D::from_f64;
        for rate in [0., 1e-22, 1e-12] {
            let lambda = D::variable(rate, 0);
            let cfg = WindcliffForsythVetzalJumpCliquetConfig {
                notional_principal: c(100.),
                local_floor_rate: c(-0.5),
                local_cap_rate: c(0.5),
                global_floor_rate: c(0.14),
                diffusive_volatility: c(1e-6),
                jump_arrival_intensity: lambda,
                downward_jump_mean: c(0.09),
            };
            let report = evaluate_windcliff_forsyth_vetzal_jump_diffusion_cliquet(&cfg);
            // Each conditional sum is hundreds of standard deviations from
            // the guarantee. Only zero jumps leave it out of the money.
            let no_jump = (c(0.035) - lambda * (-0.09_f64).exp_m1()).exp_m1();
            let scale = 100. * (-0.14_f64).exp();
            let exact = (c(0.14) + (-lambda * 4.).exp() * (no_jump * 4. - 0.14)) * scale;
            let diff = report.jump_diffusion_cliquet_price - exact;
            assert!(diff.val.abs() < 1e-12);
            assert!(diff.d1[0].abs() < 1e-9);
            assert!(diff.d2[0][0].abs() < 1e-8);
            let matched = report.gaussian_matched_vol_cliquet_price;
            assert!((matched.val - 4. * 0.035_f64.exp_m1() * scale).abs() < 1e-12);
            assert!(matched.d1[0].abs() < 1e-10);
        }
    }

    #[test]
    fn narrow_diffusion_is_continuous_into_zero_jump_frequency_or_size() {
        use ql_ad::Dual2;
        type D = Dual2<1>;
        let c = D::from_f64;
        let price = |rate, mu| {
            evaluate_windcliff_forsyth_vetzal_jump_diffusion_cliquet(
                &WindcliffForsythVetzalJumpCliquetConfig {
                    notional_principal: c(100.),
                    local_floor_rate: c(-0.5),
                    local_cap_rate: c(0.5),
                    global_floor_rate: c(0.14),
                    diffusive_volatility: c(0.01),
                    jump_arrival_intensity: D::variable(rate, 0),
                    downward_jump_mean: c(mu),
                },
            )
            .jump_diffusion_cliquet_price
        };
        for rate in [1e-5, 0.07, 0.5] {
            let value = price(rate, 0.);
            assert!((value.val - price(0., 0.).val).abs() < 2e-12);
            assert!(value.d1[0].abs() < 2e-11);
            assert!(value.d2[0][0].abs() < 2e-10);
        }
        let base = price(0., 0.09);
        let shifted = price(1e-12, 0.09);
        assert!((shifted.val - base.val - 1e-12 * base.d1[0]).abs() < 2e-12);
    }

    #[test]
    fn jump_cliquet_matches_compensated_poisson_return_distribution() {
        let mut c = WindcliffForsythVetzalJumpCliquetConfig::default();
        let jd = evaluate_windcliff_forsyth_vetzal_jump_diffusion_cliquet(&c);
        // Independent conditional Gaussian CDF and 65,536-bin FFT convolution.
        let reference = [
            6.555935857076135,
            7.738166838319559,
            9.051639460141395,
            10.13640512244062,
        ];
        assert!((jd.expected_periodic_capped_return - 0.020811651131315403).abs() < 2e-13);
        for (price, expected) in jd.reset_period_cumulative_values.into_iter().zip(reference) {
            assert!((price - expected).abs() < 3e-4, "{price} vs {expected}");
        }
        c.jump_arrival_intensity = 0.;
        let gaussian = evaluate_windcliff_forsyth_vetzal_jump_diffusion_cliquet(&c);
        assert_eq!(gaussian.jump_concavity_valuation_wedge, 0.);
        assert!((gaussian.jump_diffusion_cliquet_price - 10.122380475442023).abs() < 3e-4);
        c.diffusive_volatility = 0.;
        let fixed = evaluate_windcliff_forsyth_vetzal_jump_diffusion_cliquet(&c);
        assert!((fixed.jump_diffusion_cliquet_price - 12.38651487498392).abs() < 2e-12);
        c.local_floor_rate = -1.;
        c.local_cap_rate = f64::INFINITY;
        c.diffusive_volatility = 0.16;
        c.jump_arrival_intensity = 0.45;
        let unlimited = evaluate_windcliff_forsyth_vetzal_jump_diffusion_cliquet(&c);
        assert!((unlimited.expected_periodic_capped_return - 0.035f64.exp_m1()).abs() < 2e-13);
        c.jump_arrival_intensity = 1e16;
        let excessive = evaluate_windcliff_forsyth_vetzal_jump_diffusion_cliquet(&c);
        assert!(excessive.jump_diffusion_cliquet_price.is_nan());
    }

    #[test]
    fn bouzoubaa_quadrature_has_unit_mass_and_no_deterministic_dispersion() {
        let mut cfg = BouzoubaaReverseAndGlobalCliquetSpec {
            notional: 100.,
            rate: 0.03,
            div_yield: 0.,
            reset_times: vec![0.5, 1.],
            forward_vols: vec![0.; 2],
            forward_skews: vec![0.; 2],
            initial_coupon_cmax: 0.,
            local_floor: -0.1,
            local_cap: 0.1,
            global_floor: -0.2,
            global_cap: 0.2,
            is_reverse_cliquet: false,
        };
        let res = price_bouzoubaa_reverse_and_global_cliquet(&cfg);
        assert!((res.total_return_mean - 2. * 0.015f64.exp_m1()).abs() < 1e-14);
        assert_eq!(res.total_return_std, 0.);
        assert_eq!(res.global_floor_cap_optionality, 0.);
        cfg.rate = 0.035;
        cfg.forward_vols = vec![0.16];
        cfg.reset_times = vec![1.];
        cfg.local_floor = -0.04;
        cfg.local_cap = 0.08;
        let res = price_bouzoubaa_reverse_and_global_cliquet(&cfg);
        assert!((res.total_return_mean - 0.02086728322334181).abs() < 2e-12);
        assert_eq!(res.global_floor_cap_optionality, 0.);
    }

    #[test]
    fn forward_reset_heston_cliquet_matches_transform_and_deterministic_limit() {
        use ql_models::{ForwardStartUnits, HestonForwardStart, HestonParams};
        let terms = HestonForwardStart {
            spot: 1.,
            moneyness: 1.,
            reset_time: 1.25,
            expiry_time: 2.25,
            discount_reset: 1.,
            discount_expiry: 1.,
            dividend_discount_reset: 1.,
            dividend_discount_expiry: 1.,
        };
        let price = |sigma| {
            let cfg = KruseNoegelForwardStartCliquetSpec {
                initial_variance_v0: 0.045,
                long_run_variance_theta: 0.04,
                variance_reversion_kappa: 2.2,
                vol_of_var_sigma: sigma,
                forward_reset_date_t1: 1.25,
            };
            evaluate_kruse_noegel_forward_start_heston_cliquet(&cfg)
        };
        for sigma in [0., 1e-8, 0.005, 0.45] {
            let p = HestonParams {
                v0: 0.045,
                kappa: 2.2,
                theta: 0.04,
                sigma_v: sigma,
                rho: 0.,
            };
            let independent = terms
                .price(&p, ForwardStartUnits::Ratio, true, Default::default())
                .unwrap()
                .price;
            let v = price(sigma);
            assert!(
                (v.forward_start_cliquet_price - independent).abs() < 1e-9,
                "{v:?} vs {independent}"
            );
            assert!((v.expected_forward_reset_variance - 0.040319639306033536).abs() < 1e-14);
            assert!(
                (v.forward_variance_dispersion
                    - sigma * sigma * 0.001860926217756621 / 0.45f64.powi(2))
                .abs()
                    < 1e-14
            );
            if sigma == 0. {
                assert_eq!(v.vol_of_vol_convexity_discount, 0.);
            }
        }
        let v = price(0.45);
        assert!((v.vol_of_vol_convexity_discount - 0.012961687659349463).abs() < 1e-10);
        let d = Dual::<1>::from_value;
        let cfg = KruseNoegelForwardStartCliquetSpec {
            initial_variance_v0: d(0.045),
            long_run_variance_theta: d(0.04),
            variance_reversion_kappa: d(2.2),
            vol_of_var_sigma: Dual::variable(0.45, 0),
            forward_reset_date_t1: d(1.25),
        };
        let ad = evaluate_kruse_noegel_forward_start_heston_cliquet(&cfg);
        let h = 1e-5;
        let fd = (price(0.45 + h).forward_start_cliquet_price
            - price(0.45 - h).forward_start_cliquet_price)
            / (2. * h);
        assert!((ad.forward_start_cliquet_price.d[0] - fd).abs() < 1e-8);
    }

    #[test]
    fn napoleon_integrates_the_worst_period_in_both_intensity_conventions() {
        let c = CariboniSchoutensLevyNapoleonSpec {
            guaranteed_napoleon_base_coupon: 0.085,
            diffusive_volatility_sigma: 0.16,
            downward_jump_intensity: 1.4,
            mean_downward_jump_severity: 0.045,
            subperiod_observation_frequency: 12.5,
        };
        let cs = evaluate_cariboni_schoutens_levy_napoleon_cliquet(&c);
        // Independent conditional Gaussian CDF and quadrature of the minimum survival.
        assert!((cs.napoleon_cliquet_price_per_100 - 1.46343762122763_f64).abs() < 2e-10);
        let mut s = SchoutensSymensNapoleonCliquetSpec {
            napoleon_fixed_coupon: 0.10,
            diffusive_subperiod_volatility: 0.18,
            downward_jump_intensity: 0.45,
            mean_downward_jump_size: 0.065,
            subperiod_resets_m: 12.,
            risk_free_rate: 0.038,
        };
        let v = evaluate_schoutens_symens_levy_napoleon_reverse_cliquet(&s);
        assert!((v.gaussian_expected_worst_drawdown - 0.0791014844668387_f64).abs() < 2e-11);
        assert!((v.levy_jump_worst_period_surcharge - 0.03341437127607286_f64).abs() < 2e-11);
        assert!((v.napoleon_coupon_present_value - 1.0889012308609267_f64).abs() < 2e-10);
        s.downward_jump_intensity = 0.;
        let gaussian = evaluate_schoutens_symens_levy_napoleon_reverse_cliquet(&s);
        assert_eq!(gaussian.gaussian_to_levy_model_risk_wedge, 0.);
        s.diffusive_subperiod_volatility = 0.;
        let fixed = evaluate_schoutens_symens_levy_napoleon_reverse_cliquet(&s);
        let expected = 100. * (-0.038f64).exp() * (0.1 + (0.038f64 / 12.).exp_m1());
        assert!((fixed.napoleon_coupon_present_value - expected).abs() < 1e-12);
    }

    #[test]
    fn continuous_average_reports_use_true_signed_carry_and_independent_moments() {
        // Ordered integrals for M1/M2 and the inverse-gamma CDF. Call and delta
        // use the Carr–Schröder transform inverted at 55 decimal digits.
        for (carry, mean, second, rg, tw, delta) in [
            (
                0.,
                1.,
                1.0134677404852837,
                4.458027082656837,
                4.46623349154341,
                0.503093054147252,
            ),
            (
                -0.05,
                0.9754115099857198,
                0.9640806113063288,
                3.3034837688977707,
                3.304185615940226,
                0.409192214834354,
            ),
            (
                -0.04,
                0.9802640211919196,
                0.9737291019798278,
                3.5150336396636206,
                3.517173143496122,
                0.427490786567688,
            ),
            (
                -0.02,
                0.9900663346622349,
                0.993366533776511,
                3.9668805205803457,
                3.972005717092358,
                0.464866725763921,
            ),
        ] {
            let r = 0.03f64;
            let q = r - carry;
            let asian = |spot| {
                evaluate_turnbull_wakeman_edgeworth_arithmetic_asian_option(
                    &TurnbullWakemanArithmeticAsianSpec {
                        spot_price_s0: spot,
                        strike_price_k: 100.,
                        risk_free_rate_r: r,
                        dividend_yield_q: q,
                        volatility_sigma: 0.2,
                        maturity_years_t: 1.,
                    },
                )
            };
            let a = asian(100.);
            let b = evaluate_milevsky_posner_reciprocal_gamma_asian_option(
                &MilevskyPosnerReciprocalGammaAsianSpec {
                    spot_price_s0: 100.,
                    strike_price_k: 100.,
                    risk_free_rate_r: r,
                    dividend_yield_q: q,
                    volatility_sigma: 0.2,
                    maturity_years_t: 1.,
                },
            );
            assert!((a.arithmetic_average_forward_m1 - 100. * mean).abs() < 2e-12);
            assert!(
                (b.first_moment_m1 - 100. * mean).abs() < 2e-12
                    && (b.second_moment_m2 - 1e4 * second).abs() < 3e-10
            );
            assert!(
                (a.turnbull_wakeman_arithmetic_call_value - tw).abs() < 5e-7,
                "{a:?}"
            );
            assert!((b.milevsky_posner_asian_call - rg).abs() < 2e-10, "{b:?}");
            let h = 1e-3;
            let fd = (asian(100. + h).turnbull_wakeman_arithmetic_call_value
                - asian(100. - h).turnbull_wakeman_arithmetic_call_value)
                / (2. * h);
            assert!(
                (delta - a.asian_call_spot_delta).abs() < 6e-8
                    && (fd - a.asian_call_spot_delta).abs() < 1e-8
            );
        }
    }

    #[test]
    fn lookback_reports_retain_observed_extrema_at_zero_and_negative_carry() {
        for (r, q, t, vol) in [
            (0.03, 0.03, 1., 0.2),
            (0.03, 0.08, 1., 0.2),
            (0., 0., 1., 0.),
            (0., 0., 0., 0.2),
        ] {
            let call = OptionType::Call;
            let put = OptionType::Put;
            for m in [80., 100.] {
                let c = evaluate_conze_viswanathan_floating_and_fixed_lookback_extremum_option(
                    &ConzeViswanathanLookbackSpec {
                        spot_price_s0: 100.,
                        observed_running_minimum_s_min: m,
                        risk_free_rate_r: r,
                        dividend_yield_q: q,
                        volatility_sigma: vol,
                        maturity_years_t: t,
                        discrete_monitoring_steps_m: 12.,
                    },
                );
                let continuous = price_floating_lookback_continuous(100., m, r, q, vol, t, call);
                let discrete = price_floating_lookback_discrete(100., m, r, q, vol, t, call, 12);
                assert!((c.continuous_floating_lookback_call_price - continuous).abs() < 1e-12);
                assert!((c.discrete_floating_lookback_call_price - discrete).abs() < 1e-12);
                if vol > 0. {
                    let l = evaluate_linetsky_spectral_eigenfunction_lookback_option(
                        &LinetskySpectralLookbackSpec {
                            spot: 100.,
                            realized_minimum: m,
                            risk_free_rate: r,
                            dividend_yield: q,
                            volatility: vol,
                            maturity: t,
                        },
                    );
                    assert!((l.spectral_lookback_call_price - continuous).abs() < 1e-12);
                }
            }
            let p = evaluate_kou_petrella_euler_laplace_lookback_extrema(
                &KouPetrellaEulerLaplaceLookbackSpec {
                    spot_price_s0: 100.,
                    realized_running_maximum_m0: 120.,
                    risk_free_rate_r: r,
                    diffusive_volatility_sigma: vol,
                    jump_variance_contribution_nu_j: 0.,
                    discrete_monitoring_count_m: 12.,
                    maturity_years_t: t,
                },
            );
            assert!(
                (p.continuous_floating_lookback_put_price
                    - price_floating_lookback_continuous(100., 120., r, 0., vol, t, put))
                .abs()
                    < 1e-12
            );
            assert!(
                (p.kou_petrella_discrete_lookback_put_price
                    - price_floating_lookback_discrete(100., 120., r, 0., vol, t, put, 12))
                .abs()
                    < 1e-12
            );
        }
    }

    #[test]
    fn cliquet_and_mountain_sensitivities_track_independent_bumps() {
        fn values<T: Real>(x: T) -> [T; 5] {
            let d = T::from_f64;
            let jd = evaluate_windcliff_forsyth_vetzal_jump_diffusion_cliquet(
                &WindcliffForsythVetzalJumpCliquetConfig {
                    notional_principal: d(100.),
                    local_floor_rate: d(-0.038),
                    local_cap_rate: d(0.078),
                    global_floor_rate: d(0.058),
                    diffusive_volatility: x,
                    jump_arrival_intensity: d(0.42),
                    downward_jump_mean: d(0.088),
                },
            );
            let cs = evaluate_cariboni_schoutens_levy_napoleon_cliquet(
                &CariboniSchoutensLevyNapoleonSpec {
                    guaranteed_napoleon_base_coupon: d(0.085),
                    diffusive_volatility_sigma: d(0.16),
                    downward_jump_intensity: d(1.4),
                    mean_downward_jump_severity: d(0.045),
                    subperiod_observation_frequency: d(12.) + x,
                },
            );
            let bl = evaluate_bernard_li_locally_capped_cliquet_convexity(
                &BernardLiLocallyCappedCliquetSpec {
                    periodic_local_cap: d(0.065),
                    asset_volatility: d(0.22),
                    risk_free_rate: d(0.),
                    reset_period_years: d(0.5),
                    number_of_resets: d(6.) + x,
                },
            );
            let b =
                price_bouzoubaa_reverse_and_global_cliquet(&BouzoubaaReverseAndGlobalCliquetSpec {
                    notional: d(100.),
                    rate: d(0.03),
                    div_yield: d(0.),
                    reset_times: vec![0.5, 1.],
                    forward_vols: vec![d(0.2); 2],
                    forward_skews: vec![x; 2],
                    initial_coupon_cmax: d(0.),
                    local_floor: d(-0.1),
                    local_cap: d(0.1),
                    global_floor: d(-0.2),
                    global_cap: d(0.2),
                    is_reverse_cliquet: false,
                });
            let h = price_himalaya_option_mc_ad(
                &HimalayaOptionSpec {
                    spots: vec![d(100.); 3],
                    vols: vec![x, d(0.21), d(0.17)],
                    div_yields: vec![d(0.01); 3],
                    correlation: d(0.33),
                    rate: d(0.03),
                    observation_times: vec![0.5, 1., 1.5],
                    strike: d(-0.3),
                    notional: d(1.),
                    temperature: 0.1,
                },
                17,
                41,
            );
            [
                jd.jump_diffusion_cliquet_price,
                cs.napoleon_cliquet_price_per_100,
                bl.multi_period_cliquet_value,
                b.npv,
                h,
            ]
        }
        let x = 0.16;
        let step = 1e-5;
        let ad = values(Dual::<1>::variable(x, 0));
        let up = values(x + step);
        let down = values(x - step);
        for i in 0..ad.len() {
            let fd = (up[i] - down[i]) / (2. * step);
            assert!(
                (ad[i].d[0] - fd).abs() < 2e-6,
                "{i}: {} vs {fd}",
                ad[i].d[0]
            );
        }
    }
}

#[test]
fn continuous_average_report_high_vol_matches_geman_yor_and_spot_risk() {
    use ql_ad::Dual;
    use ql_exotics::{
        TurnbullWakemanArithmeticAsianSpec,
        evaluate_turnbull_wakeman_edgeworth_arithmetic_asian_option,
    };
    let c = Dual::<1>::from_value;
    let v = evaluate_turnbull_wakeman_edgeworth_arithmetic_asian_option(
        &TurnbullWakemanArithmeticAsianSpec {
            spot_price_s0: Dual::variable(100., 0),
            strike_price_k: c(100.),
            risk_free_rate_r: c(0.),
            dividend_yield_q: c(0.),
            volatility_sigma: c(1.5),
            maturity_years_t: c(1.),
        },
    );
    // Carr and Schröder (arXiv math/0102080, p. 7), de Hoog inversion.
    let price = v.turnbull_wakeman_arithmetic_call_value;
    assert!((price.val - 32.833_105_831_265_26).abs() < 5e-6);
    assert!((v.asian_call_spot_delta.val - 0.633_414_857_473_518_1).abs() < 5e-7);
    assert!((price.d[0] - v.asian_call_spot_delta.val).abs() < 1e-10);
    assert!(price.val >= v.kemna_vorst_geometric_call_value.val && price.val <= 100.);
}

mod discrete_asian_reports {
    use ql_ad::{Dual2, Real, TapeScope, TapeVar};
    use ql_exotics::{
        BroadieYamamotoFastGaussDiscreteAsianSpec as Fixed,
        FusaiMeucciErlangCanadizedAsianSpec as Randomized,
        evaluate_broadie_yamamoto_fast_gauss_discrete_asian_option as fixed,
        evaluate_fusai_meucci_erlang_canadized_asian_option as randomized,
    };

    #[test]
    fn discrete_arithmetic_asian_prices_and_vega_follow_the_clock_unit() {
        use ql_exotics::{
            CurranRogersShiArithmeticAsianSpec, price_curran_rogers_shi_arithmetic_asian,
            price_turnbull_wakeman_arithmetic_asian,
        };
        use ql_instruments::OptionType::Call;
        for t in [1., 1e-310_f64, 1e305] {
            let vol = 0.2 / t.sqrt();
            let s = CurranRogersShiArithmeticAsianSpec {
                spot: 100.,
                strike: 100.,
                risk_free_rate: 0.,
                dividend_yield: 0.,
                vol,
                fixing_times: vec![0.5 * t, t],
            };
            let a = price_curran_rogers_shi_arithmetic_asian(&s);
            assert!((a.curran_full_conditioned_price - 6.300_732_834_923_454).abs() < 1e-11);
            assert!((a.vega / t.sqrt() - 31.417_689_893_612_68).abs() < 1e-10);
            let p = price_turnbull_wakeman_arithmetic_asian(
                100.,
                100.,
                0.,
                0.,
                vol,
                &s.fixing_times,
                t,
                0,
                0.,
                Call,
            );
            assert!((p - 6.305_996_825_637_82).abs() < 1e-11);
        }
    }

    #[test]
    fn arithmetic_call_observes_carry_each_fixing_and_respects_the_price_unit() {
        let terms = Fixed {
            spot_price_s0: 100.,
            strike_price_k: 100.,
            risk_free_rate_r: 0.5,
            dividend_yield_q: 0.1,
            volatility_sigma: 0.,
            maturity_years_t: 2.,
            discrete_fixings_m: 2.,
        };
        let fv = 50. * (0.4_f64.exp() + 0.8_f64.exp());
        let v = fixed(&terms);
        assert!((v.discrete_average_forward_mean - fv).abs() < 1e-12);
        assert!((v.fast_gauss_discrete_asian_call - (fv - 100.) * (-1_f64).exp()).abs() < 1e-12);
        assert_eq!(v.fgt_hermite_kernel_curvature_adjustment, 0.);
        for unit in [1., 1e-140, 1e140] {
            let at_money = Fixed {
                spot_price_s0: 100. * unit,
                strike_price_k: 100. * unit,
                risk_free_rate_r: 0.,
                dividend_yield_q: 0.,
                volatility_sigma: 0.2,
                maturity_years_t: 1.,
                ..terms
            };
            let v = fixed(&at_money);
            let pv = v.fast_gauss_discrete_asian_call / unit;
            // Direct one-dimensional conditional Black integration.
            assert!((pv - 6.300_733_879_877_731).abs() < 2e-6);
            let lower = pv - v.fgt_hermite_kernel_curvature_adjustment / unit;
            assert!((lower - 6.299_726_214_004_913).abs() < 1e-11);
            let expired = fixed(&Fixed {
                maturity_years_t: 0.,
                ..at_money
            });
            assert_eq!(expired.fast_gauss_discrete_asian_call, 0.);
        }
    }

    fn terms<T: Real>(spot: T) -> Randomized<T> {
        let c = T::from_f64;
        Randomized {
            spot_price_s0: spot,
            strike_price_k: c(98.),
            risk_free_rate_r: c(0.045),
            volatility_sigma: c(0.25),
            maturity_years_t: c(1.),
            monitoring_dates_n: c(12.),
            erlang_stages_m: c(8.),
        }
    }

    #[test]
    fn randomized_asian_matches_exponential_vanilla_and_discounted_fixings() {
        let v = randomized(&Randomized {
            strike_price_k: 100.,
            monitoring_dates_n: 1.,
            erlang_stages_m: 1.,
            risk_free_rate_r: 0.,
            ..terms(100.)
        });
        // For exponential maturity, integrate 2 Phi(sigma sqrt(t)/2) - 1.
        let exact = 100. * 0.25 / (8_f64 + 0.25 * 0.25).sqrt();
        assert!(
            (v.erlang_canadized_asian_call_price - exact).abs() < 1e-10,
            "{v:?}"
        );
        let v = randomized(&Randomized {
            strike_price_k: 0.,
            monitoring_dates_n: 2.,
            erlang_stages_m: 4.,
            risk_free_rate_r: 0.12,
            ..terms(100.)
        });
        let exact = 50. * (1. + (1_f64 + 0.06 / 4.).powi(-4));
        assert!(
            (v.erlang_canadized_asian_call_price - exact).abs() < 1e-10,
            "{v:?}"
        );
        let expected = 0.25 * 0.25 * 0.625 + ((0.12_f64 - 0.25 * 0.25 / 2.) * 0.75).powi(2) / 4.;
        assert!((v.erlang_effective_asian_variance - expected).abs() < 1e-15);
        for (sigma, t) in [(0., 1.), (0.2, 0.)] {
            let v = randomized(&Randomized {
                strike_price_k: 100.,
                risk_free_rate_r: 0.,
                volatility_sigma: sigma,
                maturity_years_t: t,
                ..terms(100.)
            });
            assert_eq!(v.erlang_canadized_asian_call_price, 0.);
            assert_eq!(v.discrete_erlang_convexity_wedge, 0.);
        }
        let fractional = randomized(&Randomized {
            erlang_stages_m: 1.5,
            ..terms(100.)
        });
        assert!(fractional.erlang_canadized_asian_call_price.is_nan());
    }

    #[test]
    fn zero_vol_erlang_call_keeps_exercise_boundary_gamma_and_atm_right_vega() {
        type D = Dual2<1>;
        let c = D::from_value;
        let base = Randomized {
            spot_price_s0: D::variable(100., 0),
            strike_price_k: c(120.),
            risk_free_rate_r: c(0.2),
            volatility_sigma: c(0.),
            monitoring_dates_n: c(2.),
            erlang_stages_m: c(1.),
            ..terms(c(100.))
        };
        // At the critical tau, z = exp(r tau / 2) solves z² + z = 2K/S.
        let z = ((1_f64 + 8. * 1.2).sqrt() - 1.) * 0.5;
        let tau = 10. * z.ln();
        let delta = 0.5 * ((-1.1 * tau).exp() / 1.1 + (-tau).exp());
        let gamma = 0.5 * ((-1.1 * tau).exp() + (-tau).exp()) * 4. * 120.
            / (0.2 * 10000. * z * (2. * z + 1.));
        let v = randomized(&base).erlang_canadized_asian_call_price;
        assert!((v.val - (100. * delta - 100. * (-1.2 * tau).exp())).abs() < 1e-11);
        assert!((v.d1[0] - delta).abs() < 1e-10);
        assert!((v.d2[0][0] - gamma).abs() < 1e-10);
        let atm = randomized(&Randomized {
            spot_price_s0: c(100.),
            strike_price_k: c(100.),
            volatility_sigma: D::variable(0., 0),
            risk_free_rate_r: c(0.),
            ..base
        })
        .erlang_canadized_asian_call_price;
        assert!((atm.d1[0] - 100. * (0.625_f64 / 8.).sqrt()).abs() < 1e-11);
    }

    #[test]
    fn erlang_curran_lower_bound_matches_independent_quadrature_and_taped_delta() {
        // Integrate over u = 8 tau with density u^7 exp(-u)/7!, computing
        // all 144 Brownian covariances and the conditional normal tails.
        let v = randomized(&terms(Dual2::<1>::variable(100., 0))).erlang_canadized_asian_call_price;
        assert!((v.val - 8.143_780_065_663_943).abs() < 2e-10, "{v:?}");
        assert!((v.d1[0] - 0.627_146_196_038_097_5).abs() < 1e-8, "{v:?}");
        assert!((v.d2[0][0] - 0.025_184_015).abs() < 2e-7, "{v:?}");
        let high = randomized(&Randomized {
            erlang_stages_m: 1e10,
            ..terms(100.)
        });
        assert!(
            (high.erlang_canadized_asian_call_price - 8.246_033_238_270_876).abs() < 1e-8,
            "{high:?}"
        );
        TapeScope::start_recording();
        let spot: TapeVar = TapeScope::with_active(|t| t.input(100.));
        let pv = randomized(&terms(spot)).erlang_canadized_asian_call_price;
        let delta = TapeScope::gradient_from(pv).gradient(spot);
        let len = TapeScope::with_active(|t| t.len());
        TapeScope::stop_recording();
        assert!((v.d1[0] - delta).abs() < 1e-11);
        assert!(len < 500, "recorded {len} nodes");
    }

    #[test]
    fn erlang_canadized_active_zero_maturity_preserves_closed_form_theta_and_curvature() {
        type D = Dual2<1>;
        let c = D::from_value;
        let t0 = D::variable(0.0, 0);

        // ITM with positive vol and rate: closed-form forward payoff, exact d/dt and d2/dt2.
        let report = randomized(&Randomized {
            spot_price_s0: c(110.0),
            strike_price_k: c(100.0),
            risk_free_rate_r: c(0.06),
            volatility_sigma: c(0.25),
            maturity_years_t: t0,
            monitoring_dates_n: c(4.0),
            erlang_stages_m: c(8.0),
        });
        let itm = report.erlang_canadized_asian_call_price;
        assert!((itm.val - 10.0).abs() < 1e-14);
        assert!((itm.d1[0] - 3.525).abs() < 1e-13, "{itm:?}");
        assert!((itm.d2[0][0] + 0.307_546_875).abs() < 1e-13, "{itm:?}");
        // The fixed-horizon leg discounts its fixings over uniform lags.
        let wedge = report.discrete_erlang_convexity_wedge;
        assert_eq!(wedge.val, 0.);
        assert!((wedge.d1[0] - 0.825).abs() < 1e-13);
        assert!((wedge.d2[0][0] + 0.079_546_875).abs() < 1e-13);

        // OTM with positive rate: flat to all orders at t = 0+ (no x / 0 NaN).
        let otm = randomized(&Randomized {
            spot_price_s0: c(90.0),
            strike_price_k: c(100.0),
            risk_free_rate_r: c(0.06),
            volatility_sigma: c(0.25),
            maturity_years_t: t0,
            monitoring_dates_n: c(4.0),
            erlang_stages_m: c(8.0),
        })
        .erlang_canadized_asian_call_price;
        assert_eq!(otm.val, 0.0);
        assert_eq!(otm.d1[0], 0.0);
        assert_eq!(otm.d2[0][0], 0.0);

        // ATM with zero vol and positive rate: exact closed-form right theta and curvature.
        let atm_det = randomized(&Randomized {
            spot_price_s0: c(100.0),
            strike_price_k: c(100.0),
            risk_free_rate_r: c(0.06),
            volatility_sigma: c(0.0),
            maturity_years_t: t0,
            monitoring_dates_n: c(4.0),
            erlang_stages_m: c(8.0),
        })
        .erlang_canadized_asian_call_price;
        assert_eq!(atm_det.val, 0.0);
        assert!((atm_det.d1[0] - 3.75).abs() < 1e-13, "{atm_det:?}");
        assert!(
            (atm_det.d2[0][0] + 0.316_406_25).abs() < 1e-13,
            "{atm_det:?}"
        );
    }

    #[test]
    fn expired_erlang_call_keeps_the_intrinsic_tie_on_both_tapes() {
        fn price<T: Real>(spot: T) -> T {
            randomized(&Randomized {
                strike_price_k: T::from_f64(100.),
                risk_free_rate_r: T::zero(),
                volatility_sigma: T::zero(),
                maturity_years_t: T::zero(),
                ..terms(spot)
            })
            .erlang_canadized_asian_call_price
        }
        let direct = price(Dual2::<1>::variable(100., 0));
        let guard = TapeScope::guard_with_hessian();
        let spot = TapeScope::with_active(|t| t.input(100.));
        let value = price(spot);
        let tape = guard.stop().unwrap();
        let (_, delta, _) = tape.value_grad_and_hessian(&value, &[spot]);
        assert_eq!(direct.d1, [1.]);
        assert_eq!(delta[0], direct.d1[0]);
    }
}

mod continuous_asian_reports {
    use ql_ad::{Dual, Real, TapeScope};
    use ql_exotics::{
        GemanYorBesselLaplaceAsianSpec, LinetskyWhittakerSpectralAsianSpec,
        VecerUnifiedAsianPdeConfig, evaluate_geman_yor_bessel_laplace_asian_option,
        evaluate_linetsky_whittaker_spectral_asian_option,
        evaluate_vecer_tradable_account_asian_option,
    };

    fn vecer<T: Real>(s: T, k: T, r: T, v: T, t: T) -> ql_exotics::VecerUnifiedAsianPdeReport<T> {
        evaluate_vecer_tradable_account_asian_option(&VecerUnifiedAsianPdeConfig {
            spot_price: s,
            fixed_strike: k,
            risk_free_rate: r,
            volatility: v,
            maturity_years: t,
        })
    }

    fn bessel_reports<T: Real>(
        [s, k, r, q, v, t]: [T; 6],
    ) -> (
        ql_exotics::GemanYorBesselLaplaceAsianAnalytics<T>,
        ql_exotics::LinetskyWhittakerSpectralAsianAnalytics<T>,
    ) {
        let g = evaluate_geman_yor_bessel_laplace_asian_option(&GemanYorBesselLaplaceAsianSpec {
            spot_price_s0: s,
            strike_price_k: k,
            risk_free_rate_r: r,
            dividend_yield_q: q,
            volatility_sigma: v,
            maturity_years_t: t,
        });
        let l = evaluate_linetsky_whittaker_spectral_asian_option(
            &LinetskyWhittakerSpectralAsianSpec {
                spot_price_s0: s,
                strike_price_k: k,
                risk_free_rate_r: r,
                dividend_yield_q: q,
                volatility_sigma: v,
                maturity_years_t: t,
            },
        );
        (g, l)
    }

    fn bessel<T: Real>(args: [T; 6]) -> (T, T) {
        let (g, l) = bessel_reports(args);
        assert_eq!(
            l.dimensionless_bessel_time_tau.val(),
            g.bessel_normalized_maturity_h.val()
        );
        assert_eq!(l.bessel_drift_index_nu.val(), g.bessel_drift_index_nu.val());
        (
            g.geman_yor_asian_call_price,
            l.linetsky_spectral_asian_call_price,
        )
    }

    #[test]
    fn published_vecer_calls_and_negative_carry_controls() {
        // QuantLib test-suite/asianoptions.cpp, testVecerEngine.
        for (s, r, v, t, reference) in [
            (1.9, 0.05, 0.5, 1., 0.193174),
            (2., 0.05, 0.5, 1., 0.246416),
            (2.1, 0.05, 0.5, 1., 0.306220),
            (2., 0.02, 0.1, 1., 0.055986),
            (2., 0.18, 0.3, 1., 0.218388),
            (2., 0.0125, 0.25, 2., 0.172269),
            (2., 0.05, 0.5, 2., 0.350095),
        ] {
            let value = vecer(s, 2., r, v, t).vecer_pde_asian_call_price;
            assert!((value - reference).abs() < 2e-6, "{value} vs {reference}");
            let (g, l) = bessel([s, 2., r, 0., v, t]);
            assert_eq!(value, g);
            assert_eq!(value, l);
        }
        let at_money = vecer(100., 100., 0., 0.2, 1.);
        assert_eq!(at_money.initial_stock_trading_weight_q0, 1.);
        assert_eq!(at_money.initial_self_financing_state_z0, 0.);
        // At zero carry z0=0, the variance is w times integral_0^1 exp(w t) t² dt.
        let w = 0.04_f64;
        let mut term = 1.;
        let mut integral = 0.;
        for k in 0..15 {
            integral += term / (k + 3) as f64;
            term *= w / (k + 1) as f64;
        }
        assert!((at_money.effective_terminal_state_variance - w * integral).abs() < 1e-14);
        assert!((at_money.vecer_pde_asian_call_price - 4.60225055).abs() < 4e-6);
        for (q, reference) in [(0.08, 3.30418562), (0.03, 4.60225055 * (-0.03f64).exp())] {
            let (g, l) = bessel([100., 100., 0.03, q, 0.2, 1.]);
            assert!((g - reference).abs() < 5e-6 && (l - reference).abs() < 5e-6);
        }
    }

    #[test]
    fn continuous_asian_reports_recover_expiry_and_small_noise() {
        let v = vecer(100., 90., 0., 0., 0.);
        assert_eq!(v.vecer_pde_asian_call_price, 10.);
        let (g, l) = bessel([100., 90., 0.03, 0.08, 0., 1.]);
        let expected = (100. * (-0.05f64).exp_m1() / (-0.05) - 90.) * (-0.03f64).exp();
        assert!((g - expected).abs() < 1e-12 && (l - expected).abs() < 1e-12);
        let tiny = vecer(100., 100., 0., 1e-12, 1.);
        let asymptotic = 100e-12 / (6. * std::f64::consts::PI).sqrt();
        assert!((tiny.vecer_pde_asian_call_price / asymptotic - 1.).abs() < 1e-6);
        let slope = 100. * (-0.03f64).exp() / (6. * std::f64::consts::PI).sqrt();
        for sigma in [1e-20, 1e-310] {
            let (g, l) = bessel([100., 100., 0.03, 0.03, sigma, 1.]);
            assert!((g / (slope * sigma) - 1.).abs() < 1e-6, "{g}");
            assert_eq!(l, g);
        }
        let mut args = [100., 100., 0.03, 0.03, 0., 1.].map(Dual::<1>::from_value);
        args[4] = Dual::variable(0., 0);
        let (g, l) = bessel(args);
        assert_eq!(g.val, 0.);
        assert!((g.d[0] - slope).abs() < 1e-13);
        assert_eq!(l.into_parts(), g.into_parts());
        let report = evaluate_linetsky_whittaker_spectral_asian_option(
            &LinetskyWhittakerSpectralAsianSpec {
                spot_price_s0: 100.,
                strike_price_k: 100.,
                risk_free_rate_r: 1e-170,
                dividend_yield_q: 0.,
                volatility_sigma: 1e-170,
                maturity_years_t: 1.,
            },
        );
        assert_eq!(report.bessel_drift_index_nu, 2e170);
        assert_eq!(report.leading_spectral_eigenmode_damping, (-0.5_f64).exp());
    }

    #[test]
    fn normalized_rollback_matches_unscaled_dividend_pde() {
        use ql_mc::ql_pde::{AsianStrikeType, VecerAsianSpec, price_vecer_asian};
        for (rate, div, sigma, strike) in [(0.055, 0.015, 0.24, 98.), (0.03, 0.08, 0.2, 100.)] {
            let unscaled = price_vecer_asian(&VecerAsianSpec {
                rate,
                div,
                sigma,
                strike_type: AsianStrikeType::AveragePrice { strike },
                nz: 801,
                nt: 400,
                ..Default::default()
            })
            .unwrap();
            let scaled = bessel([100., strike, rate, div, sigma, 1.]).0;
            assert!((scaled - unscaled.price).abs() < 1e-4);
        }
    }

    #[test]
    fn wide_asian_resolves_the_inverse_gamma_limit_and_far_strike() {
        // Dufresne (Matsumoto–Yor, Thm 6.2). For zero carry the normalized
        // infinite-horizon integral is c/Exp(1), c=2/v². C/S approaches
        // exp(-c)-c E1(c) from above with error <= sqrt(pi c) exp(-v²/8).
        let v = 16.;
        let c = 2. / (v * v);
        let limit = 95.87600330517965;
        let mut args = [100., 100., 0., 0., v, 1.].map(Dual::<1>::from_value);
        args[4] = Dual::variable(v, 0);
        let value = vecer(args[0], args[1], args[2], args[4], args[5]);
        let price = value.vecer_pde_asian_call_price;
        assert!((price.val - limit).abs() < 2e-6, "{price:?}");
        let vega = 2. * (100. * (-c).exp() - limit) / v;
        assert!((price.d[0] - vega).abs() < 2e-6);
        let w = v * v;
        let variance = (w.exp() * (w * w - 2. * w + 2.) - 2.) / (w * w);
        assert!((value.effective_terminal_state_variance.val / variance - 1.).abs() < 1e-12);
        // Independent finer rollback in log strike.
        let far = vecer(100., 1e6, 0., 2.5, 1.).vecer_pde_asian_call_price;
        assert!((far - 0.0037975881).abs() < 2e-8, "{far}");
        // A >= G implies P_A <= P_G. Here P_G < 1.6e-15, below half
        // the spacing of f64 at the call's intrinsic value.
        let deep = vecer(100., 1., 0., 1., 1.).vecer_pde_asian_call_price;
        assert_eq!(deep, 99.);
    }

    #[test]
    fn asian_vega_tracks_repricing_through_mesh_changes() {
        for (k, v) in [
            (91., 0.2),
            (70., 0.5),
            (140., 0.2),
            (100., 1.1),
            (100., 1.8),
            (100., 2.1),
        ] {
            let [s, k, r, v, t] = [100., k, 0., v, 1.].map(Dual::<1>::from_value);
            let report = vecer(s, k, r, Dual::variable(v.val, 0), t);
            let pv = |sigma| vecer(100., k.val, 0., sigma, 1.).vecer_pde_asian_call_price;
            let fd = (pv(v.val + 1e-4) - pv(v.val - 1e-4)) / 2e-4;
            assert!((report.vecer_pde_asian_call_price.d[0] - fd).abs() < 2e-6);
        }
    }

    #[test]
    fn continuous_average_risks_match_repricing_and_preserve_tape() {
        let args = [100., 98., 0.055, 0.015, 0.24, 1.];
        let (g, l) = bessel_reports(std::array::from_fn(|i| Dual::<6>::variable(args[i], i)));
        assert_eq!(
            l.dimensionless_bessel_time_tau.into_parts(),
            g.bessel_normalized_maturity_h.into_parts()
        );
        assert_eq!(
            l.bessel_drift_index_nu.into_parts(),
            g.bessel_drift_index_nu.into_parts()
        );
        let ad = g.geman_yor_asian_call_price;
        assert_eq!(
            ad.into_parts(),
            l.linetsky_spectral_asian_call_price.into_parts()
        );
        assert!((ad.val - 7.35529025).abs() < 5e-6);
        for (i, &derivative) in ad.d.iter().enumerate() {
            let mut up = args;
            let mut down = args;
            let h = 1e-5 * args[i].abs().max(1.);
            up[i] += h;
            down[i] -= h;
            let fd = (bessel(up).0 - bessel(down).0) / (2. * h);
            assert!(
                (fd - derivative).abs() < 2e-6 * fd.abs().max(1.),
                "lane {i} {fd} vs {derivative}"
            );
        }
        let _guard = TapeScope::guard();
        let vars = args.map(|x| TapeScope::with_active(|t| t.input(x)));
        let before = TapeScope::with_active(|t| t.len());
        let price = bessel(vars).0;
        // The PDE solve is a local jet, independent of the number of grid nodes.
        assert!(TapeScope::with_active(|t| t.len()) - before < 256);
        let adj = TapeScope::gradient_from(price);
        for (i, &v) in vars.iter().enumerate() {
            assert!((adj.gradient(v) - ad.d[i]).abs() < 1e-9);
        }
        use ql_mc::ql_pde::{PdeError, price_vecer_continuous_call};
        let [s, k, r, q, v, t] = vars;
        let negative = TapeScope::with_active(|t| t.input(-900.));
        let before = TapeScope::with_active(|t| t.len());
        assert!(matches!(
            price_vecer_continuous_call(s, k, r, q, negative, t),
            Err(PdeError::InvalidParameters(_))
        ));
        assert!(matches!(
            price_vecer_continuous_call(s, k, r, negative, v, t),
            Err(PdeError::SolverFailed(_))
        ));
        assert_eq!(TapeScope::with_active(|t| t.len()), before);
    }
}
mod barrier_replication {
    use ql_ad::{Dual2, Real, TapeScope};
    use ql_exotics::*;

    #[test]
    fn negative_carry_and_an_existing_maximum_keep_the_real_strike_and_extrema() {
        let cv = evaluate_conze_viswanathan_fixed_strike_lookback_excursion(
            &ConzeViswanathanFixedStrikeLookbackSpec {
                spot_price_s0: 100.,
                fixed_strike_k: 95.,
                risk_free_rate_r: 0.02,
                dividend_yield_q: 0.2,
                volatility_sigma: 0.2,
                maturity_years_t: 1.,
            },
        );
        // Integrate the upper and lower first-passage probabilities over levels.
        assert!((cv.standard_european_call_value - 2.734_972_596_802_631_3).abs() < 2e-12);
        assert!((cv.fixed_strike_lookback_call_value - 13.930_795_803_708_364).abs() < 2e-12);
        assert!((cv.reflection_scale_exponent_lambda + 9.).abs() < 1e-14);
        let x = evaluate_he_keirstead_rebholz_double_lookback_barrier(
            &HeKeirsteadRebholzLookbackSpec {
                spot_price: 100.,
                current_running_max: 220.,
                current_running_min: 90.,
                volatility: 0.2,
                risk_free_rate: 0.02,
                dividend_yield: 0.2,
                maturity_years: 1.,
            },
        );
        assert!((x.expected_discounted_maximum - 215.643_716_467_037_96).abs() < 2e-12);
        assert!((x.expected_discounted_minimum - 74.061_232_338_370_76).abs() < 2e-12);
        assert!((x.double_lookback_range_price - 141.582_484_128_667_2).abs() < 2e-12);
        assert!((x.corridor_survival_probability - 0.629_831_682_860_395_7).abs() < 2e-13);
    }

    #[test]
    fn images_and_band_averages_handle_strikes_below_the_wall() {
        // Integrate the terminal lognormal against the conditional bridge survival.
        let x = evaluate_rubinstein_reiner_down_and_out_call_with_rebate(
            &RubinsteinReinerDownAndOutCallRebateSpec {
                spot_price_s0: 100.,
                strike_price_k: 85.,
                lower_barrier_h: 89.,
                cash_rebate_at_hit_r_rebate: 7.,
                risk_free_rate_r: 0.02,
                dividend_yield_q: 0.04,
                volatility_sigma: 0.2,
                maturity_years_t: 1.,
            },
        );
        assert!((x.pure_down_and_out_call_no_rebate - 11.005_183_358_899_005).abs() < 2e-12);
        assert!((x.first_passage_hit_rebate_pv_f - 4.342_480_089_479_239).abs() < 2e-12);
        let y = evaluate_hart_ross_haug_soft_proportional_band_barrier_option(
            &HartRossSoftBarrierSpec {
                spot_price_s0: 100.,
                strike_price_k: 85.,
                lower_soft_barrier_l: 89.,
                upper_soft_barrier_u: 94.5,
                risk_free_rate_r: 0.02,
                dividend_yield_q: 0.04,
                volatility_sigma: 0.2,
                maturity_years_t: 1.,
            },
        );
        assert!((y.soft_down_and_out_call_price - 8.827_497_123_524_491).abs() < 3e-11);
        let b = evaluate_buchen_image_operator_barrier_option(&BuchenImageOperatorBarrierSpec {
            spot_price: 100.,
            lower_barrier: 89.,
            strike_price: 85.,
            risk_free_rate: 0.02,
            volatility: 0.2,
        });
        assert!((b.down_and_out_call_value - 13.857_839_349_304_223).abs() < 2e-12);
        let z =
            evaluate_buchen_konstandatos_method_of_images_barrier(&BuchenKonstandatosImagesSpec {
                spot_price: 100.,
                lower_barrier: 85.,
                upper_barrier: 120.,
                strike_price: 108.,
                risk_free_rate: 0.04,
                volatility: 0.2,
                maturity_years: 0.75,
            });
        assert!((z.double_knockout_call_price - 0.320_576_038_214_286_65).abs() < 2e-12);
    }

    #[test]
    fn the_reflected_put_is_static_and_exact_at_zero_carry_and_skew() {
        let s = CarrEllisGuptaStaticHedgeConfig {
            spot: 100.,
            strike: 105.,
            lower_barrier: 85.,
            volatility: 0.2,
            risk_free_rate: 0.,
            smile_skew_parameter: 0.,
        };
        let z = evaluate_carr_ellis_gupta_static_barrier_hedge(&s);
        assert_eq!(z.static_put_hedge_weight, 105. / 85.);
        assert!(z.carry_skew_boundary_leakage.abs() < 3e-13);
        for (price, multiple) in z
            .spot_ladder_doc_prices
            .into_iter()
            .zip([1.04, 1.12, 1.2, 1.3])
        {
            let p = evaluate_carr_chou_put_call_symmetry_barrier_replication(
                &CarrChouPutCallSymmetryBarrierReplicationSpec {
                    spot_price_s0: s.lower_barrier * multiple,
                    strike_price_k: s.strike,
                    down_and_out_barrier_h: s.lower_barrier,
                    risk_free_rate_r: 0.,
                    dividend_yield_q: 0.,
                    volatility_sigma: s.volatility,
                    maturity_years_t: 1.,
                },
            );
            assert!((p.static_replicated_down_and_out_call - price).abs() < 3e-12);
        }
    }

    #[test]
    fn external_asset_correlation_uses_the_whole_joint_density() {
        let s = KwokWuYuExternalBarrierSpec {
            payoff_spot: 100.,
            payoff_strike: 108.,
            barrier_asset_spot: 100.,
            external_lower_barrier: 85.,
            payoff_volatility: 0.2,
            barrier_asset_volatility: 0.2,
            cross_asset_correlation: -0.91,
            risk_free_rate: 0.04,
            payoff_dividend_yield: 0.04,
            barrier_dividend_yield: 0.04,
            maturity: 0.75,
        };
        // Conditional Black call, integrated over the barrier process's killed normal.
        let a = evaluate_kwok_wu_yu_external_barrier_option(&s);
        assert!((a.external_down_and_out_call_price - 0.268_970_434_897_238_65).abs() < 2e-11);
        let b = evaluate_kwok_wu_yu_external_barrier_option(&KwokWuYuExternalBarrierSpec {
            cross_asset_correlation: 0.,
            ..s
        });
        assert!(
            (b.external_down_and_out_call_price
                - b.vanilla_call_price * b.external_barrier_survival_prob)
                .abs()
                < 2e-12
        );
    }

    #[test]
    fn maximum_option_exercises_in_the_stopping_region_and_reflects_at_the_diagonal() {
        fn eval<T: Real>(max: T) -> PeskirMaximumProcessLookbackAnalytics<T> {
            evaluate_peskir_maximum_process_free_boundary_lookback(
                &PeskirMaximumProcessLookbackSpec {
                    spot_price: T::from_f64(100.),
                    running_maximum: max,
                    risk_free_rate: T::from_f64(0.02),
                    dividend_yield: T::from_f64(0.2),
                    volatility: T::from_f64(0.2),
                },
            )
        }
        let x = eval(Dual2::<1>::variable(220., 0));
        assert_eq!(x.maximum_process_option_value.val, 220.);
        assert_eq!(x.maximum_process_option_value.d1[0], 1.);
        assert_eq!(x.maximum_process_delta_m.val, 1.);
        assert!(eval(100.).maximum_process_delta_m.abs() < 1e-13);
        let m = 110.;
        let d = eval(Dual2::<1>::variable(m, 0));
        assert!(
            (d.maximum_process_delta_m.val - d.maximum_process_option_value.d1[0]).abs() < 2e-12
        );
        let _guard = TapeScope::guard_with_capacity(1024);
        let input = TapeScope::with_active(|t| t.input(m));
        let out = eval(input).maximum_process_option_value;
        assert!(
            (d.maximum_process_delta_m.val - TapeScope::gradient_from(out).gradient(input)).abs()
                < 2e-12
        );
    }

    #[test]
    fn instant_hit_and_negative_rate_rebates_are_not_clipped() {
        let mut s = HuiHaugBinaryBarrierSpec {
            spot_price_s0: 1.,
            down_barrier_h: 1.,
            cash_rebate_k: 3.,
            risk_free_rate_r: -0.04,
            dividend_yield_q: -0.06,
            volatility_sigma: 0.2,
            maturity_years_t: 1.,
        };
        let a = evaluate_hui_haug_one_touch_and_no_touch_binary_barrier(&s);
        assert_eq!(a.cash_at_hit_one_touch_value, 3.);
        assert_eq!(a.cash_at_expiry_no_touch_value, 0.);
        s.down_barrier_h = 0.85;
        let b = evaluate_hui_haug_one_touch_and_no_touch_binary_barrier(&s);
        assert!(
            b.cash_at_hit_one_touch_value > 0.
                && b.cash_at_hit_one_touch_value < b.cash_at_expiry_one_touch_value
        );
        assert!(
            (b.cash_at_expiry_one_touch_value + b.cash_at_expiry_no_touch_value
                - 3. * 0.04_f64.exp())
            .abs()
                < 2e-14
        );
        let x = evaluate_rich_mathematical_foundations_barrier_rebate_option(
            &RichBarrierRebateOptionSpec {
                spot_price: 1.,
                lower_barrier: 1.,
                strike_price: 1.04,
                knock_out_cash_rebate: 3.,
                volatility: 0.2,
                risk_free_rate: 0.04,
                maturity_years: 1.,
            },
        );
        assert_eq!(x.total_barrier_rebate_option_value, 3.);
        assert_eq!(x.zero_rebate_down_and_out_call, 0.);
    }

    #[test]
    fn bgk_float_uses_the_minimum_already_seen_and_a_differentiable_date_count() {
        fn repr<T: Real>(n: T) -> BroadieGlassermanKouDiscreteLookbackReport<T> {
            let c = T::from_f64;
            evaluate_broadie_glasserman_kou_discrete_lookback_option(
                &BroadieGlassermanKouDiscreteLookbackSpec {
                    spot_price_s0: c(0.1),
                    observed_running_minimum_m0: c(0.084),
                    risk_free_rate_r: c(0.01),
                    dividend_yield_q: c(0.03),
                    volatility_sigma: c(0.2),
                    maturity_years_t: c(0.7),
                    discrete_monitoring_dates_n: n,
                },
            )
        }
        let a = repr(52.);
        let c =
            price_floating_lookback_continuous(0.1, 0.084, 0.01, 0.03, 0.2, 0.7, OptionType::Call);
        assert!((a.continuous_gsg_lookback_call_value - c).abs() < 2e-15);
        for n in [0, 1, 4, 52, 365] {
            let b = repr(n as f64);
            let d = price_floating_lookback_discrete(
                0.1,
                0.084,
                0.01,
                0.03,
                0.2,
                0.7,
                OptionType::Call,
                n,
            );
            assert!((b.bgk_discrete_lookback_call_value - d).abs() < 2e-15);
            assert!(
                (b.effective_shifted_minimum_m_eff - 0.084 * b.riemann_zeta_shift_factor).abs()
                    < 2e-15
            );
        }
        let _guard = TapeScope::guard_with_capacity(2048);
        let count = TapeScope::with_active(|t| t.input(52.));
        let p = repr(count).bgk_discrete_lookback_call_value;
        let fd = (repr(52.001).bgk_discrete_lookback_call_value
            - repr(51.999).bgk_discrete_lookback_call_value)
            / 0.002;
        assert!(fd > 0. && (TapeScope::gradient_from(p).gradient(count) - fd).abs() < 2e-13);
    }

    #[test]
    fn shepp_marginals_integrate_out_the_level_and_reverse_the_time_of_the_peak() {
        let mut s = SheppMaximumLocationBarrierSpec {
            maximum_level_m: 0.22,
            attainment_time_years: 0.42,
            log_price_drift: 0.035,
            volatility_sigma: 0.24,
            horizon_years: 1.,
        };
        let z = evaluate_shepp_maximum_location_joint_density_claim(&s);
        // Direct integrals over the maximum, endpoint and two independent
        // half-period maxima viewed forward and backward from T/2.
        assert!((z.maximum_location_density - 0.627_854_803_332_101_3).abs() < 3e-13);
        assert!((z.expected_running_maximum - 0.209_670_329_883_279_63).abs() < 3e-13);
        assert!((z.drift_location_tilt_ratio - 1.212_764_437_278_477_6).abs() < 3e-13);
        s.maximum_level_m = 0.8;
        s.log_price_drift = -s.log_price_drift;
        s.attainment_time_years = 1. - s.attainment_time_years;
        let y = evaluate_shepp_maximum_location_joint_density_claim(&s);
        assert!((z.maximum_location_density - y.maximum_location_density).abs() < 2e-14);
        assert!((z.drift_location_tilt_ratio * y.drift_location_tilt_ratio - 1.).abs() < 2e-14);
        assert!((z.expected_running_maximum - y.expected_running_maximum - 0.035).abs() < 2e-14);
        s.log_price_drift = 0.;
        let x = evaluate_shepp_maximum_location_joint_density_claim(&s);
        assert!(
            (x.expected_running_maximum - 0.24 * (2. / std::f64::consts::PI).sqrt()).abs() < 2e-14
        );
        assert!((x.drift_location_tilt_ratio - 1.).abs() < 2e-14);
    }
}
mod bridge_reports {
    use ql_ad::{Dual2, Real};
    use ql_exotics::*;

    #[test]
    fn bridge_extrema_and_touched_endpoints_preserve_the_clock_and_currency() {
        let mut s = BeagleholeDybvigZhouExtremeBridgeSpec {
            start_spot_price: 100.,
            end_spot_price: 101.,
            upper_barrier_level: 120.,
            strike_price: 98.,
            volatility: 0.2,
            step_horizon_years: 1.,
        };
        let x = evaluate_beaglehole_dybvig_zhou_extreme_bridge_barrier_option(&s);
        // Integral of exp(-2 log(M/S0) log(M/ST) / variance) over M≥max(S0,ST).
        assert!((x.expected_intrastep_maximum - 114.182_399_186_690_35).abs() < 2e-12);
        assert!((x.bridge_corrected_up_and_out_value - 2.376_706_163_885_999_4).abs() < 3e-14);
        for end in [120., 130.] {
            s.end_spot_price = end;
            let x = evaluate_beaglehole_dybvig_zhou_extreme_bridge_barrier_option(&s);
            assert_eq!(x.bridge_crossing_probability, 1.);
            assert_eq!(x.bridge_corrected_up_and_out_value, 0.);
        }
        let mut a = AndersenBrothertonRatcliffeBarrierSpec {
            initial_spot_price: 1.,
            terminal_step_price: 1.,
            upper_knockout_barrier: 1_f64.next_up(),
            local_volatility: 0.2,
            step_horizon_years: 1.,
            endpoint_option_payoff: 1.,
        };
        let survival = -(-2. * a.upper_knockout_barrier.ln().powi(2) / 0.04).exp_m1();
        let x = evaluate_andersen_brotherton_ratcliffe_exact_barrier_bridge(&a);
        assert!((x.bridge_survival_probability / survival - 1.).abs() < 1e-14);
        a.local_volatility = 0.;
        let y = evaluate_andersen_brotherton_ratcliffe_exact_barrier_bridge(&a);
        assert_eq!(y.exact_bridge_barrier_value, 1.);
        a.terminal_step_price = 1.1;
        assert_eq!(
            evaluate_andersen_brotherton_ratcliffe_exact_barrier_bridge(&a)
                .exact_bridge_barrier_value,
            0.
        );
    }

    #[test]
    fn exponential_wall_hazard_and_mirror_bounds_match_the_moving_payoff() {
        let s = RobertsShortlandHazardRateBarrierSpec {
            spot_price: 100.,
            strike_price: 98.,
            initial_lower_barrier: 85.,
            barrier_exponential_slope: 0.02,
            volatility: 0.2,
            risk_free_rate: 0.04,
            maturity_years: 1.,
        };
        let p = evaluate_roberts_shortland_hazard_rate_barrier(&s);
        assert!((p.cumulative_hitting_probability - 0.416_450_501_387_764_96).abs() < 2e-13);
        assert!((p.terminal_crossing_hazard_rate - 0.399_320_691_913_081).abs() < 2e-13);
        assert!((p.hazard_adjusted_down_and_out_call - 10.289_847_193_490_681).abs() < 2e-12);
        for slope in [0., 0.02, -0.05] {
            let b = evaluate_lo_lee_hui_time_dependent_moving_barrier_mirror_bound(
                &LoLeeHuiMovingBarrierMirrorBoundSpec {
                    spot: 100.,
                    strike: 98.,
                    initial_lower_barrier: 85.,
                    barrier_growth_rate: slope,
                    rms_volatility: 0.2,
                    maturity_years: 1.,
                },
            );
            assert!(b.mirror_lower_bound_price <= b.moving_barrier_call_price + 1e-13);
            assert!(b.moving_barrier_call_price <= b.mirror_upper_bound_price + 1e-13);
            if slope == 0. {
                assert_eq!(b.bound_tightness_spread, 0.);
            }
            if slope == 0.02 {
                assert!(
                    (b.moving_barrier_call_price - p.hazard_adjusted_down_and_out_call).abs()
                        < 1e-12
                );
            }
        }
    }

    #[test]
    fn variance_clock_uses_the_supplied_discount_and_no_strike_in_the_hit_probability() {
        let mut s = HuiTimeDependentBarrierOptionSpec {
            spot: 100.,
            strike: 98.,
            initial_barrier: 85.,
            integrated_variance: 0.04,
            hui_drift_to_variance_ratio: 0.5,
            integrated_short_rate: 0.04,
        };
        let x = evaluate_hui_time_dependent_black_scholes_barrier_option(&s);
        assert!((x.vanilla_call_price - 9.738_832_733_085_339).abs() < 2e-12);
        assert!((x.down_and_out_call_price - 9.173_171_919_892_79).abs() < 2e-12);
        s.strike = 65.;
        assert_eq!(
            x.transformed_knockout_probability,
            evaluate_hui_time_dependent_black_scholes_barrier_option(&s)
                .transformed_knockout_probability
        );
    }

    #[test]
    fn rebate_example_rejects_bad_variance_and_active_seeds() {
        let c = Dual2::<1>::from_value;
        let mut s = KunitomoIkedaCurvedBarrierRebateSpec {
            spot: c(110.),
            strike: c(100.),
            barrier: c(118.),
            volatility: c(0.),
            expiry: c(1.5),
            rebate: c(1.2),
        };
        assert!(s.validate().is_ok());
        s.volatility.d1[0] = f64::INFINITY;
        assert!(s.validate().is_err());
        s.volatility = c(-0.2);
        assert!(s.validate().is_err());
    }

    #[test]
    fn first_hit_rebate_at_zero_strike_obeys_optional_stopping() {
        let c = Dual2::<2>::from_value;
        let s = KunitomoIkedaCurvedBarrierRebateSpec {
            spot: Dual2::variable(100., 0),
            strike: Dual2::variable(0., 1),
            barrier: c(120.),
            volatility: c(0.2),
            expiry: c(1.),
            rebate: c(3.),
        };
        assert!(s.validate().is_ok());
        let r = evaluate_kunitomo_ikeda_curved_barrier(&s);
        let pv = r.curved_barrier_pv;
        let hit = r.knockout_probability;
        assert!((pv.val - (100. - 117. * hit.val)).abs() < 1e-12);
        assert!((pv.d1[1] + 1. - hit.val).abs() < 1e-14);
        assert!((pv.d1[0] - r.delta_proxy.val).abs() < 1e-13);
        assert!((pv.d2[0][1] - hit.d1[0]).abs() < 1e-14);
        assert!((r.delta_proxy.d1[1] - hit.d1[0]).abs() < 1e-14);
    }

    #[test]
    fn at_hit_rebate_is_conditional_and_the_reported_delta_includes_it() {
        fn eval<T: Real>(spot: T) -> KunitomoIkedaCurvedBarrierRebateMetrics<T> {
            let c = T::from_f64;
            evaluate_kunitomo_ikeda_curved_barrier(&KunitomoIkedaCurvedBarrierRebateSpec {
                spot,
                strike: c(98.),
                barrier: c(120.),
                volatility: c(0.2),
                expiry: c(1.),
                rebate: c(3.),
            })
        }
        let a = eval(Dual2::<1>::variable(100., 0));
        assert!((a.curved_barrier_pv.val - 2.458_531_941_376_440_6).abs() < 2e-12);
        assert!((a.rebate_pv.val - 0.988_859_338_155_620_8).abs() < 2e-13);
        assert!((a.delta_proxy.val - a.curved_barrier_pv.d1[0]).abs() < 1e-12);
        assert!((a.delta_proxy.d1[0] - a.curved_barrier_pv.d2[0][0]).abs() < 1e-12);
        assert_eq!(eval(120.).curved_barrier_pv, 3.);
    }

    #[test]
    fn gobet_examples_share_the_bridge_corrected_price_and_leading_shift() {
        let a = evaluate_gobet_euler_scheme_killed_diffusion_barrier(
            &GobetKilledDiffusionBarrierSpec {
                spot_price: 100.,
                strike_price: 98.,
                upper_knockout_barrier: 120.,
                barrier_diffusion_volatility: 0.2,
                euler_time_step_years: 0.02,
            },
        );
        let b = evaluate_gobet_killed_diffusion_barrier_bias_correction(
            &GobetKilledDiffusionBarrierBiasCorrectionConfig {
                spot_price: 100.,
                strike_price: 98.,
                upper_knockout_barrier: 120.,
                boundary_local_volatility: 0.2,
                risk_free_rate: 0.04,
                maturity_years: 1.,
                euler_time_steps: 50.,
            },
        );
        assert!(
            (a.brownian_bridge_exit_probability / 8.107_367_866_276_872e-37 - 1.).abs() < 2e-13
        );
        assert!((a.gobet_bridge_corrected_barrier_call - 1.538_508_729_928_478_5).abs() < 2e-12);
        assert_eq!(
            a.gobet_bridge_corrected_barrier_call,
            b.continuous_killed_diffusion_price
        );
        assert_eq!(a.naive_euler_barrier_call, b.uncorrected_euler_price);
        let mut previous = f64::INFINITY;
        for x in b.resolution_profile {
            assert_eq!(x.gobet_corrected_price, b.continuous_killed_diffusion_price);
            assert!(
                x.uncorrected_euler_price < previous
                    && x.uncorrected_euler_price > x.gobet_corrected_price
            );
            previous = x.uncorrected_euler_price;
        }
    }
}
mod discrete_killing {
    use ql_ad::{Dual2, Real, TapeScope};
    use ql_exotics::*;

    fn step<T: Real>(spot: T) -> LinetskyStepBarrierOccupationSpec<T> {
        let c = T::from_f64;
        LinetskyStepBarrierOccupationSpec {
            spot_price_s0: spot,
            strike_price_k: c(100.),
            lower_step_barrier_h: c(95.),
            risk_free_rate_r: c(0.05),
            volatility_sigma: c(0.6),
            maturity_years_t: c(0.5),
            occupation_killing_rate_rho: c(-250. * 0.9_f64.ln()),
        }
    }

    #[test]
    fn linetsky_table_one_includes_the_interface_and_both_sides() {
        // Linetsky, Steps to the Barrier (1999), Table 1, EStep.
        for (s, value, delta) in [
            (85., 1.6062, 0.2376),
            (90., 3.2951, 0.4602),
            (95., 6.5008, 0.8598),
            (100., 10.7942, 0.8583),
            (105., 15.0904, 0.8607),
        ] {
            let p = evaluate_linetsky_occupation_time_step_barrier_option(&step(
                Dual2::<1>::variable(s, 0),
            ));
            let y = p.step_barrier_down_and_out_call;
            assert!((y.val - value).abs() < 3e-4, "{s} {y:?}");
            assert!((y.d1[0] - delta).abs() < 2e-4, "{s} {y:?}");
            assert!(
                y.val >= p.hard_knockout_call_lower_bound.val
                    && y.val <= p.vanilla_call_upper_bound.val
            );
        }
    }

    #[test]
    fn zero_killing_and_positive_call_payoff_below_the_step_are_included() {
        let mut s = step(100.);
        s.strike_price_k = 80.;
        s.lower_step_barrier_h = 90.;
        s.risk_free_rate_r = 0.04;
        s.volatility_sigma = 0.2;
        s.maturity_years_t = 1.;
        s.occupation_killing_rate_rho = 0.;
        let a = evaluate_linetsky_occupation_time_step_barrier_option(&s);
        assert_eq!(a.step_barrier_down_and_out_call, a.vanilla_call_upper_bound);
        assert_eq!(a.occupation_killing_attenuation_factor, 0.);
        s.occupation_killing_rate_rho = 0.75;
        let b = evaluate_linetsky_occupation_time_step_barrier_option(&s);
        // Laplace inversion with a continuous value and log derivative at H.
        assert!((b.step_barrier_down_and_out_call - 23.120_808_084_959_325).abs() < 2e-9);
        let _guard = TapeScope::guard_with_capacity(8192);
        let input = TapeScope::with_active(|t| t.input(100.));
        let out = evaluate_linetsky_occupation_time_step_barrier_option(&step(input));
        let delta = TapeScope::gradient_from(out.step_barrier_down_and_out_call).gradient(input);
        assert!((delta - 0.8583).abs() < 2e-4);
    }

    fn dates<T: Real>(spot: T, n: f64) -> FusaiAbrahamsSgarraWienerHopfBarrierSpec<T> {
        let c = T::from_f64;
        FusaiAbrahamsSgarraWienerHopfBarrierSpec {
            spot,
            strike: c(100.),
            down_barrier: c(95.),
            risk_free_rate: c(0.05),
            volatility: c(0.60),
            maturity: c(0.5),
            monitoring_dates_count: c(n),
        }
    }

    #[test]
    fn gaussian_absorption_uses_actual_monitor_dates_and_terminal_cutoffs() {
        let mut s = dates(100., 1.);
        s.strike = 80.;
        s.down_barrier = 90.;
        s.volatility = 0.2;
        s.risk_free_rate = 0.04;
        s.maturity = 1.;
        let price = |x| {
            evaluate_fusai_abrahams_sgarra_wiener_hopf_discrete_barrier(&x)
                .discrete_wiener_hopf_call_price
        };
        // Exact endpoint-only call with a lower payout cutoff.
        assert!((price(s) - 23.118_441_743_718_265).abs() < 3e-12);
        s.strike = 100.;
        s.down_barrier = 99.;
        s.monitoring_dates_count = 2.;
        assert!((price(s) - 8.788_285_834_063_585).abs() < 2e-10);
        let x = price(dates(100., 52.));
        let y = price(dates(100., 53.));
        // Independent, global (non-composite) Legendre transition matrix.
        assert!((x - 7.772_017_505_797_042).abs() < 2e-9, "{x}");
        assert!((price(dates(100., 52.25)) - (0.75 * x + 0.25 * y)).abs() < 2e-12);
    }

    #[test]
    fn absorbed_walk_retains_spot_and_volatility_risk() {
        let bump = |s, v| {
            let mut cfg = dates(s, 4.);
            cfg.volatility = v;
            evaluate_fusai_abrahams_sgarra_wiener_hopf_discrete_barrier(&cfg)
                .discrete_wiener_hopf_call_price
        };
        let mut cfg = dates(Dual2::<2>::variable(100., 0), 4.);
        cfg.volatility = Dual2::variable(0.6, 1);
        let d = evaluate_fusai_abrahams_sgarra_wiener_hopf_discrete_barrier(&cfg)
            .discrete_wiener_hopf_call_price;
        let h = 0.001;
        let up = bump(100. + h, 0.6);
        let down = bump(100. - h, 0.6);
        assert!((d.d1[0] - (up - down) / (2. * h)).abs() < 2e-8);
        assert!((d.d2[0][0] - (up + down - 2. * d.val) / (h * h)).abs() < 2e-6);
        assert!((d.d1[1] - (bump(100., 0.60001) - bump(100., 0.59999)) / 0.00002).abs() < 2e-7);
        let _guard = TapeScope::guard_with_capacity(16384);
        let x = TapeScope::with_active(|t| t.input(100.));
        let y = evaluate_fusai_abrahams_sgarra_wiener_hopf_discrete_barrier(&dates(x, 4.));
        assert!(
            (TapeScope::gradient_from(y.discrete_wiener_hopf_call_price).gradient(x) - d.d1[0])
                .abs()
                < 2e-12
        );
    }
}
mod extreme_lookbacks {
    use ql_ad::{Dual2, TapeScope};
    use ql_exotics::*;

    #[test]
    fn russian_claims_share_the_small_yield_limit_in_both_ratio_coordinates() {
        let a = price_shepp_shiryaev_shreve_perpetual_russian_and_mckean(
            &SheppShiryaevShrevePerpetualRussianSpec {
                spot: 100.,
                running_max: 110.,
                fixed_put_strike: 100.,
                risk_free_rate: 0.03,
                dividend_yield: 1e-14,
                volatility: 0.2,
            },
        );
        let b = evaluate_shepp_shiryaev_russian_perpetual_lookback(&SheppShiryaevRussianSpec {
            spot_price: 100.,
            running_maximum: 110.,
            discount_rate: 0.03,
            dividend_yield: 1e-14,
            volatility: 0.2,
        });
        let c = evaluate_peskir_maximum_process_free_boundary_lookback(
            &PeskirMaximumProcessLookbackSpec {
                spot_price: 100.,
                running_maximum: 110.,
                risk_free_rate: 0.03,
                dividend_yield: 1e-14,
                volatility: 0.2,
            },
        );
        // High-precision roots of aγ²+(r-q-a)γ−r and the reflecting condition.
        for value in [
            a.perpetual_russian_option_value,
            b.russian_option_value,
            c.maximum_process_option_value,
        ] {
            assert!(
                (value / 8_840_539.154_450_087 - 1.).abs() < 3e-14,
                "{value}"
            );
        }
        assert!(
            (a.russian_optimal_stopping_ratio_z_star / 6.786_916_380_539_505e-6 - 1.).abs() < 3e-14
        );
        assert!(
            (a.russian_optimal_stopping_ratio_z_star * b.optimal_stopping_ratio_alpha - 1.).abs()
                < 1e-14
        );
        assert!((b.negative_characteristic_root / (-2e-13) - 1.).abs() < 3e-13);
        assert!((b.positive_characteristic_root + a.quadratic_root_gamma1 - 1.).abs() < 1e-14);
    }

    #[test]
    fn zero_rate_maximum_and_deterministic_perpetual_put_have_finite_limits() {
        let s = SheppShiryaevShrevePerpetualRussianSpec {
            spot: 100.,
            running_max: 100.,
            fixed_put_strike: 100.,
            risk_free_rate: 0.,
            dividend_yield: 0.03,
            volatility: 0.2,
        };
        let a = price_shepp_shiryaev_shreve_perpetual_russian_and_mckean(&s);
        // No discount. Integrate the perpetual upper-passage probability
        // (S/H)^(1+2q/σ²) over all H above the current maximum.
        assert!((a.perpetual_russian_option_value - 100. * (1. + 0.04 / 0.06)).abs() < 1e-12);
        assert_eq!(a.russian_optimal_stopping_ratio_z_star, 0.);
        assert_eq!(a.mckean_perpetual_american_put_value, 100.);
        let b = price_shepp_shiryaev_shreve_perpetual_russian_and_mckean(
            &SheppShiryaevShrevePerpetualRussianSpec {
                risk_free_rate: 0.05,
                dividend_yield: 0.2,
                volatility: 0.,
                ..s
            },
        );
        assert!((b.mckean_perpetual_put_free_boundary - 25.).abs() < 2e-13);
        assert!((b.mckean_perpetual_american_put_value - 75. * 4_f64.powf(-1. / 3.)).abs() < 2e-12);
    }

    #[test]
    fn bgk_shifts_below_one_ulp_retain_the_corrected_atm_value_and_risk() {
        // At zero carry and unit spot, the normalized increment tends to
        // E[(|Z|−β/√2)+], with Z standard normal and β the BGK constant.
        let slope = 0.452_689_043_231_828_5;
        for kind in [OptionType::Call, OptionType::Put] {
            let v = 1e-20;
            let d = Dual2::<1>::variable(v, 0);
            let one = Dual2::from_value(1.);
            let zero = Dual2::from_value(0.);
            let fixed = price_fixed_lookback_discrete(one, one, one, zero, zero, d, one, kind, 2);
            let floating = price_floating_lookback_discrete(one, one, zero, zero, d, one, kind, 2);
            for x in [fixed, floating] {
                assert!((x.val / v - slope).abs() < 2e-13, "{x:?}");
                assert!((x.d1[0] - slope).abs() < 2e-13);
            }
            let _guard = TapeScope::guard_with_capacity(8192);
            let vol = TapeScope::with_active(|t| t.input(v));
            let (z, o) = TapeScope::with_active(|t| (t.input(0.), t.input(1.)));
            let p = price_floating_lookback_discrete(o, o, z, z, vol, o, kind, 2);
            assert!((TapeScope::gradient_from(p).gradient(vol) - slope).abs() < 2e-13);
        }
    }

    #[test]
    fn discrete_lookback_uses_today_and_the_actual_number_of_future_checks() {
        for (kind, r, history) in [(OptionType::Call, 0.1, 103.), (OptionType::Put, -0.1, 97.)] {
            let other = if kind.is_call() {
                OptionType::Put
            } else {
                OptionType::Call
            };
            let fixed =
                |n| price_fixed_lookback_discrete(100., history, 100., r, 0., 0.02, 1., kind, n);
            let floating =
                |n| price_floating_lookback_discrete(100., history, r, 0., 0.02, 1., other, n);
            let locked = (history - 100.).abs() * (-r).exp();
            let at_maturity =
                |call| ql_vol::black_scholes_price(100., history, 0.02, 1., r, 0., call);
            let fixed_floor = locked + at_maturity(kind.is_call());
            let floating_floor = at_maturity(other.is_call());
            assert_eq!(fixed(0), locked);
            assert_eq!(fixed(1), fixed_floor);
            assert_eq!(floating(0), floating_floor);
            assert_eq!(floating(1), floating_floor);
            for n in [2, 12, 252] {
                assert!(fixed(n) >= fixed_floor);
                assert!(floating(n) >= floating_floor);
                let parity = (100. - history * (-r).exp()) * if kind.is_call() { 1. } else { -1. };
                assert!((fixed(n) - floating(n) - locked - parity).abs() < 5e-14);
            }
        }
    }
}
mod quadratic_barriers {
    use ql_exotics::*;

    #[test]
    fn zero_sag_reduces_to_the_exact_bridge_and_positive_sag_increases_crossing() {
        let mut s = BaldiCaramellinoIovinoBarrierSpec {
            initial_log_barrier_distance: 0.13,
            terminal_log_barrier_distance: 0.16,
            barrier_curvature_sag: 0.,
            diffusion_volatility: 0.2,
            bridge_horizon_years: 1.,
        };
        let a = evaluate_baldi_caramellino_iovino_sharp_bridge_barrier(&s);
        assert_eq!(
            a.sharp_curved_exit_probability,
            a.linear_bridge_exit_probability
        );
        assert_eq!(a.curvature_prefactor_ratio, 1.);
        s.barrier_curvature_sag = 0.01;
        let b = evaluate_baldi_caramellino_iovino_sharp_bridge_barrier(&s);
        // First-kind Fortet integral with the Abel factor integrated cell by cell.
        assert!((b.sharp_curved_exit_probability - 0.392_978_841_154_646).abs() < 2e-6);
        assert!(
            (b.sharp_curved_exit_probability / b.linear_bridge_exit_probability
                - b.curvature_prefactor_ratio)
                .abs()
                < 1e-14
        );
        let x = evaluate_baldi_caramellino_iabichino_sharp_large_deviations_barrier(
            &BaldiCaramellinoIabichinoLargeDeviationsBarrierSpec {
                initial_distance_to_barrier_d0: 1e-10,
                terminal_distance_to_barrier_d1: 1e-10,
                local_diffusion_volatility_sigma: 0.2,
                step_horizon_dt: 1.,
                barrier_curvature_slope_kappa: 0.,
                unconditional_call_payoff_value: 10.,
            },
        );
        assert!((x.bridge_survival_probability / 5e-19 - 1.).abs() < 1e-14);
    }

    #[test]
    fn transformed_wall_prices_use_the_clock_and_boundary_flux() {
        let a = evaluate_rogers_zane_time_changed_curved_barrier_option(
            &RogersZaneTimeChangedBarrierSpec {
                spot_price: 100.,
                strike_price: 98.,
                initial_lower_barrier: 85.,
                barrier_curvature_slope: 0.1,
                integrated_variance_clock: 0.04,
                risk_free_rate: 0.04,
            },
        );
        assert!((a.cameron_martin_density_weight - 0.999_999_573_333_424_4).abs() < 2e-15);
        assert!((a.time_changed_survival_probability - 0.616_741_193_433_578_2).abs() < 2e-7);
        assert!((a.rogers_zane_curved_barrier_value - 10.396_113_222_907_745).abs() < 2e-6);
        let b = evaluate_roberts_shortland_time_dependent_hazard_barrier(
            &RobertsShortlandHazardBarrierSpec {
                log_distance_to_barrier_b: 0.16,
                integrated_variance_vt: 0.04,
                operational_boundary_slope: -0.32,
                operational_boundary_curvature: 0.1,
                vanilla_european_option_value: 10.,
            },
        );
        assert!((b.barrier_survival_probability - 0.590_827_479_628_986_3).abs() < 2e-7);
        assert!((b.tangent_hazard_correction_factor - 1.000_180_694_989_025_5).abs() < 2e-7);
    }

    #[test]
    fn protected_and_discrete_examples_keep_their_endpoint_limits() {
        let mut s = CarrProtectedBarrierExtensionSpec {
            spot_price: 100.,
            strike_price: 98.,
            knock_out_barrier: 85.,
            volatility: 0.2,
            protection_window_fraction: 0.,
        };
        let a = evaluate_carr_protected_paris_corridor_barrier_extension(&s);
        assert_eq!(
            a.protected_barrier_option_price,
            a.standard_unprotected_barrier_price
        );
        assert!((a.standard_unprotected_barrier_price - 10.131_650_453_166_113).abs() < 2e-12);
        s.protection_window_fraction = 1.;
        let b = evaluate_carr_protected_paris_corridor_barrier_extension(&s);
        assert_eq!(b.protected_barrier_option_price, b.vanilla_call_upper_bound);
        let hs = evaluate_howison_steinberg_matched_asymptotic_discrete_barrier(
            &HowisonSteinbergMatchedAsymptoticBarrierConfig {
                spot_price: 100.,
                down_barrier_level: 85.,
                barrier_local_volatility: 0.2,
                monitoring_interval_dt: 0.02,
                risk_free_rate: 0.04,
            },
        );
        assert!((hs.discrete_barrier_call_price - 9.600_120_386_004_976).abs() < 2e-12);
    }
}
mod boundary_shift_and_alignment {
    use ql_exotics::*;

    #[test]
    fn zero_slope_and_zero_step_leave_the_boundary_price_unchanged() {
        let mut s = GobetMenozziBoundaryShiftSpec {
            continuous_barrier_option_price: 7.45,
            boundary_normal_volatility: 0.24,
            monitoring_time_step_dt: 0.004,
            boundary_normal_gradient: 0.,
            boundary_local_drift_curvature: 0.08,
        };
        let f = evaluate_gobet_menozzi_stopped_diffusion_boundary_shift;
        assert_eq!(f(&s).discrete_stopped_diffusion_price, 7.45);
        s.boundary_normal_gradient = 1.65;
        let x = f(&s);
        let shift = BGK_BETA * 0.24 * 0.004_f64.sqrt();
        assert_eq!(x.asymptotic_boundary_shift, shift);
        assert!((x.boundary_shift_price_correction - 1.65 * (shift + 0.000_019_2)).abs() < 2e-15);
        s.monitoring_time_step_dt = 0.;
        assert_eq!(f(&s).discrete_stopped_diffusion_price, 7.45);
    }

    #[test]
    fn shifted_wall_can_trigger_today_and_tends_to_diffusion_for_light_tails() {
        let mut s = BoyarchenkoLevendorskiLevyBarrierSpec {
            spot_price: 100.,
            lower_barrier: 86.,
            strike_price: 98.,
            gaussian_volatility: 0.2,
            negative_jump_decay_rate: 6.5,
            risk_free_rate: 0.04,
            maturity_years: 0.5,
        };
        let f = evaluate_boyarchenko_levendorskii_regular_levy_barrier;
        let x = f(&s);
        assert!((x.wiener_hopf_effective_barrier - 100.150_863_834_416_9).abs() < 2e-13);
        assert_eq!(x.rlpe_survival_probability, 0.);
        assert_eq!(x.rlpe_down_and_out_call_value, 0.);
        s.negative_jump_decay_rate = 1e30;
        let y = f(&s);
        let expected = price_barrier_option(&BarrierOptionSpec {
            option_type: OptionType::Call,
            barrier_type: BarrierType::DownOut,
            spot: s.spot_price,
            strike: s.strike_price,
            barrier: s.lower_barrier,
            rebate: 0.,
            rate: s.risk_free_rate,
            div_yield: 0.,
            vol: s.gaussian_volatility,
            expiry: s.maturity_years,
            monitoring: MonitoringFrequency::Continuous,
        });
        assert!((y.rlpe_down_and_out_call_value - expected).abs() < 1e-12);
    }

    #[test]
    fn aligned_trinomial_matches_independent_absorbing_lattice() {
        let mut s = RitchkenStretchedTrinomialBarrierSpec {
            log_distance_to_barrier: 0.1,
            underlying_volatility_sigma: 0.2,
            option_maturity_years: 1.,
            trinomial_step_count: 16.,
            vanilla_european_value: 98.,
        };
        let f = evaluate_ritchken_stretched_trinomial_barrier;
        let x = f(&s);
        assert_eq!(x.optimal_trinomial_stretch_lambda, 1.);
        assert_eq!(x.middle_branch_probability, 0.);
        assert_eq!(x.eliminated_specification_error, 0.);
        // 24,310 of the 65,536 equiprobable paths stay above −2.
        assert!((x.stretched_trinomial_barrier_price - 98. * 24_310. / 65_536.).abs() < 2e-12);
        s.log_distance_to_barrier = (100_f64 / 86.).ln();
        s.option_maturity_years = 0.5;
        s.trinomial_step_count = 80.;
        let y = f(&s);
        assert!((y.optimal_trinomial_stretch_lambda - 1.059_875_232_999_361_5).abs() < 2e-15);
        assert!((y.stretched_trinomial_barrier_price - 69.810_237_744_467_03).abs() < 2e-12);
        assert!((y.eliminated_specification_error - 2.081_355_907_743_571_7).abs() < 2e-12);
        s.log_distance_to_barrier = 1e-12;
        let z = f(&s);
        assert!(
            (z.stretched_trinomial_barrier_price / 1e-12
                - 98. / (0.1 * std::f64::consts::PI.sqrt()))
            .abs()
                < 1e-9
        );
    }

    #[test]
    fn lookback_reset_tracks_the_true_log_forward_gap() {
        let x = evaluate_goldman_sosin_gatto_lookback_reflection(&GoldmanSosinGattoLookbackSpec {
            spot_price_s0: 1.,
            realized_minimum_smin: 0.5,
            realized_maximum_smax: 1.,
            fixed_strike_k: 1.,
            risk_free_rate_r: -std::f64::consts::LN_2,
            dividend_yield_q: 0.,
            volatility_sigma: 1e-17,
            maturity_years_t: 1.,
        });
        assert!((x.minimum_reset_sensitivity + 1.979_607_501_866_561).abs() < 1e-13);
    }
}
mod exponential_jump_barriers {
    use ql_ad::{Dual2, Real};
    use ql_exotics::*;
    fn lower<T: Real>(lambda: T) -> JeanninPistoriusLevyBarrierSpec<T> {
        let c = T::from_f64;
        JeanninPistoriusLevyBarrierSpec {
            spot_price: c(100.),
            lower_knockout_barrier: c(86.),
            diffusion_volatility: c(0.2),
            downward_jump_decay_eta: c(6.5),
            jump_arrival_intensity: lambda,
        }
    }
    fn symmetric<T: Real>(lambda: T) -> SeppDoubleExponentialJumpBarrierSpec<T> {
        let c = T::from_f64;
        SeppDoubleExponentialJumpBarrierSpec {
            log_corridor_width: c(0.36),
            diffusive_volatility: c(0.2),
            jump_arrival_intensity: lambda,
            exponential_jump_decay_eta: c(6.5),
            option_maturity_years: c(0.5),
        }
    }
    #[test]
    fn lower_wall_delta_holds_the_atm_strike_fixed() {
        let f = evaluate_jeannin_pistorius_wiener_hopf_levy_barrier_greeks;
        let mut s = lower(1.2);
        // High-precision Wiener–Hopf factors integrated at an exponential
        // time and inverted by Cohen acceleration.
        let x = f(&s);
        assert!((x.expected_barrier_undershoot - 86. / 7.5).abs() < 2e-14);
        assert!((x.levy_down_and_out_call_price - 12.257_472_166_112_535).abs() < 1e-8);
        assert!((x.wiener_hopf_barrier_delta - 0.744_919_033_349_120_6).abs() < 1e-9);
        assert!((x.jump_survival_discount - 0.057_376_680_303_309_67).abs() < 1e-9);
        s.lower_knockout_barrier = 99.;
        s.downward_jump_decay_eta = 8.5;
        s.jump_arrival_intensity = 0.85;
        let y = f(&s);
        assert!((y.jump_survival_discount + 0.005_368_218_848_970_534).abs() < 1e-9);
        assert!((y.wiener_hopf_barrier_delta - 1.575_469_457_627_065_6).abs() < 1e-9);
        s.lower_knockout_barrier = 100.;
        assert_eq!(f(&s).levy_down_and_out_call_price, 0.);
    }
    #[test]
    fn zero_intensity_recovers_single_and_double_diffusion() {
        let x = evaluate_jeannin_pistorius_wiener_hopf_levy_barrier_greeks(&lower(0.));
        let (price, d) = barrier_option_greeks_dual5(&BarrierOptionSpec {
            option_type: OptionType::Call,
            barrier_type: BarrierType::DownOut,
            spot: 100.,
            strike: 100.,
            barrier: 86.,
            rebate: 0.,
            rate: 0.04,
            div_yield: 0.,
            vol: 0.2,
            expiry: 1.,
            monitoring: MonitoringFrequency::Continuous,
        });
        assert!((x.levy_down_and_out_call_price - price).abs() < 1e-8);
        assert!((x.wiener_hopf_barrier_delta - d[0]).abs() < 1e-9);
        assert_eq!(x.jump_survival_discount, 0.);
        let y = evaluate_sepp_double_exponential_jump_barrier(&symmetric(0.));
        let benchmark = price_double_barrier_option(&DoubleBarrierOptionSpec {
            option_type: OptionType::Call,
            barrier_type: DoubleBarrierType::KnockOut,
            spot: 100.,
            strike: 100.,
            barrier_lo: 100. * (-0.18_f64).exp(),
            barrier_hi: 100. * 0.18_f64.exp(),
            rate: 0.02,
            div_yield: 0.,
            vol: 0.2,
            expiry: 0.5,
            series_terms: 64,
        });
        assert!((y.double_barrier_knockout_price - benchmark).abs() < 1e-9);
        assert!(
            (y.corridor_eigenvalue_decay_rate - 0.02 * (std::f64::consts::PI / 0.36).powi(2)).abs()
                < 2e-13
        );
    }
    #[test]
    fn symmetric_jump_corridor_matches_independent_killed_generator() {
        // Sine Galerkin discretization, 240/480 odd modes. The jump
        // kernel contributes a diagonal and a rank-one boundary term.
        let x = evaluate_sepp_double_exponential_jump_barrier(&symmetric(1.2));
        assert!((x.corridor_eigenvalue_decay_rate - 2.035_342_172_237_983_4).abs() < 2e-9);
        assert!((x.double_barrier_survival_probability - 0.457_853_603_924_611_55).abs() < 2e-9);
        assert!((x.double_barrier_knockout_price - 1.543_789_712_510_387).abs() < 2e-8);
        let mut s = symmetric(1.2);
        s.option_maturity_years = 0.;
        let now = evaluate_sepp_double_exponential_jump_barrier(&s);
        assert_eq!(now.double_barrier_survival_probability, 1.);
        assert_eq!(now.double_barrier_knockout_price, 0.);
    }
    #[test]
    fn small_diffusion_and_short_jumps_preserve_the_limiting_laws() {
        let lower_price = |v| {
            let mut s = lower(1.2);
            s.diffusion_volatility = v;
            evaluate_jeannin_pistorius_wiener_hopf_levy_barrier_greeks(&s)
                .levy_down_and_out_call_price
        };
        assert!((lower_price(1e-150) - lower_price(0.)).abs() < 2e-10);
        let mut s = symmetric(1.2);
        s.exponential_jump_decay_eta = 1e120;
        let x = evaluate_sepp_double_exponential_jump_barrier(&s);
        let base = evaluate_sepp_double_exponential_jump_barrier(&symmetric(0.));
        assert!(
            (x.double_barrier_knockout_price - base.double_barrier_knockout_price).abs() < 2e-10
        );
        let mut y = symmetric(Dual2::<1>::variable(0., 0));
        y.diffusive_volatility = Dual2::zero();
        let k = evaluate_sepp_double_exponential_jump_barrier(&y).corridor_eigenvalue_decay_rate;
        assert!(k.all_lanes_finite() && k.d1[0] > 0.);
    }

    fn jump_claims<T: Real>(lambda: T) -> [T; 5] {
        let x = evaluate_jeannin_pistorius_wiener_hopf_levy_barrier_greeks(&lower(lambda));
        let y = evaluate_sepp_double_exponential_jump_barrier(&symmetric(lambda));
        [
            x.levy_down_and_out_call_price,
            x.wiener_hopf_barrier_delta,
            x.jump_survival_discount,
            y.double_barrier_knockout_price,
            y.corridor_eigenvalue_decay_rate,
        ]
    }
    #[test]
    fn jump_sensitivities_include_introducing_rare_jumps() {
        for x in [0., 1.2] {
            let ad = jump_claims(Dual2::<1>::variable(x, 0));
            let h = 0.0005;
            let (a, b, c) = (jump_claims(x), jump_claims(x + h), jump_claims(x + 2. * h));
            for i in 0..ad.len() {
                let slope = (4. * b[i] - 3. * a[i] - c[i]) / (2. * h);
                assert!(
                    (ad[i].d1[0] - slope).abs() < 2e-6,
                    "{x} {i} {} {slope}",
                    ad[i].d1[0]
                );
            }
        }
    }
}
mod cev_up_and_out {
    use ql_ad::{Dual, Real};
    use ql_exotics::{
        DavydovLinetskyCevBarrierSpec as Spec,
        evaluate_davydov_linetsky_cev_eigenfunction_barrier_option as evaluate,
    };
    fn config<T: Real>(v: T, beta: f64, t: f64) -> Spec<T> {
        let c = T::from_f64;
        Spec {
            spot_price_s0: c(100.),
            strike_price_k: c(100.),
            upper_knockout_barrier_u: c(120.),
            risk_free_rate_r: c(0.1),
            local_volatility_at_spot_sigma0: v,
            cev_elasticity_beta: c(beta),
            maturity_years_t: c(t),
        }
    }
    #[test]
    fn published_up_and_out_prices_and_eigenvalues() {
        // Davydov & Linetsky, Operations Research 51 (2003), Tables 1 and 3.
        for (beta, ev, month, year) in [
            (-0.5, 0.126_25, 3.0870, 0.7710),
            (-1., 0.296_08, 3.1440, 0.8709),
            (-2., 0.657_53, 3.2271, 1.1246),
            (-3., 0.972_18, 3.2757, 1.4752),
            (-4., 1.213_05, 3.3011, 1.9061),
        ] {
            let a = evaluate(&config(0.25, beta, 1. / 12.));
            let b = evaluate(&config(0.25, beta, 1.));
            assert_eq!(
                a.leading_sturm_liouville_eigenvalue,
                b.leading_sturm_liouville_eigenvalue
            );
            assert!((a.leading_sturm_liouville_eigenvalue - ev).abs() < 6e-6);
            assert!((a.davydov_linetsky_cev_up_and_out_call_price - month).abs() < 6e-5);
            assert!((b.davydov_linetsky_cev_up_and_out_call_price - year).abs() < 6e-5);
        }
    }
    #[test]
    fn arithmetic_brownian_limit_counts_absorbed_zero_as_surviving_upper_wall() {
        let s = Spec {
            risk_free_rate_r: 0.,
            ..config(0.9, -1., 1.)
        };
        let x = evaluate(&s);
        let mut p = 1. / 6.;
        let mut call = 0.;
        let k = std::f64::consts::PI;
        let ev = 0.5 * (0.75 * k).powi(2);
        // Dirichlet series on [0,U] plus 1-S/U for lower absorption.
        for j in 1..=16 {
            let n = j as f64;
            let f = 2. * (n * k * 5. / 6.).sin() * (-ev * n * n).exp();
            let sign = if j % 2 == 0 { -1. } else { 1. };
            p += f * sign / (n * k);
            call += f * (20. * sign / (n * k) - 120. * (n * k * 5. / 6.).sin() / (n * n * k * k));
        }
        assert!((x.cev_barrier_survival_probability - p).abs() < 1e-6);
        assert!((x.davydov_linetsky_cev_up_and_out_call_price - call).abs() < 1e-5);
        assert!((x.leading_sturm_liouville_eigenvalue - ev).abs() < 1e-7);
        let dead = evaluate(&Spec {
            strike_price_k: 120.,
            ..s
        });
        assert_eq!(dead.davydov_linetsky_cev_up_and_out_call_price, 0.);
        let at = evaluate(&Spec {
            spot_price_s0: 120.,
            ..s
        });
        assert_eq!(at.cev_barrier_survival_probability, 0.);
        assert_eq!(at.davydov_linetsky_cev_up_and_out_call_price, 0.);
    }
    #[test]
    fn spot_volatility_moves_both_the_spectrum_and_the_option() {
        let out = evaluate(&config(Dual::<1>::variable(0.25, 0), -0.65, 1.));
        let h = 0.00001;
        let a = evaluate(&config(0.25 - h, -0.65, 1.));
        let b = evaluate(&config(0.25 + h, -0.65, 1.));
        let fd = (b.davydov_linetsky_cev_up_and_out_call_price
            - a.davydov_linetsky_cev_up_and_out_call_price)
            / (2. * h);
        assert!((out.davydov_linetsky_cev_up_and_out_call_price.d[0] - fd).abs() < 2e-6);
        let fd = (b.leading_sturm_liouville_eigenvalue - a.leading_sturm_liouville_eigenvalue)
            / (2. * h);
        assert!((out.leading_sturm_liouville_eigenvalue.d[0] - fd).abs() < 2e-7);
    }
}
mod local_barrier_meshes {
    use ql_exotics::*;
    fn up(ds: f64, n: f64) -> ZvanForsythVetzalBarrierPdeMetrics<f64> {
        evaluate_zvan_forsyth_vetzal_penalty_pde_discrete_barrier(
            &ZvanForsythVetzalBarrierPdeSpec {
                spot_price: 100.,
                strike_price: 96.,
                upper_knockout_barrier: 118.,
                volatility: 0.24,
                monitoring_interval_years: 1. / n,
                barrier_grid_spacing: ds,
            },
        )
    }
    #[test]
    fn averaged_projection_converges_to_gaussian_monitoring_dates() {
        // Independent transition-density quadrature with the final
        // truncated lognormal moment integrated analytically.
        for (n, value) in [
            (1., 3.219_954_990_331_741),
            (2., 2.680_340_516_126_929_4),
            (25., 1.490_823_421_402_947_9),
            (80., 1.268_094_366_565_419_2),
        ] {
            let x = up(0.25, n);
            let error = x.zfv_discrete_barrier_call_value - value;
            let raw = error - x.boundary_cell_averaging_correction;
            assert!(
                error.abs() < 0.004 && error.abs() < raw.abs(),
                "{n} {error} {raw}"
            );
            assert!(x.zfv_discrete_barrier_call_value > x.continuous_barrier_call_value);
            assert!(
                x.rannacher_gamma_stability_metric > 0. && x.rannacher_gamma_stability_metric <= 1.
            );
        }
        let x = up(0.25, 25.);
        assert!(
            x.boundary_cell_averaging_correction < up(0.5, 25.).boundary_cell_averaging_correction
        );
    }
    #[test]
    fn knocked_out_and_empty_payoff_intervals_have_no_boundary_correction() {
        for (s, k) in [(118., 100.), (100., 118.)] {
            let x = evaluate_zvan_forsyth_vetzal_penalty_pde_discrete_barrier(
                &ZvanForsythVetzalBarrierPdeSpec {
                    spot_price: s,
                    strike_price: k,
                    upper_knockout_barrier: 118.,
                    volatility: 0.24,
                    monitoring_interval_years: 0.04,
                    barrier_grid_spacing: 0.5,
                },
            );
            assert_eq!(x.zfv_discrete_barrier_call_value, 0.);
            assert_eq!(x.boundary_cell_averaging_correction, 0.);
            assert_eq!(x.continuous_barrier_call_value, 0.);
        }
    }
    fn down(h: f64, level: f64) -> FiglewskiGaoAdaptiveMeshBarrierMetrics<f64> {
        evaluate_figlewski_gao_adaptive_mesh_barrier_option(&FiglewskiGaoAdaptiveMeshBarrierSpec {
            spot_price: 100.,
            down_and_out_barrier: h,
            strike_price: 102.,
            volatility: 0.24,
            coarse_lattice_steps: 32.,
            adaptive_mesh_refinement_level: level,
        })
    }
    #[test]
    fn local_refinement_can_improve_or_worsen_the_absolute_error() {
        let y = down(99., 2.);
        assert!((y.continuous_barrier_benchmark_price - 1.094_343_042_396_768_6).abs() < 2e-12);
        assert!((y.coarse_lattice_barrier_price - 1.098_935_887_578_282_2).abs() < 2e-12);
        assert!((y.adaptive_mesh_barrier_price - 1.094_598_457_286_024_6).abs() < 2e-12);
        assert!(y.amm_nonlinearity_error_reduction > 0.);
        let z = down(88., 2.);
        assert!(z.amm_nonlinearity_error_reduction < 0.);
        let mid = down(99., 1.5);
        assert!(
            (mid.adaptive_mesh_barrier_price
                - (y.adaptive_mesh_barrier_price + down(99., 1.).adaptive_mesh_barrier_price)
                    * 0.5)
                .abs()
                < 1e-12
        );
        assert_eq!(down(100., 2.).adaptive_mesh_barrier_price, 0.);
    }
}
#[test]
fn short_expiry_cev_diffusion_resolves_the_terminal_strike() {
    use ql_ad::{Dual, Real};
    use ql_exotics::{
        DavydovLinetskyCevBarrierSpec,
        evaluate_davydov_linetsky_cev_eigenfunction_barrier_option as evaluate,
    };
    // β=−1, no drift. In the small-noise limit both walls are at
    // least 10,000 standard deviations away in arithmetic Brownian units.
    for (v, t) in [(0.2, 1e-8), (1e-20, 1.)] {
        let c = Dual::<1>::from_f64;
        let y = evaluate(&DavydovLinetskyCevBarrierSpec {
            spot_price_s0: c(100.),
            strike_price_k: c(100.),
            upper_knockout_barrier_u: c(120.),
            risk_free_rate_r: c(0.),
            local_volatility_at_spot_sigma0: Dual::variable(v, 0),
            cev_elasticity_beta: c(-1.),
            maturity_years_t: c(t),
        });
        let slope = 100. * (t / std::f64::consts::TAU).sqrt();
        let p = y.davydov_linetsky_cev_up_and_out_call_price;
        assert!((p.val / (slope * v) - 1.).abs() < 2e-6);
        assert!((p.d[0] / slope - 1.).abs() < 2e-6);
    }
}

#[test]
fn locked_floating_lookback_preserves_right_vega_at_zero_vol_atm() {
    use ql_ad::Dual2;
    use ql_exotics::{
        ContinuousPartialFloatingLookbackSpec, OptionType,
        price_continuous_partial_floating_lookback,
    };
    let c = Dual2::<1>::from_value;
    // Positive vol * sqrt(expiry) underflows to primal 0.0 while retaining active d1 = 1e-100.
    let vol = Dual2::variable(1e-250, 0);
    let expiry = c(1e-200);
    let expected_vega = (100.0 / std::f64::consts::TAU.sqrt()) * 1e-100;
    for option_type in [OptionType::Call, OptionType::Put] {
        let spec = ContinuousPartialFloatingLookbackSpec {
            option_type,
            spot: c(100.0),
            minmax: c(100.0),
            lambda: c(1.0),
            lookback_end: c(0.0),
            expiry,
            rate: c(0.0),
            div_yield: c(0.0),
            vol,
        };
        let p = price_continuous_partial_floating_lookback(&spec).unwrap();
        assert_eq!(p.val, 0.0);
        assert!(
            (p.d1[0] / expected_vega - 1.0).abs() < 1e-14,
            "{option_type:?} {p:?} vs {expected_vega:e}"
        );
        assert_eq!(p.d2[0][0], 0.0);
    }
    let itm_spec = ContinuousPartialFloatingLookbackSpec {
        option_type: OptionType::Call,
        spot: c(110.0),
        minmax: c(100.0),
        lambda: c(1.0),
        lookback_end: c(0.0),
        expiry,
        rate: c(0.0),
        div_yield: c(0.0),
        vol,
    };
    let itm = price_continuous_partial_floating_lookback(&itm_spec).unwrap();
    assert_eq!(itm.val, 10.0);
    assert_eq!(itm.d1[0], 0.0);
    assert_eq!(itm.d2[0][0], 0.0);
}
