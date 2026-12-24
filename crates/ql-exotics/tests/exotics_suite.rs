#[macro_use]
mod common;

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
        for scale in [1.0, 1e165] {
            s.notional = scale;
            for report in [
                try_price_worst_of_autocallable_aad(&s, 2, 2, 7).unwrap(),
                price_worst_of_autocallable_reverse_aad_typed(&s, 2, 2, 7).unwrap(),
            ] {
                assert!((report.stderr / scale - price_se).abs() < 1e-12);
                assert!((report.corr_cega_stderr[0][1] / scale - cega_se).abs() < 1e-12);
            }
        }
        s.notional = f64::MAX;
        assert!(try_price_worst_of_autocallable_aad(&s, 2, 2, 7).is_err());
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
        let fd_spot = (price_worst_of_autocallable(&up, 64, 7).unwrap()
            - price_worst_of_autocallable(&dn, 64, 7).unwrap())
            / (2.0 * h);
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
