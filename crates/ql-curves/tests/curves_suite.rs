use ql_ad::Real;
use ql_curves::*;
use ql_time::*;

#[test]
fn discount_short_end_log_linear_anchor() {
    let c = DiscountCurve::new(
        Date::from_ymd(2024, 1, 1).unwrap(),
        vec![1.0, 2.0],
        vec![0.95, 0.90],
    );
    assert!((c.discount_factor(0.5) - 0.95f64.sqrt()).abs() < 1e-12);
}

#[test]
fn curve_nan_and_zero_length_forward_boundaries() {
    let date = Date::from_ymd(2024, 1, 1).unwrap();
    let c = DiscountCurve::new(date, vec![1.0], vec![0.95]);
    assert!(c.discount_factor(f64::NAN).is_nan());
    let flat = FlatForwardCurve::new(date, 0.03);
    assert!((flat.forward_rate(date, date, DayCounter::Act365Fixed) - 0.03).abs() < 1e-14);
}

#[test]
fn hagan_west_rejects_non_finite_or_unbounded_grids() {
    let date = Date::from_ymd(2024, 1, 1).unwrap();
    let base = HaganWestMonotoneConvexBootstrapSpec {
        reference_date: date,
        pillar_times: vec![1.0, 2.0],
        par_swap_quotes: vec![0.03, 0.04],
        payment_frequency_per_year: 2,
        enforce_positivity: true,
        ameliorate_slopes: false,
        query_time: 1.0,
    };
    let mut nan = base.clone();
    nan.pillar_times[0] = f64::NAN;
    assert!(try_bootstrap_hagan_west_monotone_convex_curve(&nan).is_err());
    let mut non_monotone = base.clone();
    non_monotone.pillar_times = vec![2.0, 1.0];
    assert!(try_bootstrap_hagan_west_monotone_convex_curve(&non_monotone).is_err());
    let mut huge = base;
    huge.pillar_times = vec![1e12];
    huge.par_swap_quotes = vec![0.03];
    assert!(try_bootstrap_hagan_west_monotone_convex_curve(&huge).is_err());
}

#[test]
fn discounted_irs_uses_each_curves_own_reference_date() {
    use ql_ad::Dual2;
    let start = Date::from_ymd(2023, 1, 1).unwrap();
    let swap = IrsSwapInstrument {
        start,
        end: start.add_months(12, false),
        fixed_rate: 0.0,
        frequency: Frequency::Semiannual,
        day_counter: DayCounter::Thirty360Euro,
    };
    let p = Dual2::<1>::from_value;
    let d = Dual2::variable(0.92, 0);
    let projection = DiscountCurve::new(start, vec![0.5, 1.0], vec![p(0.99), p(0.91)]);
    let discount = DiscountCurve::new(
        start.add_months(-3, false),
        vec![0.25, 0.75, 1.25],
        vec![p(0.99), d, p(0.78)],
    );
    // Both payments fall exactly on discount pillars, three months past projection time.
    let expected = (d * (1.0 / 0.99 - 1.0) + 0.78 * (0.99 / 0.91 - 1.0)) / ((d + 0.78) * 0.5);
    let actual = swap.par_rate_with_discount(&projection, &discount);
    let explicit = DiscountedIrsMultiHelper::new(0, 1, swap)
        .with_curve_day_counter(DayCounter::Thirty360Euro)
        .par_rate(&projection, &discount);
    assert_eq!(actual, explicit);
    assert!((actual.val - expected.val).abs() < 1e-14);
    assert!((actual.d1[0] - expected.d1[0]).abs() < 1e-14);
    assert!((actual.d2[0][0] - expected.d2[0][0]).abs() < 1e-14);
}

#[test]
fn meeting_jump_bootstrap_needs_a_bounded_payment_grid_and_post_meeting_exposure() {
    let fit = |meeting, maturity| {
        CalibratedMeetingJumpOisCurve::bootstrap_from_ois_swaps(
            Date::EPOCH,
            0.015,
            &[meeting],
            &[maturity],
            &[0.04],
        )
    };
    for (meeting, maturity) in [(0.5, 0.5), (0.25, 10_001.0)] {
        assert!(matches!(
            fit(meeting, maturity),
            Err(BootstrapError::InvalidInput)
        ));
    }
    let calibrated = fit(0.25, 0.5).unwrap();
    let expected_jump = (0.02_f64.ln_1p() - 0.015 * 0.5) / 0.25;
    assert!((calibrated.curve.meeting_jumps[0] - expected_jump).abs() < 1e-13);
    assert!((calibrated.sensitivity.vjp(&[1.0])[0] - 2.0 / 1.02).abs() < 1e-12);
}

#[test]
fn multicurve_bootstrap_and_ift_par_dv01_gamma_parity() {
    let ref_date = Date::from_ymd(2024, 1, 1).unwrap();
    let ois_quotes = [0.04, 0.042, 0.045];
    let fwd_quotes = [0.045, 0.047, 0.050];

    let build_system = |oq: &[f64; 3], fq: &[f64; 3]| {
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

        let irs = vec![
            IrsSwapInstrument {
                start: ref_date,
                end: ref_date.add_days(365),
                fixed_rate: fq[0],
                frequency: Frequency::Annual,
                day_counter: DayCounter::Act365Fixed,
            },
            IrsSwapInstrument {
                start: ref_date,
                end: ref_date.add_days(365 * 2),
                fixed_rate: fq[1],
                frequency: Frequency::Annual,
                day_counter: DayCounter::Act365Fixed,
            },
            IrsSwapInstrument {
                start: ref_date,
                end: ref_date.add_days(365 * 3),
                fixed_rate: fq[2],
                frequency: Frequency::Annual,
                day_counter: DayCounter::Act365Fixed,
            },
        ];
        let sys =
            CalibratedCurveSystem::from_multicurve_helpers(ref_date, &ois_helpers, &irs).unwrap();
        for h in ois_helpers {
            assert!(h.residual_curve(&sys.curves[0]).abs() < 1e-12);
        }
        for h in &irs {
            assert!(
                h.residual_with_discount(&sys.curves[1], &sys.curves[0])
                    .abs()
                    < 1e-12
            );
        }
        sys
    };

    let sys = build_system(&ois_quotes, &fwd_quotes);
    let times = vec![1.0, 2.0, 3.0];

    let price_swap = |params: &[ql_ad::TapeVar<f64>]| {
        let ois_c = DiscountCurve::new(ref_date, times.clone(), params[0..3].to_vec());
        let fwd_c = DiscountCurve::new(ref_date, times.clone(), params[3..6].to_vec());
        let mut npv = ql_ad::TapeVar::from_f64(0.0);
        for i in 1..=3 {
            let t = i as f64;
            let t_prev = (i - 1) as f64;
            let df = ois_c.discount_factor(t);
            let fwd = fwd_c.discount_factor(t_prev) / fwd_c.discount_factor(t) - 1.0;
            npv += (fwd - 0.048) * df * 1_000_000.0;
        }
        npv
    };

    let (_base_npv, dv01, gamma) = sys.value_par_dv01_and_gamma(price_swap);
    assert_eq!(dv01.len(), 6);
    assert_eq!(gamma.nrows(), 6);
    assert!(gamma.norm() > 1.0);

    let bump = 1e-5;
    for idx in 0..6 {
        let mut oq_p = ois_quotes;
        let mut fq_p = fwd_quotes;
        let mut oq_m = ois_quotes;
        let mut fq_m = fwd_quotes;
        if idx < 3 {
            oq_p[idx] += bump;
            oq_m[idx] -= bump;
        } else {
            fq_p[idx - 3] += bump;
            fq_m[idx - 3] -= bump;
        }
        let sys_p = build_system(&oq_p, &fq_p);
        let sys_m = build_system(&oq_m, &fq_m);
        let (vp, _) = sys_p.value_and_par_dv01(price_swap);
        let (vm, _) = sys_m.value_and_par_dv01(price_swap);
        let fd_dv01 = (vp - vm) / (2.0 * bump);
        assert!(
            (dv01[idx] - fd_dv01).abs() < 1e-2,
            "idx {idx}: ift={} fd={}",
            dv01[idx],
            fd_dv01
        );
    }
}

#[test]
fn market_context_ad_preserves_custom_and_named_curves() {
    use std::sync::Arc;
    let date = Date::from_ymd(2024, 1, 1).unwrap();
    let curve = DiscountCurve::new(date, vec![1.0, 2.0], vec![0.97, 0.93]);
    let context = MarketContext::new()
        .with_reference_date(date)
        .with_discount_curve(DiscountCurveId::Custom(7), curve.clone())
        .with_forward_curve(ForwardIndexId::Custom(11), curve)
        .with_discount("DeskCurve", Arc::new(FlatForwardCurve::new(date, 0.03)));
    let _guard = ql_ad::TapeScope::guard();
    let ad = context.to_ad();
    assert!(ad.discount("custom(7)").is_some());
    assert!(ad.forward("CUSTOM(11)").is_some());
    assert!(ad.discount("deskcurve").is_some());
    let typed = ad
        .discount_curve(DiscountCurveId::Custom(7))
        .expect("typed custom curve");
    let node = typed.discounts[0];
    let output = ad
        .discount("Custom(7)")
        .expect("named typed curve")
        .discount_factor(1.0);
    assert!(output.val() > 0.0);
    let gradient = ql_ad::TapeScope::gradient_from(output).gradient(node);
    assert!(gradient.abs() > 1e-12, "typed curve gradient was detached");
}

#[test]
fn single_curve_swap_residual_schedule_and_ad_equivalence() {
    use ql_ad::Dual2;
    let reference = Date::from_ymd(2024, 1, 2).unwrap();
    for frequency in [Frequency::Annual, Frequency::Semiannual] {
        for dc in [DayCounter::Act365Fixed, DayCounter::Act360] {
            for (start_days, end_days) in [(0, 730), (91, 800), (0, 0), (10, 0)] {
                let start = reference.add_days(start_days);
                let end = reference.add_days(end_days);
                let ois = OisSwapInstrument {
                    start,
                    end,
                    fixed_rate: 0.02,
                    frequency,
                    day_counter: dc.clone(),
                };
                let irs = IrsSwapInstrument {
                    start,
                    end,
                    fixed_rate: 0.02,
                    frequency,
                    day_counter: dc.clone(),
                };
                for rate in [-0.02, 0.0, 0.03, f64::NAN] {
                    let curve = FlatForwardCurve::new(reference, rate);
                    let a = ois.residual(&curve);
                    let b = irs.residual(&curve);
                    assert!(a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan()));
                    if start < end && rate.is_finite() {
                        let curve_ad =
                            FlatForwardCurve::new(reference, Dual2::<1>::variable(rate, 0));
                        let ad = ois.residual(&curve_ad);
                        assert_eq!(ad, irs.residual(&curve_ad));
                        let h = 1e-5;
                        let up = ois.residual(&FlatForwardCurve::new(reference, rate + h));
                        let dn = ois.residual(&FlatForwardCurve::new(reference, rate - h));
                        assert!((ad.d1[0] - (up - dn) / (2.0 * h)).abs() < 1e-8);
                        assert!((ad.d2[0][0] - (up + dn - 2.0 * a) / (h * h)).abs() < 1e-5);
                    } else if start == end || rate.is_nan() || rate == 0.0 {
                        assert!(a.is_nan());
                    } else {
                        assert!(a.is_infinite());
                        assert_eq!(a.is_sign_negative(), rate > 0.0);
                    }
                }
            }
        }
    }
}

#[test]
fn discount_curve_exposes_integration_knots() {
    let reference = Date::from_ymd(2024, 1, 2).unwrap();
    let curve = DiscountCurve::new(reference, vec![1.0, 3.0], vec![0.98, 0.91]);
    assert_eq!(curve.integration_knots(), &[1.0, 3.0]);
    let slice = DiscountCurveSlice::new(reference, &curve.times, &curve.discounts);
    assert_eq!(slice.integration_knots(), &[1.0, 3.0]);
}

mod analytic_gamma {
    use super::*;
    use nalgebra::DMatrix;
    use ql_ad::{Dual2, TapeScope, TapeVar};
    use std::cell::Cell;

    fn price<T: Real>(p: &[T]) -> T {
        (p[0] * p[1]).exp() * 0.25 + p[0] / p[2] + p[1].pow(p[2]) + (p[0] - p[2]).norm_cdf()
    }

    fn assert_jet<const N: usize>(actual: (f64, Vec<f64>, DMatrix<f64>), expected: Dual2<N>) {
        let (value, gradient, gamma) = actual;
        assert!((value - expected.val).abs() < 1e-13);
        assert_eq!(gradient.len(), N);
        assert_eq!(gamma.shape(), (N, N));
        for (i, &g) in gradient.iter().enumerate() {
            assert!((g - expected.d1[i]).abs() < 1e-13, "gradient[{i}]");
            for (j, &h) in expected.d2[i].iter().enumerate() {
                assert!(
                    (gamma[(i, j)] - h).abs() < 1e-13,
                    "gamma[{i}][{j}]: {} != {h}",
                    gamma[(i, j)]
                );
            }
        }
    }

    #[test]
    fn quote_gamma_uses_one_unbumped_pricer_call_and_restores_outer_tape() {
        let parameters = [0.8, 0.6, 1.1];
        let jacobian = DMatrix::from_row_slice(3, 2, &[0.7, -0.2, 0.1, 0.6, -0.3, 0.4]);
        let j_theta =
            DMatrix::from_row_slice(3, 3, &[2.0, 0.3, 0.1, 0.1, 1.5, -0.2, 0.0, 0.4, 1.2]);
        let j_q = -&j_theta * &jacobian;
        let system = CalibratedCurveSystem::new(
            parameters.to_vec(),
            vec![0.01, 0.02],
            j_theta,
            j_q,
            Vec::new(),
        );
        let seeded: Vec<Dual2<2>> = parameters
            .iter()
            .enumerate()
            .map(|(i, &val)| Dual2 {
                val,
                d1: [jacobian[(i, 0)], jacobian[(i, 1)]],
                d2: [[0.0; 2]; 2],
            })
            .collect();

        let _outer = TapeScope::guard();
        let outer_var = TapeScope::with_active(|t| t.input(2.0));
        let calls = Cell::new(0);
        let actual = system.value_par_dv01_and_gamma(|p| {
            calls.set(calls.get() + 1);
            assert_eq!(calls.get(), 1, "pricer was replayed");
            assert!(TapeScope::with_active(|t| t.hessian_enabled()));
            for (p, value) in p.iter().zip(parameters) {
                assert_eq!(p.val, value, "pillar was bumped");
            }
            price(p)
        });
        assert_eq!(calls.get(), 1);
        assert_jet(actual, price(&seeded));

        assert_jet(
            system.value_par_dv01_and_gamma(|_| TapeVar::from_f64(7.0)),
            Dual2::<2>::from_value(7.0),
        );
        assert!(
            std::panic::catch_unwind(|| {
                system.value_par_dv01_and_gamma(|_| panic!("pricer failed"))
            })
            .is_err()
        );
        assert_eq!(TapeScope::with_active(|t| t.tape_id), outer_var.tape_id);
        assert_eq!(
            TapeScope::gradient_from(outer_var * outer_var).gradient(outer_var),
            4.0
        );
    }

    #[test]
    fn calibrated_quote_gamma_matches_closed_form_dual2_bootstrap() {
        let reference = Date::from_ymd(2025, 1, 1).unwrap();
        for quotes in [[0.02, 0.03, 0.04], [0.0; 3]] {
            let deposit = DepositInstrument::new(
                reference,
                reference.add_days(365),
                quotes[0],
                DayCounter::Act365Fixed,
            );
            let swaps = [2, 3].map(|years| OisSwapInstrument {
                start: reference,
                end: reference.add_days(365 * years),
                fixed_rate: quotes[years as usize - 1],
                frequency: Frequency::Annual,
                day_counter: DayCounter::Act365Fixed,
            });
            let helpers: [&dyn SingleCurveHelper; 3] = [&deposit, &swaps[0], &swaps[1]];
            let system =
                CalibratedCurveSystem::from_single_curve_helpers(reference, &helpers).unwrap();
            let q: [Dual2<3>; 3] = std::array::from_fn(|i| Dual2::variable(quotes[i], i));
            let d0 = 1.0 / (q[0] + 1.0);
            let d1 = (1.0 - q[1] * d0) / (q[1] + 1.0);
            let d2 = (1.0 - q[2] * (d0 + d1)) / (q[2] + 1.0);
            let discounts = [d0, d1, d2];
            for nonlinear in [false, true] {
                let calls = Cell::new(0);
                let actual = system.value_par_dv01_and_gamma(|p| {
                    calls.set(calls.get() + 1);
                    assert_eq!(calls.get(), 1, "pricer was replayed");
                    if nonlinear { price(p) } else { p[2] }
                });
                let expected = if nonlinear { price(&discounts) } else { d2 };
                assert_jet(actual, expected);
            }
        }
    }
}

#[test]
fn short_end_zero_rate_has_the_pillar_quote_jet() {
    use ql_ad::Dual2;
    let date = Date::from_ymd(2024, 1, 1).unwrap();
    let q = Dual2::<1>::variable(0.03, 0);
    let curve = DiscountCurve::new(date, vec![2.0], vec![(-q * 2.0).exp()]);
    for t in [0.0, f64::from_bits(1), 1e-14, 1e-10, 0.5] {
        let z = curve.zero_rate(t);
        assert!((z.val - 0.03).abs() < 2e-16);
        assert!((z.d1[0] - 1.0).abs() < 2e-15);
        assert!(z.d2[0][0].abs() < 1e-14);
    }
    assert_eq!(curve.discount_factor(-1.0).val, 1.0);
}

#[test]
fn log_linear_zero_rates_and_sensitivities_survive_discount_rounding() {
    use ql_ad::Dual2;
    for (unit, first, last, t) in [
        (1., 1_f64, 1_f64.next_down(), 1.5),
        (1e-16, 1., 1_f64.next_down(), 1.5e-16),
        (1., 0.9, 0.8, 10_000.),
        (1., 1.1, 1.3, 10_000.),
    ] {
        let curve = DiscountCurve::new(
            Date::EPOCH,
            vec![unit, 2. * unit],
            vec![Dual2::<1>::from_value(first), Dual2::variable(last, 0)],
        );
        // D(t) = first^(1-w) last^w can round to one, zero or infinity.
        let w = (t - unit) / unit;
        let z = curve.zero_rate(t);
        for (got, expected) in [
            (z.val, -((1. - w) * first.ln() + w * last.ln()) / t),
            (z.d1[0], -w / (last * t)),
            (z.d2[0][0], w / (last * last * t)),
        ] {
            assert!(
                (got - expected).abs() <= 1e-14 * expected.abs(),
                "{got} vs {expected}"
            );
        }
    }
}

#[test]
fn rkhs_scaled_live_solve_reuses_quote_rhs_without_frozen_pivots() {
    use ql_ad::Dual2;
    for scale in [1.0, 1e-8, 1e8] {
        let q = Dual2::<2>::variable(0.04, 0);
        let alpha = Dual2::variable(0.1, 1);
        let c = Dual2::from_value;
        let spec = FilipovicRkhsYieldCurveSpec {
            cashflow_times: vec![c(1.0)],
            instrument_cashflow_matrix: vec![vec![c(scale)]],
            instrument_dirty_prices: vec![(-q).exp() * scale],
            decay_alpha: alpha,
            ridge_penalty_lambda: c(0.0),
            query_times: vec![c(1.0)],
        };
        let out = try_calibrate_filipovic_rkhs_smooth_yield_curve(&spec).unwrap();
        let rate = out.query_zero_rates[0];
        assert!((rate.val - 0.04).abs() < 2e-15);
        assert!((rate.d1[0] - 1.0).abs() < 2e-14);
        assert!(rate.d1[1].abs() < 2e-14);
        for row in rate.d2 {
            for x in row {
                assert!(x.abs() < 2e-12);
            }
        }
        let mut singular = spec;
        singular
            .instrument_cashflow_matrix
            .push(singular.instrument_cashflow_matrix[0].clone());
        singular
            .instrument_dirty_prices
            .push(singular.instrument_dirty_prices[0]);
        assert!(try_calibrate_filipovic_rkhs_smooth_yield_curve(&singular).is_err());
    }
}

#[test]
fn hagan_west_coupled_ift_dual_dual2_tape_and_convergence_guard() {
    use ql_ad::{Dual, Dual2, Real, TapeScope, TapeVar};
    let ref_date = Date::from_ymd(2024, 1, 2).unwrap();
    let pillars = vec![1.0, 5.0, 10.0, 20.0, 30.0];
    let quotes = [0.020, 0.045, 0.025, 0.055, 0.030];

    for ameliorate in [false, true] {
        let eval_f64 = |q: [f64; 5]| -> Vec<f64> {
            try_bootstrap_hagan_west_monotone_convex_curve(&HaganWestMonotoneConvexBootstrapSpec {
                reference_date: ref_date,
                pillar_times: pillars.clone(),
                par_swap_quotes: q.to_vec(),
                payment_frequency_per_year: 4,
                enforce_positivity: true,
                ameliorate_slopes: ameliorate,
                query_time: 7.5,
            })
            .unwrap()
            .calibrated_zero_rates
        };

        let d1_quotes: Vec<Dual<5>> = (0..5).map(|i| Dual::variable(quotes[i], i)).collect();
        let d1_rep =
            try_bootstrap_hagan_west_monotone_convex_curve(&HaganWestMonotoneConvexBootstrapSpec {
                reference_date: ref_date,
                pillar_times: pillars.clone(),
                par_swap_quotes: d1_quotes,
                payment_frequency_per_year: 4,
                enforce_positivity: true,
                ameliorate_slopes: ameliorate,
                query_time: 7.5,
            })
            .unwrap();
        assert!(d1_rep.max_par_swap_residual.val() < 1e-12);

        let d2_quotes: Vec<Dual2<5>> = (0..5).map(|i| Dual2::variable(quotes[i], i)).collect();
        let d2_rep =
            try_bootstrap_hagan_west_monotone_convex_curve(&HaganWestMonotoneConvexBootstrapSpec {
                reference_date: ref_date,
                pillar_times: pillars.clone(),
                par_swap_quotes: d2_quotes,
                payment_frequency_per_year: 4,
                enforce_positivity: true,
                ameliorate_slopes: ameliorate,
                query_time: 7.5,
            })
            .unwrap();

        let h = 1e-4_f64;
        let base = eval_f64(quotes);
        for j in 0..5 {
            let mut qp = quotes;
            let mut qm = quotes;
            let mut qp2 = quotes;
            let mut qm2 = quotes;
            qp[j] += h;
            qm[j] -= h;
            qp2[j] += 2.0 * h;
            qm2[j] -= 2.0 * h;
            let rp = eval_f64(qp);
            let rm = eval_f64(qm);
            let rp2 = eval_f64(qp2);
            let rm2 = eval_f64(qm2);
            for i in 0..5 {
                let fd1 = (-rp2[i] + 8.0 * rp[i] - 8.0 * rm[i] + rm2[i]) / (12.0 * h);
                let fd2 = (-rp2[i] + 16.0 * rp[i] - 30.0 * base[i] + 16.0 * rm[i] - rm2[i])
                    / (12.0 * h * h);
                assert!(
                    (d1_rep.calibrated_zero_rates[i].d[j] - fd1).abs() < 1e-7 * fd1.abs().max(1.0),
                    "ameliorate={ameliorate} dr[{i}]/dq[{j}]: ad={} fd={fd1}",
                    d1_rep.calibrated_zero_rates[i].d[j]
                );
                assert!(
                    (d2_rep.calibrated_zero_rates[i].d2[j][j] - fd2).abs()
                        < 1e-4 * fd2.abs().max(1e-2),
                    "ameliorate={ameliorate} d2r[{i}]/dq[{j}]^2: ad={} fd={fd2}",
                    d2_rep.calibrated_zero_rates[i].d2[j][j]
                );
            }
        }
        assert!(
            d1_rep.calibrated_zero_rates[0].d[2].abs() > 1e-8,
            "super-diagonal coupling dr[0]/dq[2] must be nonzero"
        );

        // Reverse-mode TapeVar gradient matches Dual<5> exactly
        let guard = TapeScope::guard();
        let tv_quotes: Vec<TapeVar> = quotes
            .iter()
            .map(|&q| TapeScope::with_active(|t| t.input(q)))
            .collect();
        let tv_rep =
            try_bootstrap_hagan_west_monotone_convex_curve(&HaganWestMonotoneConvexBootstrapSpec {
                reference_date: ref_date,
                pillar_times: pillars.clone(),
                par_swap_quotes: tv_quotes.clone(),
                payment_frequency_per_year: 4,
                enforce_positivity: true,
                ameliorate_slopes: ameliorate,
                query_time: 7.5,
            })
            .unwrap();
        let adj = TapeScope::gradient_from(tv_rep.calibrated_zero_rates[0]);
        for j in 0..5 {
            assert!(
                (adj.gradient(tv_quotes[j]) - d1_rep.calibrated_zero_rates[0].d[j]).abs() < 1e-11
            );
        }
        if let Some(mut tape) = guard.stop() {
            tape.clear();
        }
    }

    // Diverged / infeasible quotes are rejected and roll back TapeScope nodes cleanly.
    let guard = TapeScope::guard();
    let bad_quotes: Vec<TapeVar> = [0.05, 5.0, 0.05]
        .iter()
        .map(|&q| TapeScope::with_active(|t| t.input(q)))
        .collect();
    let len_before = TapeScope::with_active(|t| t.len());
    let err =
        try_bootstrap_hagan_west_monotone_convex_curve(&HaganWestMonotoneConvexBootstrapSpec {
            reference_date: ref_date,
            pillar_times: vec![1.0, 2.0, 3.0],
            par_swap_quotes: bad_quotes,
            payment_frequency_per_year: 1,
            enforce_positivity: true,
            ameliorate_slopes: false,
            query_time: 1.5,
        });
    assert!(err.is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), len_before);
    if let Some(mut tape) = guard.stop() {
        tape.clear();
    }
}

#[test]
fn short_end_zero_rate_limits_hagan_west_4region_and_nss_small_u() {
    use ql_ad::Dual;
    let ref_date = Date::from_ymd(2024, 1, 2).unwrap();

    // MonotoneConvexZeroCurve & MeetingDateJumpOisCurve t -> 0 limit with AD derivatives
    let mc = MonotoneConvexZeroCurve::new(
        ref_date,
        vec![1.0, 2.0, 5.0],
        vec![
            Dual::<1>::variable(0.05, 0),
            Dual::from_value(0.052),
            Dual::from_value(0.055),
        ],
    );
    let mc_z0 = mc.zero_rate(0.0);
    let mc_zeps = mc.zero_rate(1e-11);
    assert!((mc_z0.val - mc.nodal_forwards[0].val).abs() < 1e-15);
    assert!((mc_z0.d[0] - mc.nodal_forwards[0].d[0]).abs() < 1e-15);
    assert!((mc_z0.val - mc_zeps.val).abs() < 1e-9);
    assert!((mc_z0.d[0] - mc_zeps.d[0]).abs() < 1e-9);

    let ois = MeetingDateJumpOisCurve {
        reference_date: ref_date,
        meeting_times: vec![0.25, 0.5],
        initial_rate: Dual::<1>::variable(0.045, 0),
        meeting_jumps: vec![Dual::from_value(0.0025), Dual::from_value(-0.0025)],
    };
    let ois_z0 = ois.zero_rate(0.0);
    assert!((ois_z0.val - 0.045).abs() < 1e-15);
    assert!((ois_z0.d[0] - 1.0).abs() < 1e-15);

    // Standalone Hagan-West 4-region monotonicity and positivity clamping + t=0 limit
    let rep =
        evaluate_hagan_west_monotone_convex_forward_curve(&HaganWestMonotoneConvexCurveSpec {
            knot_tenors: [0.0, 1.0, 2.0, 3.0],
            discrete_forwards: [0.01, 0.02, 0.10],
            eval_tenor: 10.0 / 9.0,
        });
    assert!(
        rep.eval_instantaneous_forward >= rep.knot_instantaneous_forward_1 - 1e-15,
        "non-monotone dip: {} < {}",
        rep.eval_instantaneous_forward,
        rep.knot_instantaneous_forward_1
    );
    assert!(rep.cell_average_conservation_error < 1e-14);

    let interp =
        evaluate_hagan_west_monotone_convex_forward_interpolation(&HaganWestMonotoneConvexSpec {
            interval_start_years_t0: 1.0,
            interval_end_years_t1: 2.0,
            target_maturity_years_t: 1.5,
            start_zero_rate_r0: 0.04,
            previous_discrete_forward_f_prev: 0.08,
            current_discrete_forward_f_curr: 0.01,
            next_discrete_forward_f_next: 0.08,
            node_blending_weight_w: 0.5,
        });
    assert!(
        interp.instantaneous_forward_rate >= 0.0,
        "negative forward: {}",
        interp.instantaneous_forward_rate
    );
    let interp_t0 =
        evaluate_hagan_west_monotone_convex_forward_interpolation(&HaganWestMonotoneConvexSpec {
            interval_start_years_t0: 0.0,
            interval_end_years_t1: 1.0,
            target_maturity_years_t: 0.0,
            start_zero_rate_r0: 0.0,
            previous_discrete_forward_f_prev: 0.03,
            current_discrete_forward_f_curr: 0.04,
            next_discrete_forward_f_next: 0.05,
            node_blending_weight_w: 0.5,
        });
    assert!(interp_t0.interpolated_zero_rate.is_finite());
    assert!(
        (interp_t0.interpolated_zero_rate - interp_t0.instantaneous_forward_rate).abs() < 1e-15
    );

    // NSS / Svensson small-u limit approaches exact beta0 + beta1 without clamp collapse
    let nss =
        evaluate_brigo_tuckman_nss_and_key_rate_durations(&BrigoTuckmanNssKeyRateDurationSpec {
            beta0_level: 0.04,
            beta1_slope: -0.015,
            beta2_hump1: 0.01,
            beta3_hump2: 0.005,
            tau1_decay: 200.0,
            tau2_decay: 5.0,
            eval_maturity: 1.5e-6,
            cashflow_weights_2y_5y_10y: [0.3, 0.4, 0.3],
        });
    assert!(
        (nss.nss_zero_yield_at_eval - 0.025).abs() < 1e-7,
        "small-u NSS zero yield={}",
        nss.nss_zero_yield_at_eval
    );
    assert!(
        nss.forward_zero_differential_error < 1e-7,
        "diff_err={}",
        nss.forward_zero_differential_error
    );

    // Monthly swap starting Jan 31 anchors coupon dates to start without EOM drift
    let start = Date::from_ymd(2024, 1, 31).unwrap();
    let end = Date::from_ymd(2024, 5, 31).unwrap();
    let flat = FlatForwardCurve::new(start, 0.04);
    let swap = OisSwapInstrument {
        start,
        end,
        fixed_rate: 0.04,
        frequency: ql_time::Frequency::Monthly,
        day_counter: DayCounter::Act365Fixed,
    };
    let par = swap.par_rate(&flat);
    let expected_dates = [
        Date::from_ymd(2024, 1, 31).unwrap(),
        Date::from_ymd(2024, 2, 29).unwrap(),
        Date::from_ymd(2024, 3, 31).unwrap(),
        Date::from_ymd(2024, 4, 30).unwrap(),
        Date::from_ymd(2024, 5, 31).unwrap(),
    ];
    let mut ann = 0.0;
    for w in expected_dates.windows(2) {
        let tau = DayCounter::Act365Fixed.year_fraction(w[0], w[1], None, None);
        let t = DayCounter::Act365Fixed.year_fraction(start, w[1], None, None);
        ann += flat.discount_factor(t) * tau;
    }
    let expected_par = (1.0
        - flat.discount_factor(DayCounter::Act365Fixed.year_fraction(start, end, None, None)))
        / ann;
    assert!(
        (par - expected_par).abs() < 1e-15,
        "par={par} expected={expected_par}"
    );
}

#[test]
fn hagan_west_flat_dual2_ameliorate_slopes_and_multicurve_eom_parity() {
    use ql_ad::Dual2;
    let ref_date = Date::from_ymd(2024, 1, 2).unwrap();

    // Near-zero opposite-sign endpoints in Hagan-West 4-region avoid 1/(g1 - g0) AD blow-up.
    let g0 = Dual2::<1> {
        val: 1e-16,
        d1: [1.0],
        d2: [[0.5]],
    };
    let g1 = Dual2::<1> {
        val: -3e-16,
        d1: [-2.0],
        d2: [[-1.0]],
    };
    let (g_val, g_int) = hagan_west_4region_g_and_int(g0, g1, Dual2::from_value(0.5));
    assert_eq!(g_val, Dual2::zero());
    assert_eq!(g_int, Dual2::zero());

    // Flat Hagan-West bootstrap Dual2 parallel shift matches central FD.
    let eval_flat_hw = |q: f64| {
        bootstrap_hagan_west_monotone_convex_curve(&HaganWestMonotoneConvexBootstrapSpec {
            reference_date: ref_date,
            pillar_times: vec![1.0, 2.0, 3.0],
            par_swap_quotes: vec![q, q, q],
            payment_frequency_per_year: 2,
            enforce_positivity: true,
            ameliorate_slopes: false,
            query_time: 1.5,
        })
    };
    let q0 = 0.04;
    let q_ad = Dual2::<1>::variable(q0, 0);
    let rep_d2 =
        bootstrap_hagan_west_monotone_convex_curve(&HaganWestMonotoneConvexBootstrapSpec {
            reference_date: ref_date,
            pillar_times: vec![1.0, 2.0, 3.0],
            par_swap_quotes: vec![q_ad, q_ad, q_ad],
            payment_frequency_per_year: 2,
            enforce_positivity: true,
            ameliorate_slopes: false,
            query_time: 1.5,
        });
    assert!(rep_d2.query_discount_factor.all_lanes_finite());
    assert!(rep_d2.query_instantaneous_forward.all_lanes_finite());
    let h = 1e-5;
    let rp = eval_flat_hw(q0 + h);
    let r0 = eval_flat_hw(q0);
    let rm = eval_flat_hw(q0 - h);
    let fd_df1 = (rp.query_discount_factor - rm.query_discount_factor) / (2.0 * h);
    let fd_df2 = (rp.query_discount_factor - 2.0 * r0.query_discount_factor
        + rm.query_discount_factor)
        / (h * h);
    let fd_f1 = (rp.query_instantaneous_forward - rm.query_instantaneous_forward) / (2.0 * h);
    let fd_f2 = (rp.query_instantaneous_forward - 2.0 * r0.query_instantaneous_forward
        + rm.query_instantaneous_forward)
        / (h * h);
    assert!((rep_d2.query_discount_factor.d1[0] - fd_df1).abs() < 1e-9);
    assert!((rep_d2.query_discount_factor.d2[0][0] - fd_df2).abs() < 1e-6);
    assert!((rep_d2.query_instantaneous_forward.d1[0] - fd_f1).abs() < 1e-9);
    assert!((rep_d2.query_instantaneous_forward.d2[0][0] - fd_f2).abs() < 1e-6);

    // Constant 4% MonotoneConvexZeroCurve with ameliorate_slopes = true stays flat 0.04 everywhere.
    for enforce_positivity in [true, false] {
        let flat_mc = MonotoneConvexZeroCurve::with_options(
            ref_date,
            vec![1.0, 2.0, 5.0, 10.0],
            vec![0.04; 4],
            enforce_positivity,
            true,
        );
        for &nf in &flat_mc.nodal_forwards {
            assert!((nf - 0.04).abs() < 1e-15, "nodal_forward={nf}");
        }
        for &t in &[0.0, 0.25, 0.5, 1.0, 1.5, 3.5, 7.5, 10.0] {
            assert!(
                (flat_mc.instantaneous_forward(t) - 0.04).abs() < 1e-15,
                "fwd({t})={}",
                flat_mc.instantaneous_forward(t)
            );
            assert!(
                (flat_mc.zero_rate(t) - 0.04).abs() < 1e-15,
                "zero({t})={}",
                flat_mc.zero_rate(t)
            );
        }
    }

    // DiscountedIrsMultiHelper & TenorBasisMultiHelper EOM 2024-08-31 -> 2025-08-31 parity.
    let start = Date::from_ymd(2024, 8, 31).unwrap();
    let end = Date::from_ymd(2025, 8, 31).unwrap();
    let dc = DayCounter::Act365Fixed;
    let disc = DiscountCurve::new(
        start,
        vec![0.25, 0.5, 0.75, 1.0, 2.0],
        vec![
            (-0.030 * 0.25_f64).exp(),
            (-0.032 * 0.50_f64).exp(),
            (-0.034 * 0.75_f64).exp(),
            (-0.036 * 1.00_f64).exp(),
            (-0.040 * 2.00_f64).exp(),
        ],
    );
    let proj = DiscountCurve::new(
        start,
        vec![0.25, 0.5, 0.75, 1.0, 2.0],
        vec![
            (-0.035 * 0.25_f64).exp(),
            (-0.038 * 0.50_f64).exp(),
            (-0.041 * 0.75_f64).exp(),
            (-0.044 * 1.00_f64).exp(),
            (-0.048 * 2.00_f64).exp(),
        ],
    );
    let irs = IrsSwapInstrument {
        start,
        end,
        fixed_rate: 0.04,
        frequency: Frequency::Semiannual,
        day_counter: dc.clone(),
    };
    let irs_helper = DiscountedIrsMultiHelper::new(1, 0, irs.clone())
        .with_float_leg(Frequency::Semiannual, dc.clone());
    let helper_rate = irs_helper.par_rate(&proj, &disc);
    let base_rate = irs.par_rate_with_discount(&proj, &disc);
    assert!(
        (helper_rate - base_rate).abs() < 1e-15,
        "helper_rate={helper_rate} base_rate={base_rate}"
    );
    let semi_dates = [
        Date::from_ymd(2024, 8, 31).unwrap(),
        Date::from_ymd(2025, 2, 28).unwrap(),
        Date::from_ymd(2025, 8, 31).unwrap(),
    ];
    let qtr_dates = [
        Date::from_ymd(2024, 8, 31).unwrap(),
        Date::from_ymd(2024, 11, 30).unwrap(),
        Date::from_ymd(2025, 2, 28).unwrap(),
        Date::from_ymd(2025, 5, 31).unwrap(),
        Date::from_ymd(2025, 8, 31).unwrap(),
    ];
    let mut manual_flt = 0.0;
    let mut manual_ann = 0.0;
    for w in semi_dates.windows(2) {
        let t1 = dc.year_fraction(start, w[0], None, None);
        let t2 = dc.year_fraction(start, w[1], None, None);
        let tau = dc.year_fraction(w[0], w[1], None, None);
        let p_disc = disc.discount_factor(t2);
        manual_flt += (proj.discount_factor(t1) / proj.discount_factor(t2) - 1.0) * p_disc;
        manual_ann += p_disc * tau;
    }
    assert!((helper_rate - manual_flt / manual_ann).abs() < 1e-15);

    let basis = TenorBasisMultiHelper::new(
        1,
        0,
        1,
        0,
        start,
        end,
        Frequency::Quarterly,
        Frequency::Semiannual,
        0.0,
        dc.clone(),
    );
    let mut pv_a = 0.0;
    for w in qtr_dates.windows(2) {
        let t1 = dc.year_fraction(start, w[0], None, None);
        let t2 = dc.year_fraction(start, w[1], None, None);
        let p_disc = disc.discount_factor(t2);
        pv_a += (disc.discount_factor(t1) / disc.discount_factor(t2) - 1.0) * p_disc;
    }
    let expected_spread = (pv_a - manual_flt) / manual_ann;
    let actual_spread = basis.par_spread(&disc, &proj, &disc);
    assert!(
        (actual_spread - expected_spread).abs() < 1e-15,
        "actual_spread={actual_spread} expected_spread={expected_spread}"
    );
}

#[test]
fn brigo_mercurio_rebonato_hagan_convexity_uses_period_accrual_tau_and_ad() {
    use ql_ad::{Dual2, Real, TapeScope, TapeVar};

    let build_spec =
        |n: usize, tau: f64, rate: f64, vol: f64| -> BrigoMercurioRebonatoCmsSpec<f64> {
            let mut fixing_tenors = Vec::with_capacity(n);
            let mut accrual_taus = Vec::with_capacity(n);
            let mut forward_rates = Vec::with_capacity(n);
            let mut discount_factors = Vec::with_capacity(n);
            let mut forward_vols = Vec::with_capacity(n);
            for i in 0..n {
                let t_start = 1.0 + i as f64 * tau;
                let t_end = t_start + tau;
                fixing_tenors.push(t_start);
                accrual_taus.push(tau);
                forward_rates.push(rate);
                discount_factors.push((-rate * t_end).exp());
                forward_vols.push(vol);
            }
            BrigoMercurioRebonatoCmsSpec {
                fixing_tenors,
                accrual_taus,
                forward_rates,
                discount_factors,
                forward_vols,
                corr_decay_beta: 0.1,
                option_expiry: 1.0,
                swaption_strike: rate,
            }
        };

    let analytic_ratio = |n: usize, tau: f64, x: f64| -> f64 {
        let nf = n as f64;
        let u = 1.0 + tau * x;
        let p_neg_n = u.powf(-nf);
        let p_neg_n1 = p_neg_n / u;
        let p_neg_n2 = p_neg_n1 / u;
        let g = (1.0 - p_neg_n) / x;
        let gp = (nf * tau * p_neg_n1 - g) / x;
        let gpp = -(nf * (nf + 1.0) * tau * tau * p_neg_n2) / x - 2.0 * gp / x;
        -(gpp / gp)
    };

    // (a) Exact continuity at tau = 1.0 against the original annual formula (1 - (1+x)^(-n))/x.
    let annual_5y =
        evaluate_brigo_mercurio_rebonato_swaption_and_cms(&build_spec(5, 1.0, 0.04, 0.22));
    let expected_annual_ratio = analytic_ratio(5, 1.0, annual_5y.forward_swap_rate);
    assert!(
        (annual_5y.hagan_annuity_convexity_ratio - expected_annual_ratio).abs() < 1e-13,
        "annual ratio={} vs expected={}",
        annual_5y.hagan_annuity_convexity_ratio,
        expected_annual_ratio
    );

    // (b) 5Y swap across quarterly (n=20, tau=0.25), semiannual (n=10, tau=0.5), annual (n=5, tau=1.0)
    // yields consistent ~5Y Hagan convexity ratios (3.5..4.6), NOT 4x inflated (~13-14 for 20Y).
    let semi_5y =
        evaluate_brigo_mercurio_rebonato_swaption_and_cms(&build_spec(10, 0.5, 0.04, 0.22));
    let qtr_5y =
        evaluate_brigo_mercurio_rebonato_swaption_and_cms(&build_spec(20, 0.25, 0.04, 0.22));
    let expected_semi_ratio = analytic_ratio(10, 0.5, semi_5y.forward_swap_rate);
    let expected_qtr_ratio = analytic_ratio(20, 0.25, qtr_5y.forward_swap_rate);
    assert!((semi_5y.hagan_annuity_convexity_ratio - expected_semi_ratio).abs() < 1e-13);
    assert!((qtr_5y.hagan_annuity_convexity_ratio - expected_qtr_ratio).abs() < 1e-13);
    assert!(
        qtr_5y.hagan_annuity_convexity_ratio > 3.0
            && qtr_5y.hagan_annuity_convexity_ratio < semi_5y.hagan_annuity_convexity_ratio
            && semi_5y.hagan_annuity_convexity_ratio < annual_5y.hagan_annuity_convexity_ratio
            && annual_5y.hagan_annuity_convexity_ratio < 5.0,
        "5Y ratios qtr={} semi={} annual={}",
        qtr_5y.hagan_annuity_convexity_ratio,
        semi_5y.hagan_annuity_convexity_ratio,
        annual_5y.hagan_annuity_convexity_ratio
    );
    // Sanity check that the old 20Y bug (~11-15) is gone and convexity adjustments match 5Y magnitude.
    assert!(
        (qtr_5y.cms_convexity_adjustment_bps / annual_5y.cms_convexity_adjustment_bps - 0.8).abs()
            < 0.15,
        "qtr_adj={} bps vs annual_adj={} bps",
        qtr_5y.cms_convexity_adjustment_bps,
        annual_5y.cms_convexity_adjustment_bps
    );

    // (c) Dual2 and ArenaTape AD parity vs central FD on quarterly 5Y swap (seeding rate & vol).
    let eval_generic = |rate: f64, vol: f64| {
        evaluate_brigo_mercurio_rebonato_swaption_and_cms(&build_spec(20, 0.25, rate, vol))
    };
    let eval_ad = |rate: Dual2<2>, vol: Dual2<2>| {
        let tau = Dual2::from_value(0.25);
        let n = 20usize;
        let fixing_tenors = (0..n)
            .map(|i| Dual2::from_value(1.0 + i as f64 * 0.25))
            .collect();
        let accrual_taus = vec![tau; n];
        let forward_rates = vec![rate; n];
        let discount_factors = (0..n)
            .map(|i| (-rate * Dual2::from_value(1.25 + i as f64 * 0.25)).exp())
            .collect();
        let forward_vols = vec![vol; n];
        evaluate_brigo_mercurio_rebonato_swaption_and_cms(&BrigoMercurioRebonatoCmsSpec {
            fixing_tenors,
            accrual_taus,
            forward_rates,
            discount_factors,
            forward_vols,
            corr_decay_beta: Dual2::from_value(0.1),
            option_expiry: Dual2::from_value(1.0),
            swaption_strike: Dual2::from_value(0.04),
        })
    };
    let (r0, v0) = (0.04, 0.22);
    let rep_d2 = eval_ad(Dual2::variable(r0, 0), Dual2::variable(v0, 1));
    let h1 = 1e-5;
    let h2 = 1e-3;
    let r_mid = eval_generic(r0, v0);
    let rp1_r = eval_generic(r0 + h1, v0);
    let rm1_r = eval_generic(r0 - h1, v0);
    let rp1_v = eval_generic(r0, v0 + h1);
    let rm1_v = eval_generic(r0, v0 - h1);
    let rp2_r = eval_generic(r0 + h2, v0);
    let rm2_r = eval_generic(r0 - h2, v0);
    let rp2_v = eval_generic(r0, v0 + h2);
    let rm2_v = eval_generic(r0, v0 - h2);

    let check_fd = |label: &str,
                    ad: Dual2<2>,
                    f0: f64,
                    fp1r: f64,
                    fm1r: f64,
                    fp1v: f64,
                    fm1v: f64,
                    fp2r: f64,
                    fm2r: f64,
                    fp2v: f64,
                    fm2v: f64| {
        let d1_r = (fp1r - fm1r) / (2.0 * h1);
        let d2_rr = (fp2r - 2.0 * f0 + fm2r) / (h2 * h2);
        let d1_v = (fp1v - fm1v) / (2.0 * h1);
        let d2_vv = (fp2v - 2.0 * f0 + fm2v) / (h2 * h2);
        assert!(
            (ad.d1[0] - d1_r).abs() < 1e-6 * (1.0 + d1_r.abs()),
            "{label} d1_r: ad={} fd={}",
            ad.d1[0],
            d1_r
        );
        assert!(
            (ad.d2[0][0] - d2_rr).abs() < 1e-4 * (1.0 + d2_rr.abs()),
            "{label} d2_rr: ad={} fd={}",
            ad.d2[0][0],
            d2_rr
        );
        assert!(
            (ad.d1[1] - d1_v).abs() < 1e-6 * (1.0 + d1_v.abs()),
            "{label} d1_v: ad={} fd={}",
            ad.d1[1],
            d1_v
        );
        assert!(
            (ad.d2[1][1] - d2_vv).abs() < 1e-4 * (1.0 + d2_vv.abs()),
            "{label} d2_vv: ad={} fd={}",
            ad.d2[1][1],
            d2_vv
        );
    };
    check_fd(
        "ratio",
        rep_d2.hagan_annuity_convexity_ratio,
        r_mid.hagan_annuity_convexity_ratio,
        rp1_r.hagan_annuity_convexity_ratio,
        rm1_r.hagan_annuity_convexity_ratio,
        rp1_v.hagan_annuity_convexity_ratio,
        rm1_v.hagan_annuity_convexity_ratio,
        rp2_r.hagan_annuity_convexity_ratio,
        rm2_r.hagan_annuity_convexity_ratio,
        rp2_v.hagan_annuity_convexity_ratio,
        rm2_v.hagan_annuity_convexity_ratio,
    );
    check_fd(
        "cms_rate",
        rep_d2.convexity_adjusted_cms_rate,
        r_mid.convexity_adjusted_cms_rate,
        rp1_r.convexity_adjusted_cms_rate,
        rm1_r.convexity_adjusted_cms_rate,
        rp1_v.convexity_adjusted_cms_rate,
        rm1_v.convexity_adjusted_cms_rate,
        rp2_r.convexity_adjusted_cms_rate,
        rm2_r.convexity_adjusted_cms_rate,
        rp2_v.convexity_adjusted_cms_rate,
        rm2_v.convexity_adjusted_cms_rate,
    );

    let guard = TapeScope::guard_with_hessian();
    let [r_tv, v_tv] = TapeScope::with_active(|t| [t.input(r0), t.input(v0)]);
    let tau_tv = TapeVar::from_f64(0.25);
    let rep_tv = evaluate_brigo_mercurio_rebonato_swaption_and_cms(&BrigoMercurioRebonatoCmsSpec {
        fixing_tenors: (0..20)
            .map(|i| TapeVar::from_f64(1.0 + i as f64 * 0.25))
            .collect(),
        accrual_taus: vec![tau_tv; 20],
        forward_rates: vec![r_tv; 20],
        discount_factors: (0..20)
            .map(|i| (-r_tv * TapeVar::from_f64(1.25 + i as f64 * 0.25)).exp())
            .collect(),
        forward_vols: vec![v_tv; 20],
        corr_decay_beta: TapeVar::from_f64(0.1),
        option_expiry: TapeVar::from_f64(1.0),
        swaption_strike: TapeVar::from_f64(0.04),
    });
    let tape = guard.stop().unwrap();
    let (val_tv, grad_tv, hess_tv) =
        tape.value_grad_and_hessian(&rep_tv.convexity_adjusted_cms_rate, &[r_tv, v_tv]);
    assert!((val_tv - rep_d2.convexity_adjusted_cms_rate.val).abs() < 1e-14);
    for i in 0..2 {
        assert!((grad_tv[i] - rep_d2.convexity_adjusted_cms_rate.d1[i]).abs() < 1e-11);
        for j in 0..2 {
            assert!((hess_tv[i][j] - rep_d2.convexity_adjusted_cms_rate.d2[i][j]).abs() < 1e-9);
        }
    }
}

#[test]
fn monotone_convex_try_with_options_and_singular_ad_and_ang_piazzesi_finite_lanes() {
    use ql_ad::{Dual, Real, TapeScope, TapeVar};
    let ref_date = Date::from_ymd(2025, 1, 2).unwrap();

    // 1. Checked MonotoneConvexZeroCurve::try_with_options parity & validation + tape rollback.
    let ok_curve = MonotoneConvexZeroCurve::try_with_options(
        ref_date,
        vec![1.0, 2.0, 5.0],
        vec![0.03, 0.035, 0.04],
        true,
        true,
    )
    .unwrap();
    let legacy = MonotoneConvexZeroCurve::with_options(
        ref_date,
        vec![1.0, 2.0, 5.0],
        vec![0.03, 0.035, 0.04],
        true,
        true,
    );
    assert_eq!(ok_curve, legacy);

    assert_eq!(
        MonotoneConvexZeroCurve::try_with_options(ref_date, vec![], Vec::<f64>::new(), true, false),
        Err(CurveError::Empty)
    );
    assert_eq!(
        MonotoneConvexZeroCurve::try_with_options(
            ref_date,
            vec![1.0, 1.0],
            vec![0.03, 0.04],
            true,
            false
        ),
        Err(CurveError::NonIncreasingTimes)
    );
    assert_eq!(
        MonotoneConvexZeroCurve::try_with_options(
            ref_date,
            vec![1.0],
            vec![Dual::<1> {
                val: 0.03,
                d: [f64::NAN],
            }],
            true,
            false
        ),
        Err(CurveError::NonFiniteValue)
    );

    let guard = TapeScope::guard();
    let r_bad = TapeScope::with_active(|t| t.input(f64::NAN));
    let before = TapeScope::with_active(|t| t.len());
    assert!(
        MonotoneConvexZeroCurve::try_with_options(
            ref_date,
            vec![1.0, 2.0],
            vec![TapeVar::from_f64(0.03), r_bad],
            true,
            false,
        )
        .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
    let _ = guard.stop();

    // 2. Hagan-West bootstrap whose final Jacobian is non-invertible (non-finite entries -> j_inv
    // is None) must return an explicit singular Jacobian error when AD derivative lanes are active
    // instead of silently dropping AD derivatives to zero, and must roll back any active tape.
    let singular_spec = HaganWestMonotoneConvexBootstrapSpec {
        reference_date: ref_date,
        pillar_times: vec![1.0, 2.0, 3.0],
        par_swap_quotes: vec![
            Dual::<1>::variable(0.0, 0),
            Dual::from_value(0.0),
            Dual::from_value(1e308),
        ],
        payment_frequency_per_year: 1,
        enforce_positivity: true,
        ameliorate_slopes: false,
        query_time: 1.5,
    };
    let err = try_bootstrap_hagan_west_monotone_convex_curve(&singular_spec).unwrap_err();
    assert!(err.contains("singular"), "unexpected error: {err}");

    let guard = TapeScope::guard();
    let q0_tv = TapeScope::with_active(|t| t.input(0.0));
    let before = TapeScope::with_active(|t| t.len());
    let singular_tv = HaganWestMonotoneConvexBootstrapSpec {
        reference_date: ref_date,
        pillar_times: vec![1.0, 2.0, 3.0],
        par_swap_quotes: vec![q0_tv, TapeVar::from_f64(0.0), TapeVar::from_f64(1e308)],
        payment_frequency_per_year: 1,
        enforce_positivity: true,
        ameliorate_slopes: false,
        query_time: 1.5,
    };
    assert!(try_bootstrap_hagan_west_monotone_convex_curve(&singular_tv).is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
    let _ = guard.stop();

    // 3. AngPiazzesiMacroAffineYieldSpec::validate checks all AD derivative lanes.
    let ap_nan_lane = AngPiazzesiMacroAffineYieldSpec {
        short_rate: Dual::<1> {
            val: 0.03,
            d: [f64::NAN],
        },
        inflation: Dual::from_value(0.02),
        output_gap: Dual::from_value(0.01),
        risk_aversion: Dual::from_value(2.0),
        maturity: Dual::from_value(5.0),
        liquidity_premium: Dual::from_value(0.005),
    };
    assert!(ap_nan_lane.validate().is_err());
}
