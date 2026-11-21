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
fn w16_short_end_zero_rate_has_the_pillar_quote_jet() {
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
fn w16_rkhs_scaled_live_solve_reuses_quote_rhs_without_frozen_pivots() {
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
