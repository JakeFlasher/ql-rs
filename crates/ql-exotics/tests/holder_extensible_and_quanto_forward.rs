#[macro_use]
mod common;

use common::assert_close;
use ql_ad::{ArenaTape, Dual, Dual2, Real, TapeScope};
use ql_exotics::{
    AnalyticHolderExtensibleOptionEngine, DatedForwardVanillaOption, DatedHolderExtensibleOption,
    DatedQuantoForwardVanillaOption, ForwardQuantoVanillaError, ForwardVanillaPayout,
    ForwardVolSource, HolderExtensibleError, HolderExtensibleOptionSpec, HolderExtensibleStatus,
    OptionType, try_price_holder_extensible_option,
};
use ql_instruments::{DatedEquityMarket, EquityDiscountCurve, EquityVarianceCurve};
use ql_math::quadrature::gauss_legendre;
use ql_mc::PhiloxRng;
use ql_models::ql_curves::YieldTermStructure;
use ql_time::{Date, DayCounter};
use ql_vol::{
    PiecewiseBlackVarianceSurface, PiecewiseSurfaceConfig, SliceSmileInterpolation,
    black_scholes_price,
};

#[derive(Clone, Copy, Debug)]
struct FlatYield<T = f64> {
    origin: Date,
    rate: T,
    slope: f64,
}

impl<T> FlatYield<T> {
    fn new(origin: Date, rate: T, slope: f64) -> Self {
        Self {
            origin,
            rate,
            slope,
        }
    }
}

impl<T: Real> YieldTermStructure<T> for FlatYield<T> {
    fn reference_date(&self) -> Date {
        self.origin
    }
    fn discount_factor(&self, t: f64) -> T {
        (-(self.rate + 0.5 * self.slope * t) * t).exp()
    }
    fn zero_rate(&self, t: f64) -> T {
        self.rate + 0.5 * self.slope * t
    }
    fn instantaneous_forward(&self, t: f64) -> T {
        self.rate + self.slope * t
    }
}

/// High-precision piecewise 1D Gauss-Legendre oracle for `HolderExtensibleOptionSpec` integrating
/// `e^{-r T_1} * max(intrinsic_1(S_{T_1}), V_{BS}(S_{T_1}, K_2, T_2 - T_1) - A, 0) * phi(z)`
/// over `z in [-12, 12]`, splitting exactly at `z(K_1)` and any critical boundary knots so there
/// is zero quadrature kink loss.
fn gauss_legendre_holder_extensible_oracle(
    s: &HolderExtensibleOptionSpec<f64>,
    extra_spot_knots: &[f64],
) -> f64 {
    let t1 = s.first_expiry;
    let tau = s.second_expiry - t1;
    let v1 = s.vol * t1.sqrt();
    let df_r1 = (-s.rate * t1).exp();
    let drift1 = (s.rate - s.div_yield - 0.5 * s.vol * s.vol) * t1;

    let z_of_spot = |spot_1: f64| ((spot_1 / s.spot).ln() - drift1) / v1;
    let mut cuts = vec![-12.0, 12.0, z_of_spot(s.first_strike)];
    for &sp in extra_spot_knots {
        if sp.is_finite() && sp > 0.0 {
            let z = z_of_spot(sp);
            if z > -12.0 && z < 12.0 {
                cuts.push(z);
            }
        }
    }
    // Add dense fixed sub-panels across [-12, 12] so even un-supplied kinks are resolved to < 1e-13.
    for k in -24..=24 {
        cuts.push(k as f64 * 0.5);
    }
    cuts.sort_by(f64::total_cmp);
    cuts.dedup_by(|a, b| (*a - *b).abs() <= 1e-12);

    let integrand = |z: f64| -> f64 {
        let s1 = s.spot * (drift1 + v1 * z).exp();
        let intr1 = if s.is_call {
            (s1 - s.first_strike).max(0.0)
        } else {
            (s.first_strike - s1).max(0.0)
        };
        let bs2 = black_scholes_price(
            s1,
            s.second_strike,
            s.vol,
            tau,
            s.rate,
            s.div_yield,
            s.is_call,
        );
        let best = intr1.max(bs2 - s.extension_fee).max(0.0);
        df_r1 * best * z.norm_pdf()
    };

    let rule = gauss_legendre(32);
    let mut sum = 0.0;
    for w in cuts.windows(2) {
        if w[1] > w[0] {
            let mid = 0.5 * (w[0] + w[1]);
            let half = 0.5 * (w[1] - w[0]);
            let mut sub = 0.0;
            for (&xi, &wi) in rule.nodes().iter().zip(rule.weights()) {
                sub += wi * integrand(mid + half * xi);
            }
            sum += half * sub;
        }
    }
    sum
}

#[test]
fn holder_adjacent_free_expiries_preserve_the_increment_and_vega() {
    // At adjacent expiries the difference of the two rounded vanilla marks
    // can vanish. Use the independent Black time derivative as a control.
    for (is_call, r) in [(true, 0.), (false, 0.), (true, 0.04), (false, -0.04)] {
        let c = Dual::<1>::from_value;
        let s = 0.2;
        let z = r / s + s * 0.5;
        let sign = if is_call { 1. } else { -1. };
        let dt = 1_f64.next_up() - 1.;
        let result =
            AnalyticHolderExtensibleOptionEngine::price_details(&HolderExtensibleOptionSpec {
                spot: c(1.),
                first_strike: c(1.),
                second_strike: c(1.),
                extension_fee: c(0.),
                first_expiry: c(1.),
                second_expiry: c(1. + dt),
                rate: c(r),
                div_yield: c(0.),
                vol: Dual::variable(s, 0),
                is_call,
            })
            .unwrap();
        let theta = 0.5 * s * z.norm_pdf() + sign * r * (-r).exp() * (sign * (z - s)).norm_cdf();
        let vega = 0.5 * (1. - z * z) * z.norm_pdf();
        assert_close(
            result.extension_value.val / dt,
            theta,
            2e-14,
            "one-ulp theta",
        );
        assert_close(
            result.extension_value.d[0] / dt,
            vega,
            2e-14,
            "one-ulp vega",
        );
    }
}

#[test]
fn holder_paid_extension_preserves_a_small_time_value_and_reports_both_intervals() {
    // At vanishing volatility the net extension gain in volatility units
    // is (phi(z)−|z| Phi(−|z|)−0.2)+. Integrate over |z| < 0.492887327206817.
    for vol in [1e-12, 1e-15, 1e-20, 1e-100] {
        for is_call in [true, false] {
            let p =
                AnalyticHolderExtensibleOptionEngine::price_details(&HolderExtensibleOptionSpec {
                    spot: 1.,
                    first_strike: 1.,
                    second_strike: 1.,
                    extension_fee: 0.2 * vol,
                    first_expiry: 1.,
                    second_expiry: 2.,
                    rate: 0.,
                    div_yield: 0.,
                    vol,
                    is_call,
                })
                .unwrap();
            assert_close(p.npv / vol, 0.434_331_895_251_685_5, 1e-11, "holder value");
            assert_close(
                p.extension_value / vol,
                0.035_389_614_850_252_78,
                1e-11,
                "extension value",
            );
            assert_eq!(p.extension_intervals.len(), 1);
        }
    }
    // Negative dividend yield gives disjoint regions separated by early exercise.
    let tau = (0.25_f64 / 0.45).powi(2);
    let q = -1.2_f64.ln() / tau;
    for unit in [1e-180, 1., 1e180] {
        let p = AnalyticHolderExtensibleOptionEngine::price_details(&HolderExtensibleOptionSpec {
            spot: 100. * q.exp() * unit,
            first_strike: 100. * unit,
            second_strike: 130. * unit,
            extension_fee: 4. * unit,
            first_expiry: 1.,
            second_expiry: 1. + tau,
            rate: 0.,
            div_yield: q,
            vol: 0.45,
            is_call: true,
        })
        .unwrap();
        assert_eq!(p.extension_intervals.len(), 2);
        let [(a, b), (c, d)] = p.extension_intervals[..] else {
            unreachable!()
        };
        assert_eq!(d, f64::INFINITY);
        for (k, z) in [
            (a, -0.003_393_690_858_4),
            (b, 0.440_420_699_287_8),
            (c, 1.358_023_798_609_9),
        ] {
            assert_close(
                k / unit,
                100. * (0.45_f64 * (z - 0.225)).exp(),
                2e-10,
                "extension endpoint",
            );
        }
        assert_close(
            p.npv / unit,
            18.816_261_723_416_43,
            2e-10,
            "two extension regions",
        );
    }
}

#[test]
fn holder_extensible_quantlib_benchmark_all_regimes_and_gauss_legendre_oracle() {
    // 1) QuantLib / Haug / Longstaff Call benchmark (`testAnalyticHolderExtensibleOptionEngine`):
    let ql_bench = HolderExtensibleOptionSpec {
        spot: 100.0,
        first_strike: 100.0,
        second_strike: 105.0,
        extension_fee: 1.0,
        first_expiry: 0.5,
        second_expiry: 0.75,
        rate: 0.08,
        div_yield: 0.0,
        vol: 0.25,
        is_call: true,
    };
    let ql_res = AnalyticHolderExtensibleOptionEngine::price_details(&ql_bench).unwrap();
    assert_close(ql_res.npv, 9.4233, 5e-4, "QuantLib 4-decimal Haug table");
    let gl_ql = gauss_legendre_holder_extensible_oracle(
        &ql_bench,
        &[
            ql_res.extension_intervals[0].0,
            ql_res.extension_intervals[0].1,
        ],
    );
    assert_close(
        ql_res.npv,
        gl_ql,
        1e-12,
        "QuantLib Call benchmark vs 1D Gauss-Legendre",
    );

    // 2) Comprehensive sweep across Calls & Puts and ALL critical-boundary topologies (< 1e-11 vs GL):
    let cases = [
        // Standard 2-root Call with positive dividend yield: 0 < I_1 < K_1 < I_2 < inf
        (
            "Call 2-root interior (q > 0)",
            HolderExtensibleOptionSpec {
                spot: 100.0,
                first_strike: 100.0,
                second_strike: 102.0,
                extension_fee: 1.5,
                first_expiry: 0.5,
                second_expiry: 1.0,
                rate: 0.05,
                div_yield: 0.025,
                vol: 0.24,
                is_call: true,
            },
        ),
        // Call with A = 0, K_1 = K_2, q = 0, r > 0: I_1 = 0, I_2 = +inf (always extend -> T_2 European Call!)
        (
            "Call A=0 K1=K2 q=0 -> T2 European Call",
            HolderExtensibleOptionSpec {
                spot: 100.0,
                first_strike: 100.0,
                second_strike: 100.0,
                extension_fee: 0.0,
                first_expiry: 0.5,
                second_expiry: 1.25,
                rate: 0.05,
                div_yield: 0.0,
                vol: 0.22,
                is_call: true,
            },
        ),
        // Call with A = 0, q > 0: I_1 = 0, finite I_2 > K_1
        (
            "Call A=0 q>0 (I_1 = 0, finite I_2)",
            HolderExtensibleOptionSpec {
                spot: 100.0,
                first_strike: 98.0,
                second_strike: 102.0,
                extension_fee: 0.0,
                first_expiry: 0.4,
                second_expiry: 0.9,
                rate: 0.04,
                div_yield: 0.03,
                vol: 0.28,
                is_call: true,
            },
        ),
        // Standard 2-root Put: 0 < I_1 < K_1 < I_2 < inf (note QuantLib C++ Put had +rho sign bug!)
        (
            "Put 2-root interior",
            HolderExtensibleOptionSpec {
                spot: 100.0,
                first_strike: 100.0,
                second_strike: 97.0,
                extension_fee: 1.2,
                first_expiry: 0.5,
                second_expiry: 1.0,
                rate: 0.05,
                div_yield: 0.02,
                vol: 0.25,
                is_call: false,
            },
        ),
        // Put with D_{r,12} * K_2 >= K_1 + A: I_1 = 0, finite I_2 > K_1!
        (
            "Put high K2 (I_1 = 0, finite I_2)",
            HolderExtensibleOptionSpec {
                spot: 95.0,
                first_strike: 100.0,
                second_strike: 108.0,
                extension_fee: 0.5,
                first_expiry: 0.5,
                second_expiry: 1.0,
                rate: 0.03,
                div_yield: 0.01,
                vol: 0.22,
                is_call: false,
            },
        ),
        // Put with A = 0: finite I_1 > 0, I_2 = +inf
        (
            "Put A=0 (I_2 = +inf)",
            HolderExtensibleOptionSpec {
                spot: 102.0,
                first_strike: 100.0,
                second_strike: 98.0,
                extension_fee: 0.0,
                first_expiry: 0.5,
                second_expiry: 1.1,
                rate: 0.04,
                div_yield: 0.015,
                vol: 0.26,
                is_call: false,
            },
        ),
        // Negative dividend yield Call (q < 0) with TWO disjoint extension intervals (I_1, I_2) U (I_3, inf)!
        (
            "Call negative carry q < 0 two-interval regime",
            HolderExtensibleOptionSpec {
                spot: 100.0,
                first_strike: 100.0,
                second_strike: 108.0,
                extension_fee: 1.0,
                first_expiry: 0.5,
                second_expiry: 1.0,
                rate: 0.04,
                div_yield: -0.03,
                vol: 0.20,
                is_call: true,
            },
        ),
        // Small residual volatility sigma * sqrt(T_2 - T_1)
        (
            "Small residual vol sigma*sqrt(T2 - T1)",
            HolderExtensibleOptionSpec {
                spot: 100.0,
                first_strike: 100.0,
                second_strike: 99.5,
                extension_fee: 0.15,
                first_expiry: 0.5,
                second_expiry: 0.5004,
                rate: 0.05,
                div_yield: 0.01,
                vol: 0.15,
                is_call: true,
            },
        ),
    ];

    for (label, spec) in cases {
        let det = AnalyticHolderExtensibleOptionEngine::price_details(&spec).unwrap();
        let mut knots = Vec::new();
        for &(lo, hi) in &det.extension_intervals {
            knots.push(lo);
            knots.push(hi);
        }
        let gl = gauss_legendre_holder_extensible_oracle(&spec, &knots);
        assert_close(det.npv, gl, 1e-11, label);
    }

    // Verify exact collapse to T_2 European Call when A = 0, K_1 = K_2, q = 0, r >= 0:
    let t2_call = black_scholes_price(100.0, 100.0, 0.22, 1.25, 0.05, 0.0, true);
    assert_close(
        try_price_holder_extensible_option(&cases[1].1).unwrap(),
        t2_call,
        1e-13,
        "A=0 K1=K2 q=0 collapses to T_2 European Call",
    );

    // 3) Huge extension fee A collapses identically to T_1 European option for both Call and Put!
    for is_call in [true, false] {
        let spec_huge_a = HolderExtensibleOptionSpec {
            spot: 100.0,
            first_strike: 100.0,
            second_strike: 102.0,
            extension_fee: 250.0,
            first_expiry: 0.6,
            second_expiry: 1.2,
            rate: 0.04,
            div_yield: 0.015,
            vol: 0.25,
            is_call,
        };
        let det = AnalyticHolderExtensibleOptionEngine::price_details(&spec_huge_a).unwrap();
        let euro_t1 = black_scholes_price(100.0, 100.0, 0.25, 0.6, 0.04, 0.015, is_call);
        assert!(det.extension_intervals.is_empty());
        assert_close(det.npv, euro_t1, 1e-14, "Huge A collapses to T_1 European");
    }
}

#[test]
fn holder_free_extension_retains_second_expiry_vega_at_low_volatility() {
    type D = Dual2<1>;
    let c = D::from_value;
    for is_call in [true, false] {
        for vol in [1e-200, 1e-16, 1e-13, 1e-12] {
            let price = try_price_holder_extensible_option(&HolderExtensibleOptionSpec {
                spot: c(100.),
                first_strike: c(100.),
                second_strike: c(100.),
                extension_fee: c(0.),
                first_expiry: c(1.),
                second_expiry: c(2.),
                rate: c(0.),
                div_yield: c(0.),
                vol: D::variable(vol, 0),
                is_call,
            })
            .unwrap();
            let vega = 100. / std::f64::consts::PI.sqrt();
            assert_close(price.d1[0], vega, 1e-12, "second-expiry vega");
            assert_close(
                price.d2[0][0] * vol,
                0.,
                1e-12,
                "scaled second-expiry volga",
            );
            assert_close(price.val / vol, vega, 1e-12, "second-expiry premium");
        }
    }
}

#[test]
fn holder_zero_residual_with_active_carry_selects_the_dominant_strike() {
    type D = Dual<1>;
    let c = D::from_value;
    let d0 = Date::from_ymd(2026, 1, 2).unwrap();
    let d1 = d0.add_days(365);
    let d2 = d1.add_days(365);
    let dc = DayCounter::Act365Fixed;
    let market = DatedEquityMarket {
        risk_free: EquityDiscountCurve::from_log_discounts(d0, dc.clone(), vec![(d2, c(0.))])
            .unwrap(),
        carry: EquityDiscountCurve::from_log_discounts(
            d0,
            dc.clone(),
            vec![(d1, c(0.)), (d2, D::variable(0., 0))],
        )
        .unwrap(),
        variance: EquityVarianceCurve::new(d0, dc, vec![(d1, c(0.04)), (d2, c(0.04))]).unwrap(),
    };
    for (kind, k2) in [(OptionType::Call, 140.), (OptionType::Put, 60.)] {
        let option =
            DatedHolderExtensibleOption::new(kind, c(100.), c(k2), c(1.), d1, d2, c(1.)).unwrap();
        let p = option.price(d0, c(100.), &market).unwrap();
        assert_eq!(p.npv.into_parts(), p.european_t1_npv.into_parts());
        assert_eq!(p.npv.d[0], 0.);
    }
}

#[test]
fn same_day_decision_and_reset_start_at_zero_curve_time() {
    let today = Date::from_ymd(2026, 1, 2).unwrap();
    let end = today.add_days(360);
    let flat = FlatYield::new(today, 0., 0.);
    let holder =
        DatedHolderExtensibleOption::new(OptionType::Call, 100., 100., 1000., today, end, 1.)
            .unwrap();
    let vanilla =
        DatedForwardVanillaOption::new(1., today, end, true, ForwardVanillaPayout::Standard, 1.)
            .unwrap();
    for clock in [DayCounter::Act360IncludeLast, DayCounter::OneDayCounter] {
        let p = holder
            .price_with_curves(today, 100., &flat, &flat, &clock, 0.2)
            .unwrap();
        assert_eq!(p.npv, 0.);
        let v = vanilla
            .price_details(
                today,
                100.,
                &flat,
                &flat,
                &clock,
                ForwardVolSource::Constant(0.2),
            )
            .unwrap();
        let t = clock.year_fraction(today, end, None, None);
        assert_close(v.forward_variance, 0.04 * t, 1e-15, "same-day reset");
    }
}

#[test]
fn active_zero_first_expiry_signals_the_holder_exercise_boundary() {
    fn value<T: Real>(first_expiry: T) -> Result<T, HolderExtensibleError> {
        try_price_holder_extensible_option(&HolderExtensibleOptionSpec {
            spot: T::from_f64(100.),
            first_strike: T::from_f64(100.),
            second_strike: T::from_f64(100.),
            extension_fee: T::from_f64(25.),
            first_expiry,
            second_expiry: T::one(),
            rate: T::zero(),
            div_yield: T::zero(),
            vol: T::from_f64(0.2),
            is_call: true,
        })
    }
    // At-the-money immediate exercise with a prohibitive fee has a sqrt(t) kink.
    assert_eq!(value(0.).unwrap(), 0.);
    assert_eq!(
        value(Dual::<1>::variable(0., 0)),
        Err(HolderExtensibleError::BoundaryFailure)
    );
    assert_eq!(
        value(Dual2::<1>::variable(0., 0)),
        Err(HolderExtensibleError::BoundaryFailure)
    );
}

#[test]
fn holder_extensible_dated_lifecycle_and_dual_dual2_tape_ad() {
    // 1) Full 7-parameter `Dual` and `Dual2` Hessian verification across Call and Put!
    //    Parameters: [spot, K1, K2, A, r, q, vol]
    //    Note: Hessian wrt (K1, K2, A, r, q, vol) directly tests `try_ift_lift_1d` on critical boundaries I_1, I_2!
    for is_call in [true, false] {
        check_ad_vs_fd!(
            [
                100.0,
                100.0,
                if is_call { 103.0 } else { 97.0 },
                1.25,
                0.05,
                0.02,
                0.24
            ],
            [1e-3, 1e-3, 1e-3, 1e-4, 1e-5, 1e-5, 1e-4],
            |p| {
                try_price_holder_extensible_option(&HolderExtensibleOptionSpec {
                    spot: p[0],
                    first_strike: p[1],
                    second_strike: p[2],
                    extension_fee: p[3],
                    first_expiry: Real::from_f64(0.5),
                    second_expiry: Real::from_f64(1.0),
                    rate: p[4],
                    div_yield: p[5],
                    vol: p[6],
                    is_call,
                })
                .unwrap()
            },
            1e-7,
            2e-5,
            if is_call {
                "HolderExtensible Call Dual & Dual2 Hessian"
            } else {
                "HolderExtensible Put Dual & Dual2 Hessian"
            },
        );
    }

    // Specifically sweep Spot Gamma across critical boundaries (from deep OTM through I_1, K_1, I_2 to deep ITM):
    for s0 in [70.0, 88.0, 100.0, 114.0, 135.0] {
        let eval_spot = |s: Dual2<1>| {
            try_price_holder_extensible_option(&HolderExtensibleOptionSpec {
                spot: s,
                first_strike: Dual2::from_value(100.0),
                second_strike: Dual2::from_value(103.0),
                extension_fee: Dual2::from_value(1.25),
                first_expiry: Dual2::from_value(0.5),
                second_expiry: Dual2::from_value(1.0),
                rate: Dual2::from_value(0.05),
                div_yield: Dual2::from_value(0.02),
                vol: Dual2::from_value(0.24),
                is_call: true,
            })
            .unwrap()
        };
        let j = eval_spot(Dual2::variable(s0, 0));
        let h = 1e-3;
        let fp = eval_spot(Dual2::from_value(s0 + h)).val;
        let fm = eval_spot(Dual2::from_value(s0 - h)).val;
        assert_close(j.d1[0], (fp - fm) / (2.0 * h), 1e-7, "Delta sweep");
        assert_close(
            j.d2[0][0],
            (fp - 2.0 * j.val + fm) / (h * h),
            1e-5,
            "Gamma sweep across critical boundaries",
        );
    }

    // 2) `DatedHolderExtensibleOption` pre-decision (`DatedEquityMarket` vs `YieldTermStructure`)
    //    and seasoned post-decision + `TapeVar` (`tape.clear()`) + `rollback_on_err`!
    let d0 = Date::from_ymd(2025, 3, 15).unwrap();
    let d1 = d0.add_days(180);
    let d2 = d0.add_days(365);
    let d_max = d0.add_days(400);
    let dc = DayCounter::Act365Fixed;
    let tmax = dc.year_fraction(d0, d_max, None, None);

    let eq_mkt = DatedEquityMarket {
        risk_free: EquityDiscountCurve::from_log_discounts(
            d0,
            dc.clone(),
            vec![(d_max, -0.05 * tmax)],
        )
        .unwrap(),
        carry: EquityDiscountCurve::from_log_discounts(d0, dc.clone(), vec![(d_max, -0.02 * tmax)])
            .unwrap(),
        variance: EquityVarianceCurve::new(d0, dc.clone(), vec![(d_max, 0.24 * 0.24 * tmax)])
            .unwrap(),
    };
    let rf_ts = FlatYield::new(d0, 0.05, 0.0);
    let q_ts = FlatYield::new(d0, 0.02, 0.0);

    let dated =
        DatedHolderExtensibleOption::new(OptionType::Call, 100.0, 103.0, 1.25, d1, d2, 10.0)
            .unwrap();
    let v_mkt = dated.price(d0, 100.0, &eq_mkt).unwrap();
    let v_ts = dated
        .price_with_curves(d0, 100.0, &rf_ts, &q_ts, &dc, 0.24)
        .unwrap();
    assert_close(
        v_mkt.npv,
        v_ts.npv,
        1e-12,
        "DatedHolderExtensibleOption DatedEquityMarket == YieldTermStructure",
    );

    // Seasoned post-first_expiry valuation:
    let d_mid = d0.add_days(250);
    let rem_t = dc.year_fraction(d_mid, d2, None, None);
    let expected_ext = 10.0 * black_scholes_price(106.0, 103.0, 0.24, rem_t, 0.05, 0.02, true);
    assert_close(
        dated
            .price_seasoned(
                d_mid,
                106.0,
                &eq_mkt,
                HolderExtensibleStatus::Extended,
                None,
            )
            .unwrap(),
        expected_ext,
        1e-11,
        "DatedHolderExtensibleOption seasoned Extended",
    );
    assert_close(
        dated
            .price_seasoned(d_mid, 106.0, &eq_mkt, HolderExtensibleStatus::Lapsed, None)
            .unwrap(),
        0.0,
        1e-15,
        "DatedHolderExtensibleOption seasoned Lapsed",
    );

    let delayed = dated
        .with_payment_dates(d1.add_days(2), d2.add_days(2), d2.add_days(5))
        .unwrap();
    for (date, status) in [
        (d1.add_days(1), HolderExtensibleStatus::ExercisedFirst),
        (d2.add_days(1), HolderExtensibleStatus::Extended),
    ] {
        for fixing in [f64::NAN, -1.] {
            assert!(matches!(
                delayed.price_seasoned(date, 106., &eq_mkt, status, Some(fixing)),
                Err(HolderExtensibleError::InvalidInput(_))
            ));
        }
    }
    let after_cash = d2.add_days(3);
    let fee = eq_mkt
        .risk_free
        .relative_discount(after_cash, delayed.fee_payment)
        .unwrap();
    assert_close(
        delayed
            .price_seasoned(
                after_cash,
                f64::NAN,
                &eq_mkt,
                HolderExtensibleStatus::Extended,
                None,
            )
            .unwrap(),
        -delayed.notional * delayed.extension_fee * fee,
        1e-13,
        "only extension fee still owed",
    );

    let huge = DatedHolderExtensibleOption {
        notional: f64::MAX,
        ..delayed
    };
    assert_eq!(
        huge.price(d0, 100., &eq_mkt),
        Err(HolderExtensibleError::Numerical)
    );
    assert_eq!(
        huge.price_with_curves(d0, 100., &rf_ts, &q_ts, &dc, 0.24),
        Err(HolderExtensibleError::Numerical)
    );
    assert_eq!(
        huge.price_seasoned(
            d1.add_days(1),
            100.,
            &eq_mkt,
            HolderExtensibleStatus::ExercisedFirst,
            Some(120.)
        ),
        Err(HolderExtensibleError::Numerical)
    );
    let invalid = DatedHolderExtensibleOption {
        notional: -1.,
        ..dated
    };
    assert!(matches!(
        invalid.price(d0, 100., &eq_mkt),
        Err(HolderExtensibleError::InvalidInput(_))
    ));

    // `TapeVar` reverse-mode gradient + `rollback_on_err` + `tape.clear()`:
    let guard = TapeScope::guard();
    let x0 = [100.0, 100.0, 103.0, 1.25, 0.05, 0.02, 0.24];
    let tv: [ql_ad::TapeVar; 7] =
        core::array::from_fn(|i| TapeScope::with_active(|t| t.variable(x0[i])));

    let spec = HolderExtensibleOptionSpec {
        spot: tv[0],
        first_strike: tv[1],
        second_strike: tv[2],
        extension_fee: tv[3],
        first_expiry: Real::from_f64(0.5),
        second_expiry: Real::from_f64(1.0),
        rate: tv[4],
        div_yield: tv[5],
        vol: tv[6],
        is_call: true,
    };
    let bad_vol = -tv[6];
    let zero_time = TapeScope::with_active(|t| t.variable(0.));
    let len_before = TapeScope::with_active(|t| t.len());
    let err = try_price_holder_extensible_option(&HolderExtensibleOptionSpec {
        vol: bad_vol,
        ..spec
    });
    assert!(matches!(err, Err(HolderExtensibleError::InvalidInput(_))));
    assert_eq!(TapeScope::with_active(|t| t.len()), len_before);
    let at_boundary = HolderExtensibleOptionSpec {
        first_expiry: zero_time,
        ..spec
    };
    assert_eq!(
        try_price_holder_extensible_option(&at_boundary),
        Err(HolderExtensibleError::BoundaryFailure)
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), len_before);

    let out_tv = try_price_holder_extensible_option(&spec).unwrap();
    let mut tape: ArenaTape = guard.stop().unwrap();
    let adj = tape.gradient_from(out_tv);

    let d1_ref = try_price_holder_extensible_option(&HolderExtensibleOptionSpec {
        spot: Dual::<7>::variable(x0[0], 0),
        first_strike: Dual::<7>::variable(x0[1], 1),
        second_strike: Dual::<7>::variable(x0[2], 2),
        extension_fee: Dual::<7>::variable(x0[3], 3),
        first_expiry: Dual::from_value(0.5),
        second_expiry: Dual::from_value(1.0),
        rate: Dual::<7>::variable(x0[4], 4),
        div_yield: Dual::<7>::variable(x0[5], 5),
        vol: Dual::<7>::variable(x0[6], 6),
        is_call: true,
    })
    .unwrap();
    for i in 0..7 {
        assert_close(
            adj.gradient(tv[i]),
            d1_ref.d[i],
            1e-11 * d1_ref.d[i].abs().max(1.0),
            "HolderExtensible TapeVar == Dual",
        );
    }
    tape.clear();
}

#[test]
fn quanto_covariance_requires_overlapping_equity_and_fx_variance() {
    let d0 = Date::from_ymd(2025, 1, 2).unwrap();
    let d1 = d0.add_days(180);
    let d2 = d0.add_days(365);
    let dc = DayCounter::Act365Fixed;
    let flat = FlatYield::new(d0, 0., 0.);
    let stock = EquityVarianceCurve::new(d0, dc.clone(), vec![(d1, 0.04), (d2, 0.04)]).unwrap();
    let fx = EquityVarianceCurve::new(d0, dc.clone(), vec![(d1, 0.), (d2, 0.01)]).unwrap();
    let q =
        DatedQuantoForwardVanillaOption::new(1., d0, d2, true, ForwardVanillaPayout::Standard, 1.)
            .unwrap();
    let out = q
        .price_details(
            d0,
            100.,
            &flat,
            &flat,
            &flat,
            &dc,
            ForwardVolSource::VarianceCurve(&stock),
            ForwardVolSource::VarianceCurve(&fx),
            0.9,
        )
        .unwrap();
    assert_eq!(out.post_reset_quanto_factor, 1.);
    assert_close(
        out.npv,
        black_scholes_price(100., 100., 0.2, 1., 0., 0., true),
        1e-12,
        "disjoint variances",
    );
}

#[test]
fn quanto_surface_and_variance_curve_integrate_on_the_union_of_knots() {
    let d0 = Date::from_ymd(2025, 1, 2).unwrap();
    let d1 = d0.add_days(180);
    let d2 = d0.add_days(360);
    let dc = DayCounter::Act360;
    let flat = FlatYield::new(d0, 0., 0.);
    // Equity volatility changes after 1/4 year and FX volatility after 1/2.
    let stock = PiecewiseBlackVarianceSurface::from_tenor_slices(
        100.,
        &[0.25, 1.],
        &[100., 100.],
        &[vec![90., 100., 110.], vec![90., 100., 110.]],
        &[
            vec![0.1; 3],
            vec![(0.25_f64 * 0.01 + 0.75 * 0.09).sqrt(); 3],
        ],
        Default::default(),
    )
    .unwrap();
    let fx = EquityVarianceCurve::new(d0, dc.clone(), vec![(d1, 0.02), (d2, 0.025)]).unwrap();
    let q =
        DatedQuantoForwardVanillaOption::new(1., d0, d2, true, ForwardVanillaPayout::Standard, 1.)
            .unwrap();
    let out = q
        .price_details(
            d0,
            100.,
            &flat,
            &flat,
            &flat,
            &dc,
            ForwardVolSource::VolSurface(&stock),
            ForwardVolSource::VarianceCurve(&fx),
            -0.5,
        )
        .unwrap();
    let cov = -0.5_f64 * (0.25 * 0.1 * 0.2 + 0.25 * 0.3 * 0.2 + 0.5 * 0.3 * 0.1);
    assert_close(
        out.post_reset_quanto_factor,
        (-cov).exp(),
        1e-14,
        "integrated covariance",
    );
}

#[test]
fn dated_surface_and_variance_curve_share_their_own_pillar_dates() {
    use ql_vol::SurfaceDate;
    let sd = |year| SurfaceDate::from_ymd(year, 1, 2).unwrap();
    let d = |year| Date::from_ymd(year, 1, 2).unwrap();
    let surf = PiecewiseBlackVarianceSurface::from_dated_grid(
        sd(2025),
        &[sd(2026), sd(2027)],
        100.,
        &[100., 100.],
        &[90., 100., 110.],
        &std::array::from_fn::<_, 3, _>(|_| vec![0.1, 0.05_f64.sqrt()]),
        Default::default(),
    )
    .unwrap();
    let vc = EquityVarianceCurve::new(
        d(2025),
        DayCounter::Act365Fixed,
        vec![(d(2026), 0.01), (d(2027), 0.1)],
    )
    .unwrap();
    for as_of in [d(2025), d(2026)] {
        let flat = FlatYield::new(as_of, 0., 0.);
        let plain = DatedForwardVanillaOption::new(
            1.,
            as_of,
            d(2027),
            true,
            ForwardVanillaPayout::Standard,
            1.,
        )
        .unwrap();
        let q = DatedQuantoForwardVanillaOption::new(
            1.,
            as_of,
            d(2027),
            true,
            ForwardVanillaPayout::Standard,
            1.,
        )
        .unwrap();
        for dc in [DayCounter::Act365Fixed, DayCounter::Act360] {
            let fx = ForwardVolSource::Constant(0.2);
            let forward = |vol| {
                plain
                    .price_details(as_of, 100., &flat, &flat, &dc, vol)
                    .unwrap()
            };
            let quanto = |vol| {
                q.price_details(as_of, 100., &flat, &flat, &flat, &dc, vol, fx, 0.5)
                    .unwrap()
            };
            let (s, v) = (
                ForwardVolSource::VolSurface(&surf),
                ForwardVolSource::VarianceCurve(&vc),
            );
            assert_close(
                forward(s).npv,
                forward(v).npv,
                1e-12,
                "dated surface forward",
            );
            assert_close(quanto(s).npv, quanto(v).npv, 1e-12, "dated surface quanto");
        }
    }
    let prior = d(2024);
    let flat = FlatYield::new(prior, 0., 0.);
    let option = DatedForwardVanillaOption::new(
        1.,
        prior,
        d(2026),
        true,
        ForwardVanillaPayout::Standard,
        1.,
    )
    .unwrap();
    assert!(matches!(
        option.price_details(
            prior,
            100.,
            &flat,
            &flat,
            &DayCounter::Act365Fixed,
            ForwardVolSource::VolSurface(&surf)
        ),
        Err(ForwardQuantoVanillaError::Surface(_))
    ));
}

#[test]
fn mixed_quanto_covariance_greeks_follow_the_overlap_length() {
    type D = Dual2<2>;
    let c = D::from_value;
    let d0 = Date::from_ymd(2025, 1, 2).unwrap();
    let d1 = d0.add_days(180);
    let expiry = d0.add_days(360);
    let dc = DayCounter::Act360;
    let flat = FlatYield::new(d0, c(0.), 0.);
    let fx_vol = D::variable(0.2, 0);
    let rho = D::variable(-0.5, 1);
    let w = fx_vol * fx_vol * 0.5;
    let fx = EquityVarianceCurve::new(d0, dc.clone(), vec![(d1, w), (expiry, w + 0.005)]).unwrap();
    let stock = ForwardVolSource::PiecewiseConstant {
        step_dates: &[d0.add_days(90)],
        vols: &[c(0.1), c(0.3)],
    };
    let q = DatedQuantoForwardVanillaOption::new(
        c(1.),
        d0,
        expiry,
        true,
        ForwardVanillaPayout::Standard,
        c(1.),
    )
    .unwrap();
    let out = q
        .price_details(
            d0,
            c(100.),
            &flat,
            &flat,
            &flat,
            &dc,
            stock,
            ForwardVolSource::VarianceCurve(&fx),
            rho,
        )
        .unwrap();
    let cov = -out.post_reset_quanto_factor.ln();
    // Covariance is rho * (0.25 * (0.1 + 0.3) * fx_vol + 0.5 * 0.3 * 0.1).
    assert_close(cov.d1[0], -0.05, 1e-14, "early FX vol sensitivity");
    assert_close(cov.d1[1], 0.035, 1e-14, "rho sensitivity");
    assert_close(cov.d2[0][1], 0.1, 1e-14, "mixed rho and FX vol sensitivity");
}

#[test]
fn forward_prices_recheck_public_terms_and_reject_invalid_anchors() {
    let d0 = Date::from_ymd(2025, 1, 2).unwrap();
    let reset = d0.add_days(180);
    let expiry = d0.add_days(365);
    let dc = DayCounter::Act365Fixed;
    let flat = FlatYield::new(d0, 0., 0.);
    let vol = ForwardVolSource::Constant(0.2);
    let mut domestic =
        DatedForwardVanillaOption::new(1., reset, expiry, true, ForwardVanillaPayout::Standard, 1.)
            .unwrap();
    domestic.payment_date = reset;
    assert!(matches!(
        domestic.price(d0, 100., &flat, &flat, &dc, vol),
        Err(ForwardQuantoVanillaError::InvalidInput(_))
    ));
    let mut quanto = DatedQuantoForwardVanillaOption::new(
        1.,
        reset,
        expiry,
        true,
        ForwardVanillaPayout::Performance,
        1.,
    )
    .unwrap();
    quanto.fixed_fx_rate = -1.;
    assert!(matches!(
        quanto.price(d0, 100., &flat, &flat, &flat, &dc, vol, vol, 0.),
        Err(ForwardQuantoVanillaError::InvalidInput(_))
    ));
    quanto.fixed_fx_rate = 1.;
    let vols = [50., 0.2];
    let high_pre_reset = ForwardVolSource::PiecewiseConstant {
        step_dates: &[reset],
        vols: &vols,
    };
    assert!(matches!(
        quanto.price_details(
            d0,
            100.,
            &flat,
            &flat,
            &flat,
            &dc,
            high_pre_reset,
            high_pre_reset,
            -1.
        ),
        Err(ForwardQuantoVanillaError::Numerical)
    ));
}

#[test]
fn forward_and_quanto_forward_parity_scaling_surface_2d_mc_and_ad() {
    let d0 = Date::from_ymd(2025, 4, 10).unwrap();
    let d_reset = d0.add_days(180);
    let d_exp = d0.add_days(545);
    let d_pay = d_exp.add_days(5);
    let dc = DayCounter::Act365Fixed;

    let dom = FlatYield::new(d0, 0.045, 0.002);
    let fgn = FlatYield::new(d0, 0.020, -0.001);
    let div = FlatYield::new(d0, 0.015, 0.0);

    let spot = 110.0;
    let alpha = 1.04;
    let notional = 1_000.0;
    let eq_vol = 0.22;
    let fx_vol = 0.12;
    let rho = 0.35;

    // 1) Pre-reset & Post-reset Put-Call Parity + `Standard` vs `Performance` scaling
    //    for BOTH `DatedForwardVanillaOption` and `DatedQuantoForwardVanillaOption`!
    for payout in [
        ForwardVanillaPayout::Standard,
        ForwardVanillaPayout::Performance,
    ] {
        let dom_call =
            DatedForwardVanillaOption::new(alpha, d_reset, d_exp, true, payout, notional)
                .unwrap()
                .with_payment_date(d_pay)
                .unwrap();
        let dom_put =
            DatedForwardVanillaOption::new(alpha, d_reset, d_exp, false, payout, notional)
                .unwrap()
                .with_payment_date(d_pay)
                .unwrap();

        let vc = dom_call
            .price_details(
                d0,
                spot,
                &dom,
                &div,
                &dc,
                ForwardVolSource::Constant(eq_vol),
            )
            .unwrap();
        let vp = dom_put
            .price_details(
                d0,
                spot,
                &dom,
                &div,
                &dc,
                ForwardVolSource::Constant(eq_vol),
            )
            .unwrap();

        let df_pay = dom.discount_factor(dc.year_fraction(d0, d_pay, None, None));
        let scale_pre = match payout {
            ForwardVanillaPayout::Standard => notional * vc.reset_anchor,
            ForwardVanillaPayout::Performance => notional,
        };
        assert_close(
            vc.npv - vp.npv,
            scale_pre * df_pay * (vc.effective_forward - alpha),
            1e-10,
            "Domestic ForwardVanilla pre-reset put-call parity",
        );

        let q_call =
            DatedQuantoForwardVanillaOption::new(alpha, d_reset, d_exp, true, payout, notional)
                .unwrap()
                .with_payment_date(d_pay)
                .unwrap()
                .with_fixed_fx_rate(1.15)
                .unwrap();
        let q_put =
            DatedQuantoForwardVanillaOption::new(alpha, d_reset, d_exp, false, payout, notional)
                .unwrap()
                .with_payment_date(d_pay)
                .unwrap()
                .with_fixed_fx_rate(1.15)
                .unwrap();

        let qvc = q_call
            .price_details(
                d0,
                spot,
                &dom,
                &fgn,
                &div,
                &dc,
                ForwardVolSource::Constant(eq_vol),
                ForwardVolSource::Constant(fx_vol),
                rho,
            )
            .unwrap();
        let qvp = q_put
            .price_details(
                d0,
                spot,
                &dom,
                &fgn,
                &div,
                &dc,
                ForwardVolSource::Constant(eq_vol),
                ForwardVolSource::Constant(fx_vol),
                rho,
            )
            .unwrap();
        let q_scale_pre = match payout {
            ForwardVanillaPayout::Standard => notional * 1.15 * qvc.reset_anchor,
            ForwardVanillaPayout::Performance => notional * 1.15,
        };
        assert_close(
            qvc.npv - qvp.npv,
            q_scale_pre * df_pay * (qvc.effective_forward - alpha),
            1e-10,
            "Quanto ForwardVanilla pre-reset put-call parity",
        );
    }

    // Verify exact `Standard == reset_anchor * Performance` scaling both pre-reset and post-reset!
    let q_std = DatedQuantoForwardVanillaOption::new(
        alpha,
        d_reset,
        d_exp,
        true,
        ForwardVanillaPayout::Standard,
        notional,
    )
    .unwrap();
    let q_perf = DatedQuantoForwardVanillaOption::new(
        alpha,
        d_reset,
        d_exp,
        true,
        ForwardVanillaPayout::Performance,
        notional,
    )
    .unwrap();
    let pre_std = q_std
        .price_details(
            d0,
            spot,
            &dom,
            &fgn,
            &div,
            &dc,
            ForwardVolSource::Constant(eq_vol),
            ForwardVolSource::Constant(fx_vol),
            rho,
        )
        .unwrap();
    let pre_perf = q_perf
        .price_details(
            d0,
            spot,
            &dom,
            &fgn,
            &div,
            &dc,
            ForwardVolSource::Constant(eq_vol),
            ForwardVolSource::Constant(fx_vol),
            rho,
        )
        .unwrap();
    assert_close(
        pre_std.npv,
        pre_std.reset_anchor * pre_perf.npv,
        1e-11,
        "Pre-reset Quanto Standard == E^d[S_reset] * Performance",
    );

    // Seasoned post-reset (`d_mid > d_reset`): missing fixing rejected, known_reset_spot prices cleanly!
    let d_mid = d0.add_days(300);
    let dom_mid = FlatYield::new(d_mid, 0.045, 0.002);
    let fgn_mid = FlatYield::new(d_mid, 0.020, -0.001);
    let div_mid = FlatYield::new(d_mid, 0.015, 0.0);
    assert!(matches!(
        q_std.price(
            d_mid,
            115.0,
            &dom_mid,
            &fgn_mid,
            &div_mid,
            &dc,
            ForwardVolSource::Constant(eq_vol),
            ForwardVolSource::Constant(fx_vol),
            rho
        ),
        Err(ForwardQuantoVanillaError::MissingResetFixing(_))
    ));

    let s_reset_known = 108.0;
    let q_std_seasoned = q_std.with_known_reset_spot(Some(s_reset_known)).unwrap();
    let q_perf_seasoned = q_perf.with_known_reset_spot(Some(s_reset_known)).unwrap();
    let q_put_seasoned = DatedQuantoForwardVanillaOption::new(
        alpha,
        d_reset,
        d_exp,
        false,
        ForwardVanillaPayout::Standard,
        notional,
    )
    .unwrap()
    .with_known_reset_spot(Some(s_reset_known))
    .unwrap();

    let post_std = q_std_seasoned
        .price_details(
            d_mid,
            115.0,
            &dom_mid,
            &fgn_mid,
            &div_mid,
            &dc,
            ForwardVolSource::Constant(eq_vol),
            ForwardVolSource::Constant(fx_vol),
            rho,
        )
        .unwrap();
    let post_perf = q_perf_seasoned
        .price_details(
            d_mid,
            115.0,
            &dom_mid,
            &fgn_mid,
            &div_mid,
            &dc,
            ForwardVolSource::Constant(eq_vol),
            ForwardVolSource::Constant(fx_vol),
            rho,
        )
        .unwrap();
    let post_put = q_put_seasoned
        .price_details(
            d_mid,
            115.0,
            &dom_mid,
            &fgn_mid,
            &div_mid,
            &dc,
            ForwardVolSource::Constant(eq_vol),
            ForwardVolSource::Constant(fx_vol),
            rho,
        )
        .unwrap();
    assert_close(
        post_std.npv,
        s_reset_known * post_perf.npv,
        1e-11,
        "Post-reset Quanto Standard == S_reset * Performance",
    );
    let df_mid_exp = dom_mid.discount_factor(dc.year_fraction(d_mid, d_exp, None, None));
    assert_close(
        post_std.npv - post_put.npv,
        notional * df_mid_exp * (post_std.effective_forward - alpha * s_reset_known),
        1e-10,
        "Post-reset Quanto Put-Call Parity",
    );

    // 2) Volatility term-structure consistency (`PiecewiseConstant` & `PiecewiseBlackVarianceSurface`):
    let step_dates = [d_reset];
    let pw_eq_vols = [0.18, 0.25];
    let pw_fx_vols = [0.10, 0.14];
    let t_r = dc.year_fraction(d0, d_reset, None, None);
    let t_e = dc.year_fraction(d0, d_exp, None, None);
    let w_r = 0.18 * 0.18 * t_r;
    let w_e = w_r + 0.25 * 0.25 * (t_e - t_r);
    let eq_surf = PiecewiseBlackVarianceSurface::from_tenor_slices(
        spot,
        &[t_r, t_e],
        &[spot, spot],
        &[vec![80.0, 110.0, 140.0], vec![80.0, 110.0, 140.0]],
        &[vec![0.18, 0.18, 0.18], vec![(w_e / t_e).sqrt(); 3]],
        PiecewiseSurfaceConfig {
            smile_interpolation: SliceSmileInterpolation::SmoothLogMoneynessVariance,
            ..Default::default()
        },
    )
    .unwrap();
    let wx_r = 0.10 * 0.10 * t_r;
    let wx_e = wx_r + 0.14 * 0.14 * (t_e - t_r);
    let fx_vc =
        EquityVarianceCurve::new(d0, dc.clone(), vec![(d_reset, wx_r), (d_exp, wx_e)]).unwrap();

    let pv_pw = q_std
        .price(
            d0,
            spot,
            &dom,
            &fgn,
            &div,
            &dc,
            ForwardVolSource::PiecewiseConstant {
                step_dates: &step_dates,
                vols: &pw_eq_vols,
            },
            ForwardVolSource::PiecewiseConstant {
                step_dates: &step_dates,
                vols: &pw_fx_vols,
            },
            rho,
        )
        .unwrap();
    let pv_surf = q_std
        .price(
            d0,
            spot,
            &dom,
            &fgn,
            &div,
            &dc,
            ForwardVolSource::VolSurface(&eq_surf),
            ForwardVolSource::VarianceCurve(&fx_vc),
            rho,
        )
        .unwrap();
    assert_close(
        pv_pw,
        pv_surf,
        1e-11,
        "PiecewiseConstant vol == VolSurface + VarianceCurve on flat smile slices",
    );

    // 3) First-principles 2-factor correlated `(S_t, X_t)` Monte Carlo verification of pre-reset
    //    Quanto Forward Option!
    //    Simulate `(S_t, X_t)` in the FOREIGN measure Q^f (where S_t has NO hand-coded quanto drift:
    //    dS/S = (r_f - q) dt + sigma_S dW^{S,f}, and 1/X_t (FOR per DOM) has martingale growth
    //    e^{(r_d - r_f)t} X_0 / X_t = exp(-sigma_FX W_t^{FX,f} - 0.5 sigma_FX^2 t)), and value the
    //    domestic payoff H_T by converting to FOR at T (`H_T / X_T`), discounting at `e^{-r_f T}`,
    //    and converting back to DOM at t=0 (`* X_0`)!
    //    Both pre-reset quanto factor exp(-rho*sigma_S*sigma_FX*t_r) on [0, t_r] AND post-reset
    //    quanto factor exp(-rho*sigma_S*sigma_FX*(T - t_r)) on [t_r, T] emerge purely from correlating
    //    S_t and X_t!
    let r_d = 0.05;
    let r_f = 0.015;
    let q_y = 0.025;
    let sig_s = 0.28;
    let sig_x = 0.20;
    let corr_sx = 0.65; // Strong correlation so pre-reset quanto drift (~3.6% p.a.) shifts price by ~1.8%!

    let dom_flat = FlatYield::new(d0, r_d, 0.0);
    let fgn_flat = FlatYield::new(d0, r_f, 0.0);
    let div_flat = FlatYield::new(d0, q_y, 0.0);

    let q_std_unit = DatedQuantoForwardVanillaOption::new(
        alpha,
        d_reset,
        d_exp,
        true,
        ForwardVanillaPayout::Standard,
        1.0,
    )
    .unwrap();
    let q_perf_unit = DatedQuantoForwardVanillaOption::new(
        alpha,
        d_reset,
        d_exp,
        true,
        ForwardVanillaPayout::Performance,
        1.0,
    )
    .unwrap();

    let analytic_std_call = q_std_unit
        .price(
            d0,
            spot,
            &dom_flat,
            &fgn_flat,
            &div_flat,
            &dc,
            ForwardVolSource::Constant(sig_s),
            ForwardVolSource::Constant(sig_x),
            corr_sx,
        )
        .unwrap();
    let analytic_perf_call = q_perf_unit
        .price(
            d0,
            spot,
            &dom_flat,
            &fgn_flat,
            &div_flat,
            &dc,
            ForwardVolSource::Constant(sig_s),
            ForwardVolSource::Constant(sig_x),
            corr_sx,
        )
        .unwrap();

    let dt1 = t_r;
    let dt2 = t_e - t_r;
    let sq1 = dt1.sqrt();
    let sq2 = dt2.sqrt();
    let rho_orth = (1.0 - corr_sx * corr_sx).sqrt();
    let rng = PhiloxRng::new(0x51A7_0F02_D123_u64);
    let n_pairs = 200_000_u64;
    let x0_fx = 1.25; // Spot FX (DOM per FOR) — cancels out of fixed-FX quanto PV!
    let df_f_tot = (-r_f * t_e).exp();

    let mut acc_std = 0.0;
    let mut acc_perf = 0.0;
    let mut acc_rn = 0.0;

    for pid in 0..n_pairs {
        let n4 = rng.normal4(pid, 0);
        for anti in [-1.0_f64, 1.0_f64] {
            let z1_s = n4[0] * anti;
            let z1_ind = n4[1] * anti;
            let z2_s = n4[2] * anti;
            let z2_ind = n4[3] * anti;

            let z1_x = corr_sx * z1_s + rho_orth * z1_ind;
            let z2_x = corr_sx * z2_s + rho_orth * z2_ind;

            // Plain foreign-measure stock path (zero hand-coded quanto drift!):
            let s_tr = spot * ((r_f - q_y - 0.5 * sig_s * sig_s) * dt1 + sig_s * sq1 * z1_s).exp();
            let s_te = s_tr * ((r_f - q_y - 0.5 * sig_s * sig_s) * dt2 + sig_s * sq2 * z2_s).exp();

            // Foreign-measure FX path X_T (DOM per FOR):
            let w_x_tot = sq1 * z1_x + sq2 * z2_x;
            let x_te = x0_fx * ((r_d - r_f + 0.5 * sig_x * sig_x) * t_e + sig_x * w_x_tot).exp();

            let pay_std_dom = (s_te - alpha * s_tr).max(0.0);
            let pay_perf_dom = (s_te / s_tr - alpha).max(0.0);

            // Convert DOM cashflow at T to FOR (` / x_te`), discount at `e^{-r_f T}`, convert at `x0_fx`:
            let weight = x0_fx * df_f_tot / x_te;
            acc_std += weight * pay_std_dom;
            acc_perf += weight * pay_perf_dom;
            acc_rn += weight;
        }
    }
    let total_paths = (2 * n_pairs) as f64;
    // Control-variate normalize by exact domestic ZCB `E[weight] == e^{-r_d T}` to reduce variance:
    let df_d_tot = (-r_d * t_e).exp();
    let rn_mean = acc_rn / total_paths;
    let mc_std_call = (acc_std / total_paths) * (df_d_tot / rn_mean);
    let mc_perf_call = (acc_perf / total_paths) * (df_d_tot / rn_mean);

    // Note: without the pre-reset quanto factor exp(-corr*sig_s*sig_x*t_r), `analytic_std_call`
    // would be ~0.16 higher (~1.8% shift), whereas MC standard error at 200k pairs is ~0.015!
    assert_close(
        mc_std_call,
        analytic_std_call,
        0.05,
        "2D (S, FX) foreign-measure MC confirms pre-reset + post-reset quanto forward Standard Call",
    );
    assert_close(
        mc_perf_call,
        analytic_perf_call,
        0.0005,
        "2D (S, FX) foreign-measure MC confirms quanto forward Performance Call",
    );

    // 4) Full `Dual`, `Dual2`, and `TapeVar` (`tape.clear()`) AD vs central FD on `DatedQuantoForwardVanillaOption`!
    //    Parameters: [spot, moneyness, r_d, r_f, q, eq_vol, fx_vol, rho]
    check_ad_vs_fd!(
        [110.0, 1.03, 0.045, 0.020, 0.015, 0.22, 0.12, 0.35],
        [1e-3, 1e-4, 1e-5, 1e-5, 1e-5, 1e-4, 1e-4, 1e-4],
        |p| {
            let cd = FlatYield::new(d0, p[2], 0.002);
            let cf = FlatYield::new(d0, p[3], -0.001);
            let cq = FlatYield::new(d0, p[4], 0.0);
            DatedQuantoForwardVanillaOption::new(
                p[1],
                d_reset,
                d_exp,
                true,
                ForwardVanillaPayout::Standard,
                Real::from_f64(1_000.0),
            )
            .unwrap()
            .with_payment_date(d_pay)
            .unwrap()
            .price(
                d0,
                p[0],
                &cd,
                &cf,
                &cq,
                &dc,
                ForwardVolSource::Constant(p[5]),
                ForwardVolSource::Constant(p[6]),
                p[7],
            )
            .unwrap()
        },
        1e-7,
        1e-5,
        "DatedQuantoForwardVanillaOption Dual & Dual2 Hessian",
    );

    // Zero FX-vol AD check (`fx_vol == 0.0` preserves smooth `d/d(fx_vol)` without `sqrt(0)` singularity!):
    let eval_zero_fx = |vx: Dual2<1>| {
        let cd = FlatYield::new(d0, Dual2::from_value(0.045), 0.0);
        let cf = FlatYield::new(d0, Dual2::from_value(0.020), 0.0);
        let cq = FlatYield::new(d0, Dual2::from_value(0.015), 0.0);
        DatedQuantoForwardVanillaOption::new(
            Dual2::from_value(1.03),
            d_reset,
            d_exp,
            true,
            ForwardVanillaPayout::Standard,
            Dual2::from_value(1_000.0),
        )
        .unwrap()
        .price(
            d0,
            Dual2::from_value(110.0),
            &cd,
            &cf,
            &cq,
            &dc,
            ForwardVolSource::Constant(Dual2::from_value(0.22)),
            ForwardVolSource::Constant(vx),
            Dual2::from_value(0.35),
        )
        .unwrap()
    };
    let zfx = eval_zero_fx(Dual2::variable(0.0, 0));
    assert!(zfx.all_lanes_finite() && zfx.d1[0].abs() > 1.0);

    // `TapeVar` reverse-mode gradient + `rollback_on_err` + `tape.clear()`:
    let guard = TapeScope::guard();
    let p0 = [110.0, 1.03, 0.045, 0.020, 0.015, 0.22, 0.12, 0.35];
    let tv: [ql_ad::TapeVar; 8] =
        core::array::from_fn(|i| TapeScope::with_active(|t| t.variable(p0[i])));

    let bad_rho = tv[7] + 2.0; // > 1.0
    let before_len = TapeScope::with_active(|t| t.len());
    let cd_tv = FlatYield::new(d0, tv[2], 0.002);
    let cf_tv = FlatYield::new(d0, tv[3], -0.001);
    let cq_tv = FlatYield::new(d0, tv[4], 0.0);
    let err_q = DatedQuantoForwardVanillaOption::new(
        tv[1],
        d_reset,
        d_exp,
        true,
        ForwardVanillaPayout::Standard,
        Real::from_f64(1_000.0),
    )
    .unwrap()
    .price(
        d0,
        tv[0],
        &cd_tv,
        &cf_tv,
        &cq_tv,
        &dc,
        ForwardVolSource::Constant(tv[5]),
        ForwardVolSource::Constant(tv[6]),
        bad_rho,
    );
    assert!(err_q.is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), before_len);

    let out_q_tv = DatedQuantoForwardVanillaOption::new(
        tv[1],
        d_reset,
        d_exp,
        true,
        ForwardVanillaPayout::Standard,
        Real::from_f64(1_000.0),
    )
    .unwrap()
    .with_payment_date(d_pay)
    .unwrap()
    .price(
        d0,
        tv[0],
        &cd_tv,
        &cf_tv,
        &cq_tv,
        &dc,
        ForwardVolSource::Constant(tv[5]),
        ForwardVolSource::Constant(tv[6]),
        tv[7],
    )
    .unwrap();
    let mut tape: ArenaTape = guard.stop().unwrap();
    let adj = tape.gradient_from(out_q_tv);

    let d1_q = {
        let d: [Dual<8>; 8] = core::array::from_fn(|i| Dual::variable(p0[i], i));
        let cd = FlatYield::new(d0, d[2], 0.002);
        let cf = FlatYield::new(d0, d[3], -0.001);
        let cq = FlatYield::new(d0, d[4], 0.0);
        DatedQuantoForwardVanillaOption::new(
            d[1],
            d_reset,
            d_exp,
            true,
            ForwardVanillaPayout::Standard,
            Dual::from_value(1_000.0),
        )
        .unwrap()
        .with_payment_date(d_pay)
        .unwrap()
        .price(
            d0,
            d[0],
            &cd,
            &cf,
            &cq,
            &dc,
            ForwardVolSource::Constant(d[5]),
            ForwardVolSource::Constant(d[6]),
            d[7],
        )
        .unwrap()
    };
    for i in 0..8 {
        assert_close(
            adj.gradient(tv[i]),
            d1_q.d[i],
            1e-11 * d1_q.d[i].abs().max(1.0),
            "QuantoForward TapeVar == Dual",
        );
    }
    tape.clear();
}

#[test]
fn forward_start_keeps_the_curve_return_below_a_discount_ulp() {
    let t = Date::from_ymd(2026, 1, 2).unwrap();
    let clock = DayCounter::Act365Fixed;
    let r = Dual::<1>::variable(1e-20, 0);
    let c = Dual::from_value;
    let funding = FlatYield::new(t, r, 0.);
    let dividend = FlatYield::new(t, c(0.), 0.);
    let vol = ForwardVolSource::Constant(c(0.));
    for reset in [t, t.add_days(73)] {
        let expiry = reset.add_days(365);
        let vanilla = DatedForwardVanillaOption::new(
            c(1.),
            reset,
            expiry,
            true,
            ForwardVanillaPayout::Standard,
            c(1e18),
        )
        .unwrap();
        let quanto = DatedQuantoForwardVanillaOption::new(
            c(1.),
            reset,
            expiry,
            true,
            ForwardVanillaPayout::Standard,
            c(1e18),
        )
        .unwrap();
        for price in [
            vanilla
                .price(t, c(100.), &funding, &dividend, &clock, vol)
                .unwrap(),
            quanto
                .price(
                    t,
                    c(100.),
                    &funding,
                    &funding,
                    &dividend,
                    &clock,
                    vol,
                    vol,
                    c(0.),
                )
                .unwrap(),
        ] {
            assert_close(price.val, 1., 1e-14, "small return");
            assert_close(price.d[0] / 1e20, 1., 1e-14, "small return rho");
        }
    }
}

#[test]
fn forward_positive_volatility_keeps_vega_when_variance_underflows() {
    type D = Dual2<2>;
    let c = D::from_value;
    let d0 = Date::from_ymd(2026, 1, 2).unwrap();
    let dc = DayCounter::Act360;
    let flat = FlatYield::new(d0, c(0.), 0.);
    let option = DatedForwardVanillaOption::new(
        c(1.),
        d0,
        d0.add_days(360),
        true,
        ForwardVanillaPayout::Standard,
        c(1.),
    )
    .unwrap();
    let v = 1e-200;
    let eval = |source| {
        option
            .price(d0, c(100.), &flat, &flat, &dc, source)
            .unwrap()
    };
    let vol = [D::variable(v, 0), D::variable(v, 1)];
    let constant = eval(ForwardVolSource::Constant(vol[0]));
    let vega = 100. / std::f64::consts::TAU.sqrt();
    assert_close(constant.val / v, vega, 1e-12, "constant premium");
    assert_close(constant.d1[0], vega, 1e-12, "constant vega");
    let split = eval(ForwardVolSource::PiecewiseConstant {
        step_dates: &[d0.add_days(180)],
        vols: &vol,
    });
    assert_close(split.val / v, vega, 1e-12, "split premium");
    assert_close(split.d1[1], 0.5 * vega, 1e-12, "one-period vega");
    assert_close(
        split.d2[0][1] * v,
        -0.25 * vega,
        1e-12,
        "scaled mixed volga",
    );
}

#[test]
fn forward_and_quanto_zero_vol_atm_kink_consistent_across_dual_dual2_and_tapevar() {
    let d0 = Date::from_ymd(2025, 4, 10).unwrap();
    let d_reset = d0.add_days(180);
    let d_exp = d0.add_days(545);
    let dc = DayCounter::Act365Fixed;

    // Equal domestic, foreign, and dividend rates -> exact forward growth == 1.0 (ATM at moneyness = 1.0).
    let r = 0.03;

    // 1) Domestic `DatedForwardVanillaOption` pre-reset ATM with active zero vol:
    //    Dual<1>, Dual2<1>, and TapeVar ALL return `Err(DeterministicKink)`!
    let opt_d1 = DatedForwardVanillaOption::new(
        Dual::<1>::from_value(1.0),
        d_reset,
        d_exp,
        true,
        ForwardVanillaPayout::Standard,
        Dual::from_value(100.0),
    )
    .unwrap();
    let flat_d1 = FlatYield::new(d0, Dual::<1>::from_value(r), 0.0);
    assert!(matches!(
        opt_d1.price(
            d0,
            Dual::from_value(100.0),
            &flat_d1,
            &flat_d1,
            &dc,
            ForwardVolSource::Constant(Dual::variable(0.0, 0)),
        ),
        Err(ForwardQuantoVanillaError::DeterministicKink)
    ));
    // Passive zero vol succeeds with 0.0:
    let pass_d1 = opt_d1
        .price(
            d0,
            Dual::from_value(100.0),
            &flat_d1,
            &flat_d1,
            &dc,
            ForwardVolSource::Constant(Dual::from_value(0.0)),
        )
        .unwrap();
    assert_close(pass_d1.val, 0.0, 1e-15, "passive ATM zero vol == 0");
    assert_close(pass_d1.d[0], 0.0, 1e-15, "passive ATM zero vol deriv == 0");

    // PiecewiseConstant active zero vol on post-reset segment also triggers DeterministicKink:
    let pw_steps = [d_reset];
    let pw_vols_d1 = [Dual::from_value(0.20), Dual::variable(0.0, 0)];
    assert!(matches!(
        opt_d1.price(
            d0,
            Dual::from_value(100.0),
            &flat_d1,
            &flat_d1,
            &dc,
            ForwardVolSource::PiecewiseConstant {
                step_dates: &pw_steps,
                vols: &pw_vols_d1,
            },
        ),
        Err(ForwardQuantoVanillaError::DeterministicKink)
    ));

    // Dual2<1>:
    let opt_d2 = DatedForwardVanillaOption::new(
        Dual2::<1>::from_value(1.0),
        d_reset,
        d_exp,
        true,
        ForwardVanillaPayout::Standard,
        Dual2::from_value(100.0),
    )
    .unwrap();
    let flat_d2 = FlatYield::new(d0, Dual2::<1>::from_value(r), 0.0);
    assert!(matches!(
        opt_d2.price(
            d0,
            Dual2::from_value(100.0),
            &flat_d2,
            &flat_d2,
            &dc,
            ForwardVolSource::Constant(Dual2::variable(0.0, 0)),
        ),
        Err(ForwardQuantoVanillaError::DeterministicKink)
    ));

    // TapeVar (also verifies TapeScope rollback_on_err leaves tape untouched!):
    let guard = TapeScope::guard();
    let v_tv = TapeScope::with_active(|t| t.variable(0.0));
    let flat_tv = FlatYield::new(d0, Real::from_f64(r), 0.0);
    let opt_tv = DatedForwardVanillaOption::new(
        Real::from_f64(1.0),
        d_reset,
        d_exp,
        true,
        ForwardVanillaPayout::Standard,
        Real::from_f64(100.0),
    )
    .unwrap();
    let len_before = TapeScope::with_active(|t| t.len());
    assert!(matches!(
        opt_tv.price(
            d0,
            Real::from_f64(100.0),
            &flat_tv,
            &flat_tv,
            &dc,
            ForwardVolSource::Constant(v_tv),
        ),
        Err(ForwardQuantoVanillaError::DeterministicKink)
    ));
    assert_eq!(TapeScope::with_active(|t| t.len()), len_before);

    // 2) Quanto `DatedQuantoForwardVanillaOption` ATM zero equity vol also agrees across Dual/Dual2/TapeVar:
    let q_d1 = DatedQuantoForwardVanillaOption::new(
        Dual::<1>::from_value(1.0),
        d_reset,
        d_exp,
        true,
        ForwardVanillaPayout::Standard,
        Dual::from_value(100.0),
    )
    .unwrap();
    assert!(matches!(
        q_d1.price(
            d0,
            Dual::from_value(100.0),
            &flat_d1,
            &flat_d1,
            &flat_d1,
            &dc,
            ForwardVolSource::Constant(Dual::variable(0.0, 0)),
            ForwardVolSource::Constant(Dual::from_value(0.12)),
            Dual::from_value(0.35),
        ),
        Err(ForwardQuantoVanillaError::DeterministicKink)
    ));
    let q_d2 = DatedQuantoForwardVanillaOption::new(
        Dual2::<1>::from_value(1.0),
        d_reset,
        d_exp,
        true,
        ForwardVanillaPayout::Standard,
        Dual2::from_value(100.0),
    )
    .unwrap();
    assert!(matches!(
        q_d2.price(
            d0,
            Dual2::from_value(100.0),
            &flat_d2,
            &flat_d2,
            &flat_d2,
            &dc,
            ForwardVolSource::Constant(Dual2::variable(0.0, 0)),
            ForwardVolSource::Constant(Dual2::from_value(0.12)),
            Dual2::from_value(0.35),
        ),
        Err(ForwardQuantoVanillaError::DeterministicKink)
    ));
    let q_tv = DatedQuantoForwardVanillaOption::new(
        Real::from_f64(1.0),
        d_reset,
        d_exp,
        true,
        ForwardVanillaPayout::Standard,
        Real::from_f64(100.0),
    )
    .unwrap();
    assert!(matches!(
        q_tv.price(
            d0,
            Real::from_f64(100.0),
            &flat_tv,
            &flat_tv,
            &flat_tv,
            &dc,
            ForwardVolSource::Constant(v_tv),
            ForwardVolSource::Constant(Real::from_f64(0.12)),
            Real::from_f64(0.35),
        ),
        Err(ForwardQuantoVanillaError::DeterministicKink)
    ));
    assert_eq!(TapeScope::with_active(|t| t.len()), len_before);

    // 3) Off-ATM zero vol succeeds across Dual<1>, Dual2<1>, and TapeVar with exact intrinsic & zero vega/volga:
    let itm_d1 = DatedForwardVanillaOption::new(
        Dual::<1>::from_value(0.90),
        d_reset,
        d_exp,
        true,
        ForwardVanillaPayout::Standard,
        Dual::from_value(100.0),
    )
    .unwrap()
    .price(
        d0,
        Dual::from_value(100.0),
        &flat_d1,
        &flat_d1,
        &dc,
        ForwardVolSource::Constant(Dual::variable(0.0, 0)),
    )
    .unwrap();
    let itm_d2 = DatedForwardVanillaOption::new(
        Dual2::<1>::from_value(0.90),
        d_reset,
        d_exp,
        true,
        ForwardVanillaPayout::Standard,
        Dual2::from_value(100.0),
    )
    .unwrap()
    .price(
        d0,
        Dual2::from_value(100.0),
        &flat_d2,
        &flat_d2,
        &dc,
        ForwardVolSource::Constant(Dual2::variable(0.0, 0)),
    )
    .unwrap();
    let itm_tv = DatedForwardVanillaOption::new(
        Real::from_f64(0.90),
        d_reset,
        d_exp,
        true,
        ForwardVanillaPayout::Standard,
        Real::from_f64(100.0),
    )
    .unwrap()
    .price(
        d0,
        Real::from_f64(100.0),
        &flat_tv,
        &flat_tv,
        &dc,
        ForwardVolSource::Constant(v_tv),
    )
    .unwrap();
    let mut tape: ArenaTape = guard.stop().unwrap();
    let adj_itm = tape.gradient_from(itm_tv);
    assert!(itm_d1.val > 0.0);
    assert_close(
        itm_d1.val,
        itm_d2.val,
        1e-14,
        "off-ATM zero vol Dual == Dual2",
    );
    assert_close(
        itm_d1.val,
        itm_tv.val(),
        1e-14,
        "off-ATM zero vol Dual == TapeVar",
    );
    assert_close(itm_d1.d[0], 0.0, 1e-15, "off-ATM zero vol Dual vega == 0");
    assert_close(itm_d2.d1[0], 0.0, 1e-15, "off-ATM zero vol Dual2 vega == 0");
    assert_close(
        itm_d2.d2[0][0],
        0.0,
        1e-15,
        "off-ATM zero vol Dual2 volga == 0",
    );
    assert_close(
        adj_itm.gradient(v_tv),
        0.0,
        1e-15,
        "off-ATM zero vol TapeVar vega == 0",
    );
    tape.clear();
}
