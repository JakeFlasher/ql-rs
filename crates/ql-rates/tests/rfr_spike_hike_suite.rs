use ql_ad::{Dual, Dual2, Real, TapeScope};
use ql_curves::{FlatForwardCurve, YieldTermStructure};
use ql_rates::rfr::{RfrRateType, hw1f_rfr_caplet_price, hw1f_sofr_futures_rate_3m};
use ql_rates::rfr_spike_hike::*;
use ql_time::Date;

/// Smooth non-flat sloped yield curve `P(0, t) = exp(-(r0 * t + 0.5 * slope * t^2))`
/// supporting generic `<T: Real>` for curve-fit and AD verification.
#[derive(Clone, Copy, Debug)]
struct SlopedZeroCurve<T: Real = f64> {
    ref_date: Date,
    r0: T,
    slope: T,
}

impl<T: Real> YieldTermStructure<T> for SlopedZeroCurve<T> {
    fn reference_date(&self) -> Date {
        self.ref_date
    }
    fn discount_factor(&self, t: f64) -> T {
        (-(self.r0 * t + self.slope * (0.5 * t * t))).exp()
    }
    fn zero_rate(&self, t: f64) -> T {
        self.r0 + self.slope * (0.5 * t)
    }
    fn instantaneous_forward(&self, t: f64) -> T {
        self.r0 + self.slope * t
    }
}

fn ref_date() -> Date {
    Date::from_ymd(2025, 1, 2).unwrap()
}

fn sample_curve_f64() -> SlopedZeroCurve<f64> {
    SlopedZeroCurve {
        ref_date: ref_date(),
        r0: 0.042,
        slope: 0.0045,
    }
}

// ===========================================================================
// Oracle 1: Hull--White / Lyashenko--Mercurio zero-jump reduction & Ho--Lee
// ===========================================================================

#[test]
fn oracle1_hull_white_and_ho_lee_zero_jump_reduction() {
    let curve = sample_curve_f64();
    let notional = 1_000_000.0;
    let kappas = [0.0, 1e-7, 0.05, 0.35, 1.5];
    let sigma = 0.0115;
    let windows = [(0.0, 0.25), (0.25, 0.50), (1.0, 1.25), (2.0, 2.50)];
    let strikes = [0.025, 0.045, 0.065];

    for &kappa in &kappas {
        let model = SpikeHikeModel::hull_white(kappa, sigma, 0.042).unwrap();
        let fitted = model.fitted(&curve);

        for &(t0, t1) in &windows {
            // Exact match against rfr.rs Lyashenko-Mercurio Hull-White SOFR futures rate
            let fut_sh = fitted.sofr_futures_rate(t0, t1).unwrap();
            let fut_hw = hw1f_sofr_futures_rate_3m(&curve, kappa, sigma, t0, t1);
            assert!(
                (fut_sh - fut_hw).abs() < 1e-12,
                "futures mismatch kappa={kappa}, [{t0},{t1}]: sh={fut_sh}, hw={fut_hw}"
            );

            // Analytical Ho-Lee variance check at kappa = 0
            if kappa == 0.0 {
                let tau = t1 - t0;
                let (v_x, c_x) = model.ou_integrated_variance_and_cov(t0, t1);
                let v_hl = sigma * sigma * (tau * tau * t0 + tau.powi(3) / 3.0);
                let c_hl =
                    sigma * sigma * (0.5 * tau * t0 * t0 + tau * tau * t0 + tau.powi(3) / 3.0);
                assert!((v_x - v_hl).abs() < 1e-15);
                assert!((c_x - c_hl).abs() < 1e-15);
            }

            for &strike in &strikes {
                for is_cap in [true, false] {
                    let pv_hw = hw1f_rfr_caplet_price(
                        &curve,
                        kappa,
                        sigma,
                        t0,
                        t1,
                        strike,
                        notional,
                        is_cap,
                        RfrRateType::BackwardLooking,
                    );
                    let pv_mix = fitted
                        .price_compounded_caplet(t0, t1, strike, notional, is_cap)
                        .unwrap();
                    let pv_fft = model
                        .price_compounded_caplet_fourier_fitted(
                            &curve, t0, t1, strike, notional, is_cap,
                        )
                        .unwrap();
                    assert!(
                        (pv_mix - pv_hw).abs() <= 1e-12 * notional * 1e-3 + 1e-12,
                        "mixture vs HW mismatch kappa={kappa}, [{t0},{t1}], k={strike}, cap={is_cap}: {pv_mix} vs {pv_hw}"
                    );
                    assert!(
                        (pv_mix - pv_hw).abs() < 1e-9,
                        "abs mixture vs HW mismatch > 1e-9: {}",
                        (pv_mix - pv_hw).abs()
                    );
                    // Unit-notional exactness < 1e-12
                    let unit_mix = fitted
                        .price_compounded_caplet(t0, t1, strike, 1.0, is_cap)
                        .unwrap();
                    let unit_hw = hw1f_rfr_caplet_price(
                        &curve,
                        kappa,
                        sigma,
                        t0,
                        t1,
                        strike,
                        1.0,
                        is_cap,
                        RfrRateType::BackwardLooking,
                    );
                    assert!(
                        (unit_mix - unit_hw).abs() < 1e-12,
                        "unit mixture vs HW mismatch: {}",
                        (unit_mix - unit_hw).abs()
                    );
                    assert!(
                        (pv_fft - pv_hw).abs() < 1e-10 * notional,
                        "Fourier vs HW mismatch kappa={kappa}, [{t0},{t1}], k={strike}: {pv_fft} vs {pv_hw}"
                    );
                }
            }
        }
    }

    // Smoothness across kappa = 0 vs kappa = 1e-7
    let m0 = SpikeHikeModel::hull_white(0.0, sigma, 0.042).unwrap();
    let m_eps = SpikeHikeModel::hull_white(1e-7, sigma, 0.042).unwrap();
    let p0 = m0
        .price_compounded_caplet_fitted(&curve, 0.5, 0.75, 0.045, 1.0, true)
        .unwrap();
    let p_eps = m_eps
        .price_compounded_caplet_fitted(&curve, 0.5, 0.75, 0.045, 1.0, true)
        .unwrap();
    assert!((p0 - p_eps).abs() < 1e-9);
}

// ===========================================================================
// Oracle 2: Deterministic zero-vol hike & spike oracle
// ===========================================================================

#[test]
fn oracle2_deterministic_zero_vol_hike_and_spike() {
    let base_rate = 0.04;
    let meetings = vec![
        MeetingJump::deterministic(0.20, 0.0025).unwrap(),
        MeetingJump::deterministic(0.60, 0.0050).unwrap(),
        MeetingJump::deterministic(0.85, -0.0025).unwrap(),
    ];
    let spikes = vec![
        ScheduledSpike::deterministic(0.24, 0.01, 0.0030).unwrap(), // quarter-end
        ScheduledSpike::deterministic(0.74, 0.02, 0.0080).unwrap(), // turn-of-period
    ];
    let model = SpikeHikeModel::new(0.2, 0.0, base_rate, meetings, spikes, None).unwrap();

    // Closed-form integral of deterministic piecewise-constant rate over [a, b]
    let exact_step_integral = |a: f64, b: f64| -> f64 {
        let mut s = base_rate * (b - a);
        for &(tm, h) in &[(0.20, 0.0025), (0.60, 0.0050), (0.85, -0.0025)] {
            s += h * (b - a.max(tm)).max(0.0);
        }
        for &(ts, ds, amp) in &[(0.24_f64, 0.01_f64, 0.0030_f64), (0.74, 0.02, 0.0080)] {
            s += amp * ((ts + ds).min(b) - ts.max(a)).max(0.0);
        }
        s
    };

    for &t in &[0.0, 0.15, 0.245, 0.50, 0.75, 0.80, 1.25] {
        let p_mod = model.discount(t).unwrap();
        let p_exact = (-exact_step_integral(0.0, t)).exp();
        assert!(
            (p_mod - p_exact).abs() < 1e-13,
            "deterministic discount mismatch at t={t}: mod={p_mod}, exact={p_exact}"
        );
    }

    for &(t0, t1) in &[(0.10, 0.35), (0.50, 0.80), (0.70, 1.00)] {
        let tau = t1 - t0;
        let i01 = exact_step_integral(t0, t1);
        let p1 = (-exact_step_integral(0.0, t1)).exp();
        let fwd_exact = (i01.exp() - 1.0) / tau;

        let fwd_mod = model.compounded_forward(t0, t1).unwrap();
        let fut_mod = model.sofr_futures_rate(t0, t1).unwrap();
        let conv = model.sofr_futures_convexity(t0, t1).unwrap();
        assert!((fwd_mod - fwd_exact).abs() < 1e-13);
        assert!((fut_mod - fwd_exact).abs() < 1e-13);
        assert!(conv.abs() < 1e-13);

        for &k in &[0.02, fwd_exact, 0.07] {
            let kt = 1.0 + tau * k;
            let cap_exact = p1 * (i01.exp() - kt).max(0.0);
            let flr_exact = p1 * (kt - i01.exp()).max(0.0);
            let cap_mod = model.price_compounded_caplet(t0, t1, k, 1.0, true).unwrap();
            let flr_mod = model
                .price_compounded_caplet(t0, t1, k, 1.0, false)
                .unwrap();
            assert!((cap_mod - cap_exact).abs() < 1e-13);
            assert!((flr_mod - flr_exact).abs() < 1e-13);
        }
    }
}

// ===========================================================================
// Oracle 3: Exact curve-fit identity, Put--Call parity, >10 meetings, lambda->0
// ===========================================================================

fn build_full_spike_hike_model(include_poisson: bool, sigma: f64) -> SpikeHikeModel<f64> {
    let meetings = vec![
        MeetingJump::new(
            0.15,
            vec![(0.15, -0.0025), (0.45, 0.0), (0.30, 0.0025), (0.10, 0.0050)],
        )
        .unwrap(),
        MeetingJump::new(
            0.40,
            vec![(0.20, -0.0025), (0.40, 0.0), (0.30, 0.0025), (0.10, 0.0050)],
        )
        .unwrap(),
        MeetingJump::new(0.65, vec![(0.25, -0.0025), (0.50, 0.0), (0.25, 0.0025)]).unwrap(),
    ];
    let spikes = vec![
        ScheduledSpike::deterministic(0.245, 1.0 / 252.0, 0.0025).unwrap(),
        ScheduledSpike::gaussian(0.495, 2.0 / 252.0, 0.0035, 0.0015).unwrap(),
        ScheduledSpike::discrete(
            0.745,
            2.0 / 252.0,
            vec![(0.6, 0.0020), (0.3, 0.0060), (0.1, 0.0150)],
        )
        .unwrap(),
    ];
    let poisson = if include_poisson {
        Some(PoissonSpike::exponential(4.0, 35.0, 0.0080).unwrap())
    } else {
        None
    };
    SpikeHikeModel::new(0.18, sigma, 0.04, meetings, spikes, poisson).unwrap()
}

#[test]
fn oracle3_exact_curve_fit_and_put_call_parity_all_modes() {
    let curve = sample_curve_f64();

    // Case A: pure discrete meeting mixture + deterministic/Gaussian/discrete spikes
    let m_mix = build_full_spike_hike_model(false, 0.011);
    // Case B: Fourier path with exponential compound-Poisson spikes (sigma > 0)
    let m_pois = build_full_spike_hike_model(true, 0.011);
    // Case C: Fourier path with sigma = 0 (zero-Poisson atom extraction)
    let m_zero_vol_pois = build_full_spike_hike_model(true, 0.0);
    // Case D: Double-exponential Poisson + ShiftedExponential scheduled spike + 2-state Markov chain
    let markov = MarkovMeetingChain {
        initial_regime_probs: [0.6, 0.4],
        steps: vec![
            MarkovMeetingStep {
                time: 0.22,
                regime_outcomes: [
                    vec![(0.7, 0.0), (0.3, -0.0025)],
                    vec![(0.4, 0.0), (0.6, 0.0025)],
                ],
                transition: [[1.0, 0.0], [0.0, 1.0]],
            },
            MarkovMeetingStep {
                time: 0.58,
                regime_outcomes: [
                    vec![(0.6, -0.0025), (0.4, 0.0)],
                    vec![(0.3, 0.0), (0.7, 0.0025)],
                ],
                transition: [[0.8, 0.2], [0.25, 0.75]],
            },
        ],
    };
    let m_markov_de = SpikeHikeModel::new(
        0.12,
        0.0095,
        0.04,
        vec![],
        vec![ScheduledSpike::shifted_exponential(0.48, 3.0 / 252.0, 0.0010, 0.0050).unwrap()],
        Some(PoissonSpike::double_exponential(5.0, 25.0, 0.75, 0.0070, 0.0040).unwrap()),
    )
    .unwrap()
    .with_markov_meetings(markov)
    .unwrap();
    // Case E: Impulse-duration compound-Poisson spikes
    let m_impulse = SpikeHikeModel::new(
        0.10,
        0.010,
        0.04,
        vec![MeetingJump::new(0.35, vec![(0.5, 0.0), (0.5, 0.0025)]).unwrap()],
        vec![],
        Some(PoissonSpike::impulse_exponential(6.0, 3.0 / 252.0, 0.010).unwrap()),
    )
    .unwrap();
    // Case F: 12 meetings (>1024 naive combinations = 4^12 = 16.7M, collapsed via exact lattice merging)
    let many_meetings: Vec<_> = (1..=12)
        .map(|k| {
            MeetingJump::new(
                0.04 * k as f64,
                vec![(0.15, -0.0025), (0.50, 0.0), (0.25, 0.0025), (0.10, 0.0050)],
            )
            .unwrap()
        })
        .collect();
    let m_many = SpikeHikeModel::new(0.15, 0.010, 0.04, many_meetings, vec![], None).unwrap();

    let models = [
        ("mixture", &m_mix),
        ("poisson_exp", &m_pois),
        ("poisson_zero_vol", &m_zero_vol_pois),
        ("markov_double_exp", &m_markov_de),
        ("poisson_impulse", &m_impulse),
        ("twelve_meetings", &m_many),
    ];

    for &(name, mdl) in &models {
        let fitted = mdl.fitted(&curve);
        // 1. Exact initial yield curve recovery to < 1e-13 across all maturities
        for &t in &[0.0, 0.1, 0.25, 0.5, 0.75, 1.0, 2.0, 5.0] {
            let pm = curve.discount_factor(t);
            let p_fit = fitted.discount(t).unwrap();
            assert!(
                (p_fit - pm).abs() < 1e-13,
                "{name}: curve fit error at t={t}: {p_fit} vs {pm}"
            );
        }

        // 2. Exact Put-Call parity across strikes & maturities to < 1e-12
        for &(t0, t1) in &[(0.0, 0.25), (0.25, 0.75), (0.50, 1.00)] {
            let p0 = curve.discount_factor(t0);
            let p1 = curve.discount_factor(t1);
            let tau = t1 - t0;
            let notional = 10_000.0;
            for &strike in &[0.025, 0.044, 0.068] {
                let cap = fitted
                    .price_compounded_caplet(t0, t1, strike, notional, true)
                    .unwrap();
                let flr = fitted
                    .price_compounded_caplet(t0, t1, strike, notional, false)
                    .unwrap();
                let rhs = notional * (p0 - (1.0 + tau * strike) * p1);
                assert!(
                    ((cap - flr) - rhs).abs() < 1e-12 * notional.max(1.0),
                    "{name}: parity failed [{t0},{t1}], k={strike}: diff={} vs {rhs}",
                    cap - flr
                );
                assert!(
                    cap >= -1e-12 * notional && flr >= -1e-12 * notional,
                    "{name}: negative optionlet [{t0},{t1}], k={strike}: cap={cap:.3e}, flr={flr:.3e}"
                );
            }
        }
    }

    // 3. Seamless lambda_S -> 0 continuity between Fourier Poisson path and exact Black-76 mixture
    let mut m_tiny_pois = m_mix.clone();
    m_tiny_pois.poisson = Some(PoissonSpike::exponential(1e-10, 35.0, 0.0080).unwrap());
    for &strike in &[0.030, 0.045, 0.060] {
        let p_mix = m_mix
            .price_compounded_caplet_fitted(&curve, 0.25, 0.75, strike, 1.0, true)
            .unwrap();
        let p_tiny = m_tiny_pois
            .price_compounded_caplet_fitted(&curve, 0.25, 0.75, strike, 1.0, true)
            .unwrap();
        let p_fft = m_mix
            .price_compounded_caplet_fourier_fitted(&curve, 0.25, 0.75, strike, 1.0, true)
            .unwrap();
        assert!(
            (p_mix - p_fft).abs() < 1e-12,
            "mixture vs Fourier at lambda=0 mismatch: {p_mix} vs {p_fft}"
        );
        assert!(
            (p_mix - p_tiny).abs() < 1e-10,
            "lambda -> 0 continuity mismatch: {p_mix} vs {p_tiny}"
        );
    }

    // 4. Verify 12-meeting exact mixture matches Fourier to < 1e-12
    let p_many_mix = m_many
        .price_compounded_caplet_fitted(&curve, 0.50, 0.75, 0.045, 1.0, true)
        .unwrap();
    let p_many_fft = m_many
        .price_compounded_caplet_fourier_fitted(&curve, 0.50, 0.75, 0.045, 1.0, true)
        .unwrap();
    assert!(
        (p_many_mix - p_many_fft).abs() < 1e-12,
        "12-meeting mixture vs Fourier mismatch: {p_many_mix} vs {p_many_fft}"
    );
}

// ===========================================================================
// Oracle 4: Independent 200k-path Philox MC cross-check
// ===========================================================================

fn assert_within_3se(label: &str, analytic: f64, mc: McEstimate) {
    let diff = (analytic - mc.mean).abs();
    let bound = 3.0 * mc.std_err.max(1e-12) + 1e-11;
    assert!(
        diff <= bound,
        "{label}: analytic={analytic:.10}, mc={:.10} +/- {:.3e} (z={:.2})",
        mc.mean,
        mc.std_err,
        diff / mc.std_err.max(1e-15)
    );
}

#[test]
fn spike_hike_rejects_unrepresentable_discounts_strikes_and_samples() {
    let cfg = SpikeHikeMcConfig {
        num_paths: 2,
        ..Default::default()
    };
    let mut query = SpikeHikeMcQuery {
        t0: 0.0,
        t1: 2.0,
        strikes: vec![0.0],
        notional: 1.0,
        cf_u_values: vec![0.0],
    };
    let underflow = SpikeHikeModel::hull_white(0.0, 0.0, 1000.0).unwrap();
    assert!(underflow.discount(query.t1).is_err());
    assert!(simulate_spike_hike_mc(&underflow, &query, &cfg).is_err());

    let model = SpikeHikeModel::hull_white(0.0, 0.0, 1.0).unwrap();
    query.strikes[0] = f64::MAX;
    assert!(
        model
            .price_compounded_caplet(0.0, 2.0, f64::MAX, 1.0, true)
            .is_err()
    );
    assert!(simulate_spike_hike_mc(&model, &query, &cfg).is_err());

    query.strikes[0] = 0.0;
    query.cf_u_values[0] = f64::MAX;
    assert!(simulate_spike_hike_mc(&model, &query, &cfg).is_err());
}

#[test]
fn spike_hike_mc_keeps_single_observations_and_scales_large_cash_errors() {
    let model = SpikeHikeModel::hull_white(0.15, 0.1, 0.04).unwrap();
    let mut query = SpikeHikeMcQuery {
        t0: 0.25,
        t1: 1.25,
        strikes: vec![0.04],
        notional: 1.0,
        cf_u_values: vec![],
    };
    for paired in [false, true] {
        let mut cfg = SpikeHikeMcConfig {
            num_paths: if paired { 2 } else { 1 },
            seed: 42,
            antithetic_gaussian: paired,
        };
        let one = simulate_spike_hike_mc(&model, &query, &cfg).unwrap();
        assert!(one.discount_t1.mean > 0.0);
        assert_eq!(one.discount_t1.std_err, 0.0);
        cfg.num_paths = 32;
        let unit = simulate_spike_hike_mc(&model, &query, &cfg).unwrap();
        query.notional = 1e200;
        let large = simulate_spike_hike_mc(&model, &query, &cfg).unwrap();
        for (scaled, base) in [
            (large.caplet_prices[0], unit.caplet_prices[0]),
            (large.floorlet_prices[0], unit.floorlet_prices[0]),
        ] {
            assert!(base.std_err > 0.0);
            assert!((scaled.mean / query.notional - base.mean).abs() < 1e-14);
            assert!((scaled.std_err / query.notional - base.std_err).abs() < 1e-14);
        }
        query.notional = 1.0;
    }
}

#[test]
fn oracle4_philox_mc_full_4_component_crosscheck() {
    let curve = sample_curve_f64();
    let model = SpikeHikeModel::new(
        0.15,
        0.012,
        0.042,
        vec![
            MeetingJump::new(
                0.20,
                vec![(0.15, -0.0025), (0.40, 0.0), (0.35, 0.0025), (0.10, 0.0050)],
            )
            .unwrap(),
            MeetingJump::new(
                0.45,
                vec![(0.20, -0.0025), (0.45, 0.0), (0.25, 0.0025), (0.10, 0.0050)],
            )
            .unwrap(),
            MeetingJump::new(0.70, vec![(0.30, -0.0025), (0.40, 0.0), (0.30, 0.0025)]).unwrap(),
        ],
        vec![
            ScheduledSpike::gaussian(0.48, 4.0 / 252.0, 0.0050, 0.0025).unwrap(),
            ScheduledSpike::shifted_exponential(0.73, 3.0 / 252.0, 0.0015, 0.0060).unwrap(),
        ],
        Some(PoissonSpike::exponential(5.0, 30.0, 0.0120).unwrap()),
    )
    .unwrap();

    let t0 = 0.35;
    let t1 = 0.85;
    let strikes = vec![0.030, 0.044, 0.060];
    let cf_u = vec![2.5, 10.0, 35.0];
    let query = SpikeHikeMcQuery {
        t0,
        t1,
        strikes: strikes.clone(),
        notional: 100.0,
        cf_u_values: cf_u.clone(),
    };
    let cfg = SpikeHikeMcConfig {
        num_paths: 200_000,
        seed: 20_240_817,
        antithetic_gaussian: true,
    };

    let mc = simulate_spike_hike_mc_fitted(&model, &curve, &query, &cfg).unwrap();
    let fitted = model.fitted(&curve);

    // 1. Curve-fitted discount factor P(0, t1)
    assert_within_3se("discount_t1", fitted.discount(t1).unwrap(), mc.discount_t1);

    // 2. SOFR futures rate & positive convexity adjustment
    let fut = fitted.sofr_futures_rate(t0, t1).unwrap();
    let conv = fitted.sofr_futures_convexity(t0, t1).unwrap();
    assert!(
        conv > 0.0,
        "expected positive SOFR futures convexity, got {conv}"
    );
    assert_within_3se("sofr_futures_rate", fut, mc.sofr_futures_rate);

    // 3. Characteristic functions under BOTH Q and Q^{t1}
    for (idx, &u) in cf_u.iter().enumerate() {
        let cf_q = fitted
            .integrated_rate_char_func(
                t0,
                t1,
                Complex::from_f64(u, 0.0),
                PricingMeasure::RiskNeutral,
            )
            .unwrap();
        let cf_t1 = fitted
            .integrated_rate_char_func(t0, t1, Complex::from_f64(u, 0.0), PricingMeasure::ForwardT1)
            .unwrap();
        assert_within_3se(&format!("Q_cf_re(u={u})"), cf_q.re, mc.q_char_func_re[idx]);
        assert_within_3se(&format!("Q_cf_im(u={u})"), cf_q.im, mc.q_char_func_im[idx]);
        assert_within_3se(
            &format!("T1_cf_re(u={u})"),
            cf_t1.re,
            mc.t1_char_func_re[idx],
        );
        assert_within_3se(
            &format!("T1_cf_im(u={u})"),
            cf_t1.im,
            mc.t1_char_func_im[idx],
        );
    }

    // 4. Compounded caplets & floorlets across strikes
    for (idx, &k) in strikes.iter().enumerate() {
        let cap = fitted
            .price_compounded_caplet(t0, t1, k, 100.0, true)
            .unwrap();
        let flr = fitted
            .price_compounded_caplet(t0, t1, k, 100.0, false)
            .unwrap();
        assert_within_3se(&format!("caplet(k={k})"), cap, mc.caplet_prices[idx]);
        assert_within_3se(&format!("floorlet(k={k})"), flr, mc.floorlet_prices[idx]);
    }
}

#[test]
fn oracle4_philox_mc_markov_double_exp_and_zero_vol_atom() {
    let curve = sample_curve_f64();

    // A: 2-state Markov chain + double-exponential Poisson + impulse check
    let markov = MarkovMeetingChain {
        initial_regime_probs: [0.55, 0.45],
        steps: vec![
            MarkovMeetingStep {
                time: 0.18,
                regime_outcomes: [
                    vec![(0.75, -0.0025), (0.25, 0.0)],
                    vec![(0.30, 0.0), (0.70, 0.0050)],
                ],
                transition: [[1.0, 0.0], [0.0, 1.0]],
            },
            MarkovMeetingStep {
                time: 0.45,
                regime_outcomes: [
                    vec![(0.60, -0.0025), (0.40, 0.0)],
                    vec![(0.25, 0.0), (0.75, 0.0050)],
                ],
                transition: [[0.85, 0.15], [0.20, 0.80]],
            },
        ],
    };
    let mdl_mk = SpikeHikeModel::new(
        0.10,
        0.008,
        0.04,
        vec![],
        vec![],
        Some(PoissonSpike::double_exponential(4.5, 25.0, 0.70, 0.010, 0.006).unwrap()),
    )
    .unwrap()
    .with_markov_meetings(markov)
    .unwrap();

    let query = SpikeHikeMcQuery {
        t0: 0.25,
        t1: 0.75,
        strikes: vec![0.035, 0.045, 0.055],
        notional: 100.0,
        cf_u_values: vec![12.0],
    };
    let cfg = SpikeHikeMcConfig {
        num_paths: 200_000,
        seed: 9991,
        antithetic_gaussian: true,
    };
    let mc_mk = simulate_spike_hike_mc_fitted(&mdl_mk, &curve, &query, &cfg).unwrap();
    let f_mk = mdl_mk.fitted(&curve);
    assert_within_3se(
        "markov_fut",
        f_mk.sofr_futures_rate(0.25, 0.75).unwrap(),
        mc_mk.sofr_futures_rate,
    );
    for (i, &k) in query.strikes.iter().enumerate() {
        assert_within_3se(
            &format!("markov_cap(k={k})"),
            f_mk.price_compounded_caplet(0.25, 0.75, k, 100.0, true)
                .unwrap(),
            mc_mk.caplet_prices[i],
        );
    }

    // B: Zero Gaussian vol (sigma = 0) + meetings + impulse-duration Poisson spikes (atom split)
    let mdl_atom = SpikeHikeModel::new(
        0.10,
        0.0,
        0.04,
        vec![MeetingJump::new(0.40, vec![(0.4, 0.0), (0.6, 0.0050)]).unwrap()],
        vec![],
        Some(PoissonSpike::impulse_exponential(6.0, 4.0 / 252.0, 0.015).unwrap()),
    )
    .unwrap();
    let query_atom = SpikeHikeMcQuery {
        t0: 0.25,
        t1: 0.75,
        strikes: vec![0.035, 0.043, 0.047],
        notional: 100.0,
        cf_u_values: vec![12.0],
    };
    let mc_atom = simulate_spike_hike_mc_fitted(&mdl_atom, &curve, &query_atom, &cfg).unwrap();
    let f_atom = mdl_atom.fitted(&curve);
    assert_within_3se(
        "atom_fut",
        f_atom.sofr_futures_rate(0.25, 0.75).unwrap(),
        mc_atom.sofr_futures_rate,
    );
    for (i, &k) in query_atom.strikes.iter().enumerate() {
        assert_within_3se(
            &format!("atom_cap(k={k})"),
            f_atom
                .price_compounded_caplet(0.25, 0.75, k, 100.0, true)
                .unwrap(),
            mc_atom.caplet_prices[i],
        );
    }
}

// ===========================================================================
// Oracle 5: Calibration, <T: Real> AD parity (Dual, Dual2, TapeVar), 0-leak
// ===========================================================================

fn binary_meeting_model<T: Real>(p: T) -> SpikeHikeModel<T> {
    let jump = MeetingJump::new(
        0.1,
        vec![(T::one() - p, T::zero()), (p, T::from_f64(0.0025))],
    )
    .unwrap();
    SpikeHikeModel::new(
        T::from_f64(0.15),
        T::from_f64(0.009),
        T::from_f64(0.045),
        vec![jump],
        vec![],
        None,
    )
    .unwrap()
}

#[test]
fn meeting_fit_and_quote_risk_ignore_common_weight_scale() {
    let periods = [(0., 0.25), (0.25, 0.50)];
    let rates =
        |p| periods.map(|(t0, t1)| binary_meeting_model(p).sofr_futures_rate(t0, t1).unwrap());
    // Futures rates are affine in a single jump probability.
    let (a, b, targets) = (rates(0.), rates(1.), rates(0.85));
    let slopes = [b[0] - a[0], b[1] - a[1]];
    let cfg = MeetingCalibrationConfig::default();
    let prior = binary_meeting_model(Dual2::<1>::from_value(0.5));
    for weight in [1e-240, 0.01, 1., 1e240] {
        let quotes = [0, 1].map(|i| MeetingCalibrationQuote::SofrFuture {
            t0: periods[i].0,
            t1: periods[i].1,
            rate: if i == 0 {
                Dual2::variable(targets[i], 0)
            } else {
                Dual2::from_value(targets[i])
            },
            weight,
        });
        for n in 1..=2 {
            let result = calibrate_meeting_probabilities(&prior, &quotes[..n], &cfg).unwrap();
            let p = result.model.meetings[0].outcomes[1].0;
            let dp = slopes[0] / slopes[..n].iter().map(|s| s * s).sum::<f64>();
            assert!((p.val - 0.85).abs() < 1e-8, "weight={weight} p={p:?}");
            assert!(
                (p.d1[0] - dp).abs() < 1e-5,
                "weight={weight} dp={dp:?} p={p:?}"
            );
            assert!(p.d2[0][0].abs() < 1e-3, "weight={weight} p={p:?}");
            let d_logit = result.sensitivity.jvp(&[1., 0.][..n])[0];
            assert!((d_logit * p.val * (1. - p.val) - dp).abs() < 1e-5);
            let v = result.model.sofr_futures_rate(0., 0.25).unwrap();
            assert_eq!(result.residuals[0].val, (v.val - targets[0]) * weight);
        }
    }
}

#[test]
fn fitted_binary_probability_is_affine_in_futures_quotes() {
    type J = ql_ad::Jet1<Dual2<1>>;
    let prior = binary_meeting_model(J::from_f64(0.5));
    let rate = |p, t| {
        binary_meeting_model(p)
            .sofr_futures_rate(t, t + 0.25)
            .unwrap()
    };
    // A unit probability shift moves each of the two prices by its slope.
    let quotes = [0., 0.25].map(|t0| {
        let p = J::variable(Dual2::variable(0.85, 0));
        MeetingCalibrationQuote::SofrFuture {
            t0,
            t1: t0 + 0.25,
            rate: J::from_f64(rate(0.85, t0)) + (p - p.val()) * (rate(1., t0) - rate(0., t0)),
            weight: 1.,
        }
    });
    for n in 1..=2 {
        let fit =
            calibrate_meeting_probabilities(&prior, &quotes[..n], &Default::default()).unwrap();
        let p = fit.model.meetings[0].outcomes[1].0;
        assert!((p.dv.val - 1.).abs() < 1e-9, "{p:?}");
        assert!(p.dv.d2[0][0].abs() < 1e-7, "{p:?}");
    }
}

#[test]
fn regularized_meeting_fit_is_invariant_to_scaling_the_objective() {
    let model = |p: [f64; 2]| {
        let jumps = p
            .into_iter()
            .enumerate()
            .map(|(i, p)| {
                MeetingJump::new(0.10 + 0.25 * i as f64, vec![(1. - p, 0.), (p, 0.0025)]).unwrap()
            })
            .collect();
        SpikeHikeModel::new(0.15, 0.009, 0.045, jumps, vec![], None).unwrap()
    };
    let prior = model([0.4, 0.65]);
    let truth = model([0.83, 0.491]);
    let fit = |w: f64| {
        let quotes: Vec<_> = [(0., 0.25), (0.25, 0.5), (0., 0.5), (0., 0.125)]
            .into_iter()
            .enumerate()
            .map(|(i, (t0, t1))| MeetingCalibrationQuote::SofrFuture {
                t0,
                t1,
                rate: truth.sofr_futures_rate(t0, t1).unwrap(),
                weight: w * (1. + i as f64),
            })
            .collect();
        let cfg = MeetingCalibrationConfig {
            l2_regularization: 1e-4 * w * w / 1e4,
            entropy_regularization: 3e-4 * w * w / 1e4,
            ..Default::default()
        };
        calibrate_meeting_probabilities(&prior, &quotes, &cfg)
            .unwrap()
            .logits
    };
    let base = fit(1.);
    for w in [1e-20, 1e15] {
        let other = fit(w);
        for (&x, &y) in base.iter().zip(&other) {
            assert!(
                (x - y).abs() < 1e-8,
                "weight={w} logits={other:?} baseline={base:?}"
            );
        }
    }
}

#[test]
fn a_quote_ending_before_the_meeting_cannot_identify_its_probability() {
    fn fit<T: Real>(quote: T) -> Result<MeetingCalibrationResult<T>, SpikeHikeError> {
        let quotes = [MeetingCalibrationQuote::SofrFuture {
            t0: 0.,
            t1: 0.09,
            rate: quote,
            weight: 1.,
        }];
        calibrate_meeting_probabilities(
            &binary_meeting_model(T::from_f64(0.5)),
            &quotes,
            &MeetingCalibrationConfig::default(),
        )
    }
    let rate = binary_meeting_model(0.85)
        .sofr_futures_rate(0., 0.09)
        .unwrap();
    assert!(matches!(fit(rate), Err(SpikeHikeError::IftLiftFailed(_))));
    let _guard = TapeScope::guard();
    let quote = TapeScope::with_active(|t| t.input(rate));
    let before = TapeScope::with_active(|t| t.len());
    assert!(matches!(fit(quote), Err(SpikeHikeError::IftLiftFailed(_))));
    assert_eq!(before, TapeScope::with_active(|t| t.len()));
}

#[test]
fn oracle5_meeting_calibration_repricing_and_regularization() {
    // 1. Exact square 4-meeting calibration to SOFR futures + OIS forwards
    let true_probs = [0.22, 0.68, 0.35, 0.81];
    let times = [0.10, 0.35, 0.60, 0.85];
    let true_meetings: Vec<_> = times
        .iter()
        .zip(true_probs)
        .map(|(&t, p)| MeetingJump::new(t, vec![(1.0 - p, 0.0), (p, 0.0025)]).unwrap())
        .collect();
    let true_model = SpikeHikeModel::new(
        0.15,
        0.009,
        0.045,
        true_meetings,
        vec![ScheduledSpike::deterministic(0.245, 2.0 / 252.0, 0.0020).unwrap()],
        Some(PoissonSpike::exponential(3.0, 40.0, 0.0050).unwrap()),
    )
    .unwrap();

    let windows = [(0.0, 0.25), (0.25, 0.50), (0.50, 0.75), (0.75, 1.00)];
    let quotes: Vec<_> = windows
        .iter()
        .enumerate()
        .map(|(i, &(t0, t1))| {
            if i % 2 == 0 {
                MeetingCalibrationQuote::SofrFuture {
                    t0,
                    t1,
                    rate: true_model.sofr_futures_rate(t0, t1).unwrap(),
                    weight: 100.0,
                }
            } else {
                MeetingCalibrationQuote::OisForward {
                    t0,
                    t1,
                    rate: true_model.compounded_forward(t0, t1).unwrap(),
                    weight: 100.0,
                }
            }
        })
        .collect();

    let prior_meetings: Vec<_> = times
        .iter()
        .map(|&t| MeetingJump::new(t, vec![(0.5, 0.0), (0.5, 0.0025)]).unwrap())
        .collect();
    let mut prior_model = true_model.clone();
    prior_model.meetings = prior_meetings;

    let res = calibrate_meeting_probabilities(
        &prior_model,
        &quotes,
        &MeetingCalibrationConfig::default(),
    )
    .unwrap();
    assert!(
        res.max_abs_error < 1e-10,
        "synthetic futures/OIS strip repricing error too large: {:.3e}",
        res.max_abs_error
    );
    for (m, &p_true) in true_probs.iter().enumerate() {
        let p_cal = res.model.meetings[m].outcomes[1].0;
        assert!(
            (p_cal - p_true).abs() < 1e-8,
            "meeting {m} prob recovery mismatch: cal={p_cal}, true={p_true}"
        );
    }

    // 2. Under-identified 8-meeting multi-outcome strip stabilized by L2 + KL-entropy regularization
    let many_times: Vec<f64> = (1..=8).map(|k| 0.125 * k as f64 - 0.05).collect();
    let prior_8: Vec<_> = many_times
        .iter()
        .map(|&t| MeetingJump::new(t, vec![(0.2, -0.0025), (0.5, 0.0), (0.3, 0.0025)]).unwrap())
        .collect();
    let base_8 = SpikeHikeModel::new(0.15, 0.008, 0.045, prior_8, vec![], None).unwrap();
    let quotes_8: Vec<_> = (0..4)
        .map(|k| {
            let t0 = 0.25 * k as f64;
            let t1 = t0 + 0.25;
            MeetingCalibrationQuote::SofrFuture {
                t0,
                t1,
                rate: 0.046 + 0.0005 * k as f64,
                weight: 100.0,
            }
        })
        .collect();
    let cfg_reg = MeetingCalibrationConfig {
        l2_regularization: 1e-4,
        entropy_regularization: 5e-4,
        ..Default::default()
    };
    let res_8 = calibrate_meeting_probabilities(&base_8, &quotes_8, &cfg_reg).unwrap();
    assert!(res_8.max_abs_error < 5e-4);
    for m in &res_8.model.meetings {
        let s: f64 = m.outcomes.iter().map(|&(p, _)| p).sum();
        assert!((s - 1.0).abs() < 1e-12);
        assert!(m.outcomes.iter().all(|&(p, _)| p > 0.0 && p < 1.0));
    }
}

#[test]
fn oracle5_direct_pricing_ad_parity_dual_dual2_tapevar() {
    // Test AD parity on BOTH mixture path (including kappa=0 Ho-Lee) and Fourier Poisson path
    let eval_caplet = |kappa: f64, sigma: f64, r0: f64, strike: f64, lam: f64, mu: f64| -> f64 {
        let curve = FlatForwardCurve::new(ref_date(), r0);
        let poisson = if lam > 0.0 {
            Some(PoissonSpike::exponential(lam, 30.0, mu).unwrap())
        } else {
            None
        };
        let mdl = SpikeHikeModel::new(
            kappa,
            sigma,
            r0,
            vec![
                MeetingJump::new(0.40, vec![(0.35, -0.0025), (0.40, 0.0), (0.25, 0.0025)]).unwrap(),
            ],
            vec![ScheduledSpike::gaussian(0.48, 3.0 / 252.0, 0.003, 0.001).unwrap()],
            poisson,
        )
        .unwrap();
        mdl.price_compounded_caplet_fitted(&curve, 0.25, 0.75, strike, 100.0, true)
            .unwrap()
    };

    let scenarios = [
        ("ho_lee_mixture", [0.0, 0.011, 0.045, 0.046, 0.0, 0.008]),
        (
            "full_fourier_poisson",
            [0.18, 0.012, 0.045, 0.046, 4.0, 0.008],
        ),
    ];

    for (name, p) in scenarios {
        let [k0, s0, r0, str0, lam0, mu0] = p;
        let has_pois = lam0 > 0.0;

        // 1. Dual<6> forward-mode 1st derivatives
        let d_vars: [Dual<6>; 6] = std::array::from_fn(|i| Dual::variable(p[i], i));
        let curve_d = FlatForwardCurve::new(ref_date(), d_vars[2]);
        let mdl_d = SpikeHikeModel::new(
            d_vars[0],
            d_vars[1],
            d_vars[2],
            vec![
                MeetingJump::new(
                    0.40,
                    vec![
                        (Dual::from_value(0.35), Dual::from_value(-0.0025)),
                        (Dual::from_value(0.40), Dual::from_value(0.0)),
                        (Dual::from_value(0.25), Dual::from_value(0.0025)),
                    ],
                )
                .unwrap(),
            ],
            vec![
                ScheduledSpike::gaussian(
                    0.48,
                    3.0 / 252.0,
                    Dual::from_value(0.003),
                    Dual::from_value(0.001),
                )
                .unwrap(),
            ],
            if has_pois {
                Some(
                    PoissonSpike::exponential(d_vars[4], Dual::from_value(30.0), d_vars[5])
                        .unwrap(),
                )
            } else {
                None
            },
        )
        .unwrap();
        let pv_d = mdl_d
            .price_compounded_caplet_fitted(
                &curve_d,
                0.25,
                0.75,
                d_vars[3],
                Dual::from_value(100.0),
                true,
            )
            .unwrap();
        let fut_d = mdl_d
            .sofr_futures_rate_fitted(&curve_d, 0.25, 0.75)
            .unwrap();

        // 2. Dual2<2> 1st & 2nd derivatives wrt (sigma, strike)
        let s_d2 = Dual2::<2>::variable(s0, 0);
        let k_d2 = Dual2::<2>::variable(str0, 1);
        let curve_d2 = FlatForwardCurve::new(ref_date(), Dual2::from_value(r0));
        let mdl_d2 = SpikeHikeModel::new(
            Dual2::from_value(k0),
            s_d2,
            Dual2::from_value(r0),
            vec![
                MeetingJump::new(
                    0.40,
                    vec![
                        (Dual2::from_value(0.35), Dual2::from_value(-0.0025)),
                        (Dual2::from_value(0.40), Dual2::from_value(0.0)),
                        (Dual2::from_value(0.25), Dual2::from_value(0.0025)),
                    ],
                )
                .unwrap(),
            ],
            vec![
                ScheduledSpike::gaussian(
                    0.48,
                    3.0 / 252.0,
                    Dual2::from_value(0.003),
                    Dual2::from_value(0.001),
                )
                .unwrap(),
            ],
            if has_pois {
                Some(
                    PoissonSpike::exponential(
                        Dual2::from_value(lam0),
                        Dual2::from_value(30.0),
                        Dual2::from_value(mu0),
                    )
                    .unwrap(),
                )
            } else {
                None
            },
        )
        .unwrap();
        let pv_d2 = mdl_d2
            .price_compounded_caplet_fitted(
                &curve_d2,
                0.25,
                0.75,
                k_d2,
                Dual2::from_value(100.0),
                true,
            )
            .unwrap();

        // 3. TapeVar reverse-mode gradient
        let _guard = TapeScope::guard();
        let tv: Vec<_> = p
            .iter()
            .map(|&v| TapeScope::with_active(|t| t.input(v)))
            .collect();
        let curve_t = FlatForwardCurve::new(ref_date(), tv[2]);
        let mdl_t = SpikeHikeModel::new(
            tv[0],
            tv[1],
            tv[2],
            vec![
                MeetingJump::new(
                    0.40,
                    vec![
                        (
                            ql_ad::TapeVar::from_f64(0.35),
                            ql_ad::TapeVar::from_f64(-0.0025),
                        ),
                        (
                            ql_ad::TapeVar::from_f64(0.40),
                            ql_ad::TapeVar::from_f64(0.0),
                        ),
                        (
                            ql_ad::TapeVar::from_f64(0.25),
                            ql_ad::TapeVar::from_f64(0.0025),
                        ),
                    ],
                )
                .unwrap(),
            ],
            vec![
                ScheduledSpike::gaussian(
                    0.48,
                    3.0 / 252.0,
                    ql_ad::TapeVar::from_f64(0.003),
                    ql_ad::TapeVar::from_f64(0.001),
                )
                .unwrap(),
            ],
            if has_pois {
                Some(
                    PoissonSpike::exponential(tv[4], ql_ad::TapeVar::from_f64(30.0), tv[5])
                        .unwrap(),
                )
            } else {
                None
            },
        )
        .unwrap();
        let pv_t = mdl_t
            .price_compounded_caplet_fitted(
                &curve_t,
                0.25,
                0.75,
                tv[3],
                ql_ad::TapeVar::from_f64(100.0),
                true,
            )
            .unwrap();
        let adj = TapeScope::gradient_from(pv_t);

        // Central FD checks (forward diff for kappa=0 boundary)
        let steps = [1e-6, 1e-6, 1e-6, 1e-6, 1e-5, 1e-6];
        let n_check = if has_pois { 6 } else { 4 };
        for i in 0..n_check {
            let h = steps[i];
            let fd = if i == 0 && k0 == 0.0 {
                // One-sided 2nd-order forward FD at kappa = 0 boundary
                let f0 = eval_caplet(k0, s0, r0, str0, lam0, mu0);
                let f1 = eval_caplet(k0 + h, s0, r0, str0, lam0, mu0);
                let f2 = eval_caplet(k0 + 2.0 * h, s0, r0, str0, lam0, mu0);
                (-3.0 * f0 + 4.0 * f1 - f2) / (2.0 * h)
            } else {
                let mut pp = p;
                let mut pm = p;
                pp[i] += h;
                pm[i] -= h;
                (eval_caplet(pp[0], pp[1], pp[2], pp[3], pp[4], pp[5])
                    - eval_caplet(pm[0], pm[1], pm[2], pm[3], pm[4], pm[5]))
                    / (2.0 * h)
            };
            let tol = 1e-5 * (1.0 + fd.abs());
            assert!(
                (pv_d.d[i] - fd).abs() < tol,
                "{name} Dual d[{i}]: ad={}, fd={fd}",
                pv_d.d[i]
            );
            let g_tv = adj.gradient(tv[i]);
            assert!(
                (g_tv - fd).abs() < tol,
                "{name} TapeVar adj[{i}]: ad={g_tv}, fd={fd}"
            );
            assert!(
                (pv_d.d[i] - g_tv).abs() < 1e-10 * (1.0 + fd.abs()),
                "{name} Dual vs TapeVar mismatch at {i}"
            );
        }

        // Dual2 2nd derivatives wrt (sigma, strike) vs central FD
        let (hs, hk) = (2e-5, 2e-5);
        let f00 = eval_caplet(k0, s0, r0, str0, lam0, mu0);
        let d2_ss = (eval_caplet(k0, s0 + hs, r0, str0, lam0, mu0) - 2.0 * f00
            + eval_caplet(k0, s0 - hs, r0, str0, lam0, mu0))
            / (hs * hs);
        let d2_kk = (eval_caplet(k0, s0, r0, str0 + hk, lam0, mu0) - 2.0 * f00
            + eval_caplet(k0, s0, r0, str0 - hk, lam0, mu0))
            / (hk * hk);
        let d2_sk = (eval_caplet(k0, s0 + hs, r0, str0 + hk, lam0, mu0)
            - eval_caplet(k0, s0 + hs, r0, str0 - hk, lam0, mu0)
            - eval_caplet(k0, s0 - hs, r0, str0 + hk, lam0, mu0)
            + eval_caplet(k0, s0 - hs, r0, str0 - hk, lam0, mu0))
            / (4.0 * hs * hk);
        assert!((pv_d2.d2[0][0] - d2_ss).abs() < 1e-3 * (1.0 + d2_ss.abs()));
        assert!((pv_d2.d2[1][1] - d2_kk).abs() < 1e-3 * (1.0 + d2_kk.abs()));
        assert!((pv_d2.d2[0][1] - d2_sk).abs() < 1e-3 * (1.0 + d2_sk.abs()));

        // Also check sofr_futures_rate Dual derivative wrt sigma
        let eval_fut = |sig: f64| -> f64 {
            let curve = FlatForwardCurve::new(ref_date(), r0);
            let poisson = if has_pois {
                Some(PoissonSpike::exponential(lam0, 30.0, mu0).unwrap())
            } else {
                None
            };
            let mdl = SpikeHikeModel::new(
                k0,
                sig,
                r0,
                vec![
                    MeetingJump::new(0.40, vec![(0.35, -0.0025), (0.40, 0.0), (0.25, 0.0025)])
                        .unwrap(),
                ],
                vec![ScheduledSpike::gaussian(0.48, 3.0 / 252.0, 0.003, 0.001).unwrap()],
                poisson,
            )
            .unwrap();
            mdl.sofr_futures_rate_fitted(&curve, 0.25, 0.75).unwrap()
        };
        let fut_fd_s = (eval_fut(s0 + 1e-6) - eval_fut(s0 - 1e-6)) / 2e-6;
        assert!((fut_d.d[1] - fut_fd_s).abs() < 1e-8 * (1.0 + fut_fd_s.abs()));
    }
}

#[test]
fn oracle5_calibrated_meeting_and_sigma_ift_ad_parity() {
    // A. Meeting probability calibration IFT AD (Dual, Dual2, TapeVar, IftSystemSensitivity)
    let base_f64 = SpikeHikeModel::new(
        0.15,
        0.010,
        0.045,
        vec![
            MeetingJump::new(0.15, vec![(0.5, 0.0), (0.5, 0.0025)]).unwrap(),
            MeetingJump::new(0.45, vec![(0.5, 0.0), (0.5, 0.0025)]).unwrap(),
        ],
        vec![],
        None,
    )
    .unwrap();
    let q0 = [0.0456, 0.0470];
    let run_cal_f64 = |q: [f64; 2], l2: f64, kl: f64| -> [f64; 2] {
        let quotes = [
            MeetingCalibrationQuote::SofrFuture {
                t0: 0.0,
                t1: 0.30,
                rate: q[0],
                weight: 100.0,
            },
            MeetingCalibrationQuote::OisForward {
                t0: 0.30,
                t1: 0.65,
                rate: q[1],
                weight: 100.0,
            },
        ];
        let cfg = MeetingCalibrationConfig {
            l2_regularization: l2,
            entropy_regularization: kl,
            ..Default::default()
        };
        let r = calibrate_meeting_probabilities(&base_f64, &quotes, &cfg).unwrap();
        [
            r.model.meetings[0].outcomes[1].0,
            r.model.meetings[1].outcomes[1].0,
        ]
    };

    for (label, l2, kl) in [
        ("square_exact", 0.0, 0.0),
        ("regularized_l2_kl", 1e-4, 2e-4),
    ] {
        let cfg = MeetingCalibrationConfig {
            l2_regularization: l2,
            entropy_regularization: kl,
            ..Default::default()
        };
        // Dual<2>
        let base_d = SpikeHikeModel::new(
            Dual::from_value(0.15),
            Dual::from_value(0.010),
            Dual::from_value(0.045),
            vec![
                MeetingJump::new(
                    0.15,
                    vec![
                        (Dual::from_value(0.5), Dual::from_value(0.0)),
                        (Dual::from_value(0.5), Dual::from_value(0.0025)),
                    ],
                )
                .unwrap(),
                MeetingJump::new(
                    0.45,
                    vec![
                        (Dual::from_value(0.5), Dual::from_value(0.0)),
                        (Dual::from_value(0.5), Dual::from_value(0.0025)),
                    ],
                )
                .unwrap(),
            ],
            vec![],
            None,
        )
        .unwrap();
        let q_d = [
            MeetingCalibrationQuote::SofrFuture {
                t0: 0.0,
                t1: 0.30,
                rate: Dual::<2>::variable(q0[0], 0),
                weight: 100.0,
            },
            MeetingCalibrationQuote::OisForward {
                t0: 0.30,
                t1: 0.65,
                rate: Dual::<2>::variable(q0[1], 1),
                weight: 100.0,
            },
        ];
        let r_d = calibrate_meeting_probabilities(&base_d, &q_d, &cfg).unwrap();

        // Dual2<2>
        let base_d2 = SpikeHikeModel::new(
            Dual2::from_value(0.15),
            Dual2::from_value(0.010),
            Dual2::from_value(0.045),
            vec![
                MeetingJump::new(
                    0.15,
                    vec![
                        (Dual2::from_value(0.5), Dual2::from_value(0.0)),
                        (Dual2::from_value(0.5), Dual2::from_value(0.0025)),
                    ],
                )
                .unwrap(),
                MeetingJump::new(
                    0.45,
                    vec![
                        (Dual2::from_value(0.5), Dual2::from_value(0.0)),
                        (Dual2::from_value(0.5), Dual2::from_value(0.0025)),
                    ],
                )
                .unwrap(),
            ],
            vec![],
            None,
        )
        .unwrap();
        let q_d2 = [
            MeetingCalibrationQuote::SofrFuture {
                t0: 0.0,
                t1: 0.30,
                rate: Dual2::<2>::variable(q0[0], 0),
                weight: 100.0,
            },
            MeetingCalibrationQuote::OisForward {
                t0: 0.30,
                t1: 0.65,
                rate: Dual2::<2>::variable(q0[1], 1),
                weight: 100.0,
            },
        ];
        let r_d2 = calibrate_meeting_probabilities(&base_d2, &q_d2, &cfg).unwrap();

        // TapeVar reverse-mode
        let _guard = TapeScope::guard();
        let qt = [
            TapeScope::with_active(|t| t.input(q0[0])),
            TapeScope::with_active(|t| t.input(q0[1])),
        ];
        let base_t = SpikeHikeModel::new(
            ql_ad::TapeVar::from_f64(0.15),
            ql_ad::TapeVar::from_f64(0.010),
            ql_ad::TapeVar::from_f64(0.045),
            vec![
                MeetingJump::new(
                    0.15,
                    vec![
                        (ql_ad::TapeVar::from_f64(0.5), ql_ad::TapeVar::from_f64(0.0)),
                        (
                            ql_ad::TapeVar::from_f64(0.5),
                            ql_ad::TapeVar::from_f64(0.0025),
                        ),
                    ],
                )
                .unwrap(),
                MeetingJump::new(
                    0.45,
                    vec![
                        (ql_ad::TapeVar::from_f64(0.5), ql_ad::TapeVar::from_f64(0.0)),
                        (
                            ql_ad::TapeVar::from_f64(0.5),
                            ql_ad::TapeVar::from_f64(0.0025),
                        ),
                    ],
                )
                .unwrap(),
            ],
            vec![],
            None,
        )
        .unwrap();
        let q_t = [
            MeetingCalibrationQuote::SofrFuture {
                t0: 0.0,
                t1: 0.30,
                rate: qt[0],
                weight: 100.0,
            },
            MeetingCalibrationQuote::OisForward {
                t0: 0.30,
                t1: 0.65,
                rate: qt[1],
                weight: 100.0,
            },
        ];
        let r_t = calibrate_meeting_probabilities(&base_t, &q_t, &cfg).unwrap();
        let p_sum_t = r_t.model.meetings[0].outcomes[1].0 + r_t.model.meetings[1].outcomes[1].0;
        let adj = TapeScope::gradient_from(p_sum_t);

        let h1 = 1e-6;
        let h2 = 3e-5;
        let base_p = run_cal_f64(q0, l2, kl);
        for j in 0..2 {
            let mut qp = q0;
            let mut qm = q0;
            qp[j] += h1;
            qm[j] -= h1;
            let pp = run_cal_f64(qp, l2, kl);
            let pm = run_cal_f64(qm, l2, kl);
            let mut qp2 = q0;
            let mut qm2 = q0;
            qp2[j] += h2;
            qm2[j] -= h2;
            let pp2 = run_cal_f64(qp2, l2, kl);
            let pm2 = run_cal_f64(qm2, l2, kl);
            let run_logits_dual = |q: [f64; 2], lane: usize| {
                let qs = [
                    MeetingCalibrationQuote::SofrFuture {
                        t0: 0.0,
                        t1: 0.30,
                        rate: if lane == 0 {
                            Dual::<1>::variable(q[0], 0)
                        } else {
                            Dual::<1>::from_value(q[0])
                        },
                        weight: 100.0,
                    },
                    MeetingCalibrationQuote::OisForward {
                        t0: 0.30,
                        t1: 0.65,
                        rate: if lane == 1 {
                            Dual::<1>::variable(q[1], 0)
                        } else {
                            Dual::<1>::from_value(q[1])
                        },
                        weight: 100.0,
                    },
                ];
                let base_d1 = SpikeHikeModel::new(
                    Dual::from_value(0.15),
                    Dual::from_value(0.010),
                    Dual::from_value(0.045),
                    vec![
                        MeetingJump::new(
                            0.15,
                            vec![
                                (Dual::from_value(0.5), Dual::from_value(0.0)),
                                (Dual::from_value(0.5), Dual::from_value(0.0025)),
                            ],
                        )
                        .unwrap(),
                        MeetingJump::new(
                            0.45,
                            vec![
                                (Dual::from_value(0.5), Dual::from_value(0.0)),
                                (Dual::from_value(0.5), Dual::from_value(0.0025)),
                            ],
                        )
                        .unwrap(),
                    ],
                    vec![],
                    None,
                )
                .unwrap();
                calibrate_meeting_probabilities(&base_d1, &qs, &cfg)
                    .unwrap()
                    .logits
            };
            let lp_d1 = run_logits_dual(qp, j);
            let lm_d1 = run_logits_dual(qm, j);
            for m in 0..2 {
                let fd1 = (pp[m] - pm[m]) / (2.0 * h1);
                let fd2 = (pp2[m] - 2.0 * base_p[m] + pm2[m]) / (h2 * h2);
                let fd2_logit = (lp_d1[m].d[0] - lm_d1[m].d[0]) / (2.0 * h1);
                let p_d = r_d.model.meetings[m].outcomes[1].0;
                let p_d2 = r_d2.model.meetings[m].outcomes[1].0;
                assert!(
                    (p_d.d[j] - fd1).abs() < 1e-5 * (1.0 + fd1.abs()),
                    "{label} Dual d1 m={m} j={j}"
                );
                assert!(
                    (p_d2.d1[j] - fd1).abs() < 1e-5 * (1.0 + fd1.abs()),
                    "{label} Dual2 d1 m={m} j={j}"
                );
                assert!(
                    (p_d2.d2[j][j] - fd2).abs() < 1e-2 * (1.0 + fd2.abs()),
                    "{label} Dual2 d2 m={m} j={j}: {} vs {fd2}",
                    p_d2.d2[j][j]
                );
                assert!(
                    (r_d2.logits[m].d2[j][j] - fd2_logit).abs() < 1e-4 * (1.0 + fd2_logit.abs()),
                    "{label} Dual2 logit d2 m={m} j={j}: {} vs {fd2_logit}",
                    r_d2.logits[m].d2[j][j]
                );
            }
            let fd_sum = ((pp[0] + pp[1]) - (pm[0] + pm[1])) / (2.0 * h1);
            assert!(
                (adj.gradient(qt[j]) - fd_sum).abs() < 1e-5 * (1.0 + fd_sum.abs()),
                "{label} TapeVar j={j}"
            );
        }
        // Check IftSystemSensitivity JVP vs Dual logits
        let jvp = r_d.sensitivity.jvp(&[1.0, 0.0]);
        assert!(
            (jvp[0] - r_d.logits[0].d[0]).abs() < 1e-8 * (1.0 + r_d.logits[0].d[0].abs()),
            "{label} jvp[0]={} vs {}",
            jvp[0],
            r_d.logits[0].d[0]
        );
        assert!(
            (jvp[1] - r_d.logits[1].d[0]).abs() < 1e-8 * (1.0 + r_d.logits[1].d[0].abs()),
            "{label} jvp[1]={} vs {}",
            jvp[1],
            r_d.logits[1].d[0]
        );
    }

    // B. Sigma calibration to caplets IFT AD (single-quote try_ift_lift_1d AND multi-quote strip)
    let curve_f64 = sample_curve_f64();
    let true_sig = 0.0135;
    let mdl_true = SpikeHikeModel::new(
        0.15,
        true_sig,
        0.042,
        vec![MeetingJump::new(0.40, vec![(0.4, 0.0), (0.6, 0.0025)]).unwrap()],
        vec![],
        Some(PoissonSpike::exponential(3.0, 35.0, 0.006).unwrap()),
    )
    .unwrap();
    let mkt1 = mdl_true
        .price_compounded_caplet_fitted(&curve_f64, 0.25, 0.75, 0.045, 100.0, true)
        .unwrap();
    let mkt2 = mdl_true
        .price_compounded_caplet_fitted(&curve_f64, 0.50, 1.00, 0.050, 100.0, true)
        .unwrap();

    // Single-quote calibration + Dual / Dual2 / TapeVar AD parity
    let cal_single = |px: f64| -> f64 {
        let mut init = mdl_true.clone();
        init.sigma = 0.008;
        let q = [CapletCalibrationQuote {
            t0: 0.25,
            t1: 0.75,
            strike: 0.045,
            notional: 100.0,
            is_cap: true,
            market_price: px,
            weight: 1.0,
        }];
        calibrate_sigma_to_caplets(&init, &curve_f64, &q, &SigmaCalibrationConfig::default())
            .unwrap()
            .sigma
    };
    assert!((cal_single(mkt1) - true_sig).abs() < 1e-11);

    let curve_d2 = SlopedZeroCurve {
        ref_date: ref_date(),
        r0: Dual2::<1>::from_value(0.042),
        slope: Dual2::<1>::from_value(0.0045),
    };
    let init_d2 = SpikeHikeModel::new(
        Dual2::from_value(0.15),
        Dual2::from_value(0.008),
        Dual2::from_value(0.042),
        vec![
            MeetingJump::new(
                0.40,
                vec![
                    (Dual2::from_value(0.4), Dual2::from_value(0.0)),
                    (Dual2::from_value(0.6), Dual2::from_value(0.0025)),
                ],
            )
            .unwrap(),
        ],
        vec![],
        Some(
            PoissonSpike::exponential(
                Dual2::from_value(3.0),
                Dual2::from_value(35.0),
                Dual2::from_value(0.006),
            )
            .unwrap(),
        ),
    )
    .unwrap();
    let q_sig_d2 = [CapletCalibrationQuote {
        t0: 0.25,
        t1: 0.75,
        strike: Dual2::from_value(0.045),
        notional: Dual2::from_value(100.0),
        is_cap: true,
        market_price: Dual2::variable(mkt1, 0),
        weight: 1.0,
    }];
    let sig_d2 = calibrate_sigma_to_caplets(
        &init_d2,
        &curve_d2,
        &q_sig_d2,
        &SigmaCalibrationConfig::default(),
    )
    .unwrap()
    .sigma;
    let h_px = 1e-6;
    let fd_s1 = (cal_single(mkt1 + h_px) - cal_single(mkt1 - h_px)) / (2.0 * h_px);
    let fd_s2 = (cal_single(mkt1 + h_px) - 2.0 * cal_single(mkt1) + cal_single(mkt1 - h_px))
        / (h_px * h_px);
    assert!((sig_d2.d1[0] - fd_s1).abs() < 1e-5 * (1.0 + fd_s1.abs()));
    assert!((sig_d2.d2[0][0] - fd_s2).abs() < 1e-2 * (1.0 + fd_s2.abs()));

    // Multi-quote strip sigma calibration + TapeVar reverse-mode AD
    let _guard_s = TapeScope::guard();
    let p1_t = TapeScope::with_active(|t| t.input(mkt1));
    let p2_t = TapeScope::with_active(|t| t.input(mkt2));
    let curve_t = SlopedZeroCurve {
        ref_date: ref_date(),
        r0: ql_ad::TapeVar::from_f64(0.042),
        slope: ql_ad::TapeVar::from_f64(0.0045),
    };
    let init_t = SpikeHikeModel::new(
        ql_ad::TapeVar::from_f64(0.15),
        ql_ad::TapeVar::from_f64(0.008),
        ql_ad::TapeVar::from_f64(0.042),
        vec![
            MeetingJump::new(
                0.40,
                vec![
                    (ql_ad::TapeVar::from_f64(0.4), ql_ad::TapeVar::from_f64(0.0)),
                    (
                        ql_ad::TapeVar::from_f64(0.6),
                        ql_ad::TapeVar::from_f64(0.0025),
                    ),
                ],
            )
            .unwrap(),
        ],
        vec![],
        Some(
            PoissonSpike::exponential(
                ql_ad::TapeVar::from_f64(3.0),
                ql_ad::TapeVar::from_f64(35.0),
                ql_ad::TapeVar::from_f64(0.006),
            )
            .unwrap(),
        ),
    )
    .unwrap();
    let q_strip_t = [
        CapletCalibrationQuote {
            t0: 0.25,
            t1: 0.75,
            strike: ql_ad::TapeVar::from_f64(0.045),
            notional: ql_ad::TapeVar::from_f64(100.0),
            is_cap: true,
            market_price: p1_t,
            weight: 1.0,
        },
        CapletCalibrationQuote {
            t0: 0.50,
            t1: 1.00,
            strike: ql_ad::TapeVar::from_f64(0.050),
            notional: ql_ad::TapeVar::from_f64(100.0),
            is_cap: true,
            market_price: p2_t,
            weight: 1.0,
        },
    ];
    let res_strip_t = calibrate_sigma_to_caplets(
        &init_t,
        &curve_t,
        &q_strip_t,
        &SigmaCalibrationConfig::default(),
    )
    .unwrap();
    assert!((res_strip_t.sigma.val() - true_sig).abs() < 1e-10);
    let adj_s = TapeScope::gradient_from(res_strip_t.sigma);
    let cal_strip = |x1: f64, x2: f64| -> f64 {
        let mut init = mdl_true.clone();
        init.sigma = 0.008;
        let qs = [
            CapletCalibrationQuote {
                t0: 0.25,
                t1: 0.75,
                strike: 0.045,
                notional: 100.0,
                is_cap: true,
                market_price: x1,
                weight: 1.0,
            },
            CapletCalibrationQuote {
                t0: 0.50,
                t1: 1.00,
                strike: 0.050,
                notional: 100.0,
                is_cap: true,
                market_price: x2,
                weight: 1.0,
            },
        ];
        calibrate_sigma_to_caplets(&init, &curve_f64, &qs, &SigmaCalibrationConfig::default())
            .unwrap()
            .sigma
    };
    let fd_m1 = (cal_strip(mkt1 + h_px, mkt2) - cal_strip(mkt1 - h_px, mkt2)) / (2.0 * h_px);
    let fd_m2 = (cal_strip(mkt1, mkt2 + h_px) - cal_strip(mkt1, mkt2 - h_px)) / (2.0 * h_px);
    assert!((adj_s.gradient(p1_t) - fd_m1).abs() < 1e-5 * (1.0 + fd_m1.abs()));
    assert!((adj_s.gradient(p2_t) - fd_m2).abs() < 1e-5 * (1.0 + fd_m2.abs()));
}

#[test]
fn oracle5_validation_and_tape_rollback_zero_leaks() {
    let _guard = TapeScope::guard();
    let k = TapeScope::with_active(|t| t.input(0.15));
    let s = TapeScope::with_active(|t| t.input(0.012));
    let r = TapeScope::with_active(|t| t.input(0.045));
    let bad_neg = TapeScope::with_active(|t| t.input(-0.05));
    let nan_v = TapeScope::with_active(|t| t.input(f64::NAN));
    let curve = FlatForwardCurve::new(ref_date(), r);
    let valid_model = SpikeHikeModel::hull_white(k, s, r).unwrap();

    let len_before = TapeScope::with_active(|t| t.len());

    // 1. Negative kappa / sigma / non-finite inputs
    assert!(matches!(
        SpikeHikeModel::hull_white(bad_neg, s, r),
        Err(SpikeHikeError::InvalidParameter(_))
    ));
    assert_eq!(TapeScope::with_active(|t| t.len()), len_before);

    assert!(matches!(
        SpikeHikeModel::hull_white(k, bad_neg, r),
        Err(SpikeHikeError::InvalidParameter(_))
    ));
    assert_eq!(TapeScope::with_active(|t| t.len()), len_before);

    assert!(matches!(
        SpikeHikeModel::hull_white(nan_v, s, r),
        Err(SpikeHikeError::NonFiniteInput(_))
    ));
    assert_eq!(TapeScope::with_active(|t| t.len()), len_before);

    // 2. Invalid meeting probability distribution (sum != 1 or p < 0)
    assert!(matches!(
        MeetingJump::new(
            0.25,
            vec![
                (ql_ad::TapeVar::from_f64(0.6), ql_ad::TapeVar::from_f64(0.0)),
                (
                    ql_ad::TapeVar::from_f64(0.6),
                    ql_ad::TapeVar::from_f64(0.0025)
                )
            ]
        ),
        Err(SpikeHikeError::InvalidProbabilityDistribution(_))
    ));
    assert_eq!(TapeScope::with_active(|t| t.len()), len_before);

    assert!(matches!(
        MeetingJump::new(
            0.25,
            vec![
                (bad_neg, ql_ad::TapeVar::from_f64(0.0)),
                (
                    ql_ad::TapeVar::from_f64(1.05),
                    ql_ad::TapeVar::from_f64(0.0025)
                )
            ]
        ),
        Err(SpikeHikeError::InvalidProbabilityDistribution(_))
    ));
    assert_eq!(TapeScope::with_active(|t| t.len()), len_before);

    // 3. Invalid time interval t1 <= t0 and non-positive gross strike 1 + tau*K <= 0
    assert!(matches!(
        valid_model.price_compounded_caplet_fitted(
            &curve,
            0.5,
            0.5,
            r,
            ql_ad::TapeVar::from_f64(1.0),
            true
        ),
        Err(SpikeHikeError::InvalidTimeRange { .. })
    ));
    assert_eq!(TapeScope::with_active(|t| t.len()), len_before);

    assert!(matches!(
        valid_model.price_compounded_caplet_fitted(
            &curve,
            0.25,
            0.75,
            ql_ad::TapeVar::from_f64(-2.5),
            ql_ad::TapeVar::from_f64(1.0),
            true
        ),
        Err(SpikeHikeError::NonPositiveGrossStrike { .. })
    ));
    assert_eq!(TapeScope::with_active(|t| t.len()), len_before);

    // 4. Negative Poisson intensity & moment explosion in Q-futures (mu * B >= 1)
    assert!(matches!(
        PoissonSpike::exponential(
            bad_neg,
            ql_ad::TapeVar::from_f64(20.0),
            ql_ad::TapeVar::from_f64(0.01)
        ),
        Err(SpikeHikeError::InvalidParameter(_))
    ));
    assert_eq!(TapeScope::with_active(|t| t.len()), len_before);

    let exploding = SpikeHikeModel::new(
        k,
        s,
        r,
        vec![],
        vec![],
        Some(
            PoissonSpike::exponential(
                ql_ad::TapeVar::from_f64(2.0),
                ql_ad::TapeVar::from_f64(1.0),
                ql_ad::TapeVar::from_f64(5.0),
            )
            .unwrap(),
        ),
    )
    .unwrap();
    let len_after_exploding_ctor = TapeScope::with_active(|t| t.len());
    assert!(matches!(
        exploding.sofr_futures_rate_fitted(&curve, 0.0, 1.0),
        Err(SpikeHikeError::MomentExplosion(_))
    ));
    assert_eq!(
        TapeScope::with_active(|t| t.len()),
        len_after_exploding_ctor
    );

    // 5. Calibration rollback on unbracketed sigma target
    let bad_q = [CapletCalibrationQuote {
        t0: 0.25,
        t1: 0.75,
        strike: ql_ad::TapeVar::from_f64(0.045),
        notional: ql_ad::TapeVar::from_f64(1.0),
        is_cap: true,
        market_price: ql_ad::TapeVar::from_f64(-1.0),
        weight: 1.0,
    }];
    assert!(matches!(
        calibrate_sigma_to_caplets(
            &valid_model,
            &curve,
            &bad_q,
            &SigmaCalibrationConfig::default()
        ),
        Err(SpikeHikeError::CalibrationFailed(_))
    ));
    assert_eq!(
        TapeScope::with_active(|t| t.len()),
        len_after_exploding_ctor
    );
}

// ===========================================================================
// Oracle 6: Adversarial edge-case regression suite
// ===========================================================================

#[test]
fn sigma_calibration_narrow_bracket_and_unattainable_boundary() {
    let curve_f64 = sample_curve_f64();
    let true_sig = 0.012;
    let mdl_true = SpikeHikeModel::new(
        0.15,
        true_sig,
        0.042,
        vec![MeetingJump::new(0.40, vec![(0.4, 0.0), (0.6, 0.0025)]).unwrap()],
        vec![],
        Some(PoissonSpike::exponential(3.0, 35.0, 0.006).unwrap()),
    )
    .unwrap();
    let mkt1 = mdl_true
        .price_compounded_caplet_fitted(&curve_f64, 0.25, 0.75, 0.045, 100.0, true)
        .unwrap();
    let mkt2 = mdl_true
        .price_compounded_caplet_fitted(&curve_f64, 0.50, 1.00, 0.050, 100.0, true)
        .unwrap();

    // Narrow bracket where sigma_max < 4 * sigma_min must never panic and must converge cleanly.
    let narrow_cfg = SigmaCalibrationConfig {
        sigma_min: 0.005,
        sigma_max: 0.018,
        tol: 1e-12,
        max_iter: 100,
    };
    let quotes_f64 = [
        CapletCalibrationQuote {
            t0: 0.25,
            t1: 0.75,
            strike: 0.045,
            notional: 100.0,
            is_cap: true,
            market_price: mkt1,
            weight: 1.0,
        },
        CapletCalibrationQuote {
            t0: 0.50,
            t1: 1.00,
            strike: 0.050,
            notional: 100.0,
            is_cap: true,
            market_price: mkt2,
            weight: 1.0,
        },
    ];
    for &init_sig in &[0.001, 0.008, 0.040] {
        let mut init = mdl_true.clone();
        init.sigma = init_sig;
        let res = calibrate_sigma_to_caplets(&init, &curve_f64, &quotes_f64, &narrow_cfg).unwrap();
        assert!(
            (res.sigma - true_sig).abs() < 1e-11,
            "narrow bracket failed from init={init_sig}: got {}",
            res.sigma
        );
    }

    // Dual IFT AD parity under narrow bracket
    let curve_d = SlopedZeroCurve {
        ref_date: ref_date(),
        r0: Dual::<1>::from_value(0.042),
        slope: Dual::<1>::from_value(0.0045),
    };
    let init_d = SpikeHikeModel::new(
        Dual::from_value(0.15),
        Dual::from_value(0.008),
        Dual::from_value(0.042),
        vec![
            MeetingJump::new(
                0.40,
                vec![
                    (Dual::from_value(0.4), Dual::from_value(0.0)),
                    (Dual::from_value(0.6), Dual::from_value(0.0025)),
                ],
            )
            .unwrap(),
        ],
        vec![],
        Some(
            PoissonSpike::exponential(
                Dual::from_value(3.0),
                Dual::from_value(35.0),
                Dual::from_value(0.006),
            )
            .unwrap(),
        ),
    )
    .unwrap();
    let q_d = [
        CapletCalibrationQuote {
            t0: 0.25,
            t1: 0.75,
            strike: Dual::from_value(0.045),
            notional: Dual::from_value(100.0),
            is_cap: true,
            market_price: Dual::variable(mkt1, 0),
            weight: 1.0,
        },
        CapletCalibrationQuote {
            t0: 0.50,
            t1: 1.00,
            strike: Dual::from_value(0.050),
            notional: Dual::from_value(100.0),
            is_cap: true,
            market_price: Dual::from_value(mkt2),
            weight: 1.0,
        },
    ];
    let sig_d = calibrate_sigma_to_caplets(&init_d, &curve_d, &q_d, &narrow_cfg)
        .unwrap()
        .sigma;
    let h = 1e-6;
    let mut qp = quotes_f64;
    qp[0].market_price = mkt1 + h;
    let mut qm = quotes_f64;
    qm[0].market_price = mkt1 - h;
    let mut init_f = mdl_true.clone();
    init_f.sigma = 0.008;
    let fd = (calibrate_sigma_to_caplets(&init_f, &curve_f64, &qp, &narrow_cfg)
        .unwrap()
        .sigma
        - calibrate_sigma_to_caplets(&init_f, &curve_f64, &qm, &narrow_cfg)
            .unwrap()
            .sigma)
        / (2.0 * h);
    assert!(
        (sig_d.d[0] - fd).abs() < 1e-5 * (1.0 + fd.abs()),
        "narrow bracket Dual AD {} vs FD {fd}",
        sig_d.d[0]
    );

    // Unattainable multi-quote targets (upper and lower boundary clamping) must return Err with 0 leaked ops.
    let _guard = TapeScope::guard();
    let r_t = TapeScope::with_active(|t| t.input(0.042));
    let curve_t = SlopedZeroCurve {
        ref_date: ref_date(),
        r0: r_t,
        slope: ql_ad::TapeVar::from_f64(0.0045),
    };
    let init_t = SpikeHikeModel::hull_white(
        ql_ad::TapeVar::from_f64(0.15),
        ql_ad::TapeVar::from_f64(0.01),
        r_t,
    )
    .unwrap();
    let len_before = TapeScope::with_active(|t| t.len());
    for &bad_px in &[50.0_f64, -0.5_f64] {
        let p_t = TapeScope::with_active(|t| t.input(bad_px));
        let len_q = TapeScope::with_active(|t| t.len());
        let bad_quotes = [
            CapletCalibrationQuote {
                t0: 0.25,
                t1: 0.75,
                strike: ql_ad::TapeVar::from_f64(0.045),
                notional: ql_ad::TapeVar::from_f64(100.0),
                is_cap: true,
                market_price: p_t,
                weight: 1.0,
            },
            CapletCalibrationQuote {
                t0: 0.50,
                t1: 1.00,
                strike: ql_ad::TapeVar::from_f64(0.050),
                notional: ql_ad::TapeVar::from_f64(100.0),
                is_cap: true,
                market_price: p_t,
                weight: 1.0,
            },
        ];
        let err = calibrate_sigma_to_caplets(
            &init_t,
            &curve_t,
            &bad_quotes,
            &SigmaCalibrationConfig::default(),
        );
        assert!(
            matches!(err, Err(SpikeHikeError::CalibrationFailed(_))),
            "expected CalibrationFailed for market_price={bad_px}, got {err:?}"
        );
        assert_eq!(TapeScope::with_active(|t| t.len()), len_q);
    }
    assert!(TapeScope::with_active(|t| t.len()) >= len_before);
}

#[test]
fn poisson_exp_removable_singularity_large_alpha_delta() {
    let curve = sample_curve_f64();
    let gl = ql_math::quadrature::gauss_legendre(64);
    let gl_poisson_log_df =
        |lam: f64, alpha: f64, p_up: f64, mu_up: f64, mu_dn: f64, t: f64| -> f64 {
            let n_sub = 32usize;
            let sub_len = t / n_sub as f64;
            let mut sum = 0.0;
            for sub in 0..n_sub {
                let half = 0.5 * sub_len;
                let mid = sub as f64 * sub_len + half;
                for (&node, &wt) in gl.nodes().iter().zip(gl.weights()) {
                    let u = mid + half * node;
                    let b = (1.0 - (-alpha * u).exp()) / alpha;
                    let up = p_up * (-mu_up * b / (1.0 + mu_up * b));
                    let den_dn = (1.0 - mu_dn / alpha) + (mu_dn / alpha) * (-alpha * u).exp();
                    let dn = (1.0 - p_up) * (mu_dn * b / den_dn);
                    sum += lam * (up + dn) * half * wt;
                }
            }
            sum
        };

    // Removable-singularity cases at alpha * t = 20.0 (w_c == alpha): finite everywhere.
    let cases = [
        (0.5, 5.0, 0.8, 0.01, 5.0, 4.0),
        (1.0, 1.0, 0.5, 0.01, 1.0, 20.0),
    ];
    let _guard = TapeScope::guard();
    for &(lam, alpha, p_up, mu_up, mu_dn, t) in &cases {
        let mdl = SpikeHikeModel::new(
            0.1,
            0.01,
            0.04,
            vec![],
            vec![],
            Some(PoissonSpike::double_exponential(lam, alpha, p_up, mu_up, mu_dn).unwrap()),
        )
        .unwrap();
        let phi = mdl.integrated_drift_phi(&curve, t).unwrap();
        assert!(phi.is_finite(), "non-finite phi at t={t}");
        let hw_log = 0.5
            * 0.01_f64.powi(2)
            * t.powi(3)
            * ql_math::ou_moments::integrated_decay_square(0.1 * t);
        let ref_phi = -curve.discount_factor(t).ln()
            + hw_log
            + gl_poisson_log_df(lam, alpha, p_up, mu_up, mu_dn, t);
        assert!(
            (phi - ref_phi).abs() < 1e-10 * ref_phi.abs(),
            "phi mismatch at t={t}: {phi} vs {ref_phi}"
        );
        let df_fit = mdl.discount_fitted(&curve, t).unwrap();
        assert!(
            (df_fit - curve.discount_factor(t)).abs() < 1e-14,
            "discount_fitted mismatch at t={t}: {df_fit}"
        );

        // Unshifted discount overflows exp(O(1e7)): must return Err(MomentExplosion) with 0 leaked ops.
        let mdl_t = SpikeHikeModel::new(
            ql_ad::TapeVar::from_f64(0.1),
            ql_ad::TapeVar::from_f64(0.01),
            ql_ad::TapeVar::from_f64(0.04),
            vec![],
            vec![],
            Some(
                PoissonSpike::double_exponential(
                    TapeScope::with_active(|tp| tp.input(lam)),
                    TapeScope::with_active(|tp| tp.input(alpha)),
                    ql_ad::TapeVar::from_f64(p_up),
                    ql_ad::TapeVar::from_f64(mu_up),
                    TapeScope::with_active(|tp| tp.input(mu_dn)),
                )
                .unwrap(),
            ),
        )
        .unwrap();
        let len_before = TapeScope::with_active(|tp| tp.len());
        assert!(matches!(
            mdl_t.discount(t),
            Err(SpikeHikeError::MomentExplosion(_))
        ));
        assert_eq!(TapeScope::with_active(|tp| tp.len()), len_before);
    }

    // Small-intensity finite-discount regime at alpha * t = 20.0 (both exact and near w_c == alpha)
    for &(lam, alpha, p_up, mu_up, mu_dn, t) in &[
        (1e-8, 5.0, 0.8, 0.01, 5.0, 4.0),
        (1e-8, 5.0, 0.8, 0.01, 5.0 * (1.0 - 1e-10), 4.0),
        (1e-9, 1.0, 0.5, 0.01, 1.0, 20.0),
    ] {
        let mdl = SpikeHikeModel::new(
            0.1,
            0.01,
            0.04,
            vec![],
            vec![],
            Some(PoissonSpike::double_exponential(lam, alpha, p_up, mu_up, mu_dn).unwrap()),
        )
        .unwrap();
        let df = mdl.discount(t).unwrap();
        let hw_log = 0.5
            * 0.01_f64.powi(2)
            * t.powi(3)
            * ql_math::ou_moments::integrated_decay_square(0.1 * t);
        let ref_df =
            (-0.04 * t + hw_log + gl_poisson_log_df(lam, alpha, p_up, mu_up, mu_dn, t)).exp();
        assert!(
            df.is_finite() && (df - ref_df).abs() < 1e-12 * ref_df,
            "finite discount mismatch at alpha={alpha}, t={t}, mu_dn={mu_dn}: {df} vs {ref_df}"
        );
    }

    // Dual derivative wrt mean_down right at the removable singularity w_c == alpha at alpha * t = 20
    let mdl_d = SpikeHikeModel::new(
        Dual::<1>::from_value(0.1),
        Dual::from_value(0.01),
        Dual::from_value(0.04),
        vec![],
        vec![],
        Some(
            PoissonSpike::double_exponential(
                Dual::from_value(1e-8),
                Dual::from_value(5.0),
                Dual::from_value(0.8),
                Dual::from_value(0.01),
                Dual::variable(5.0, 0),
            )
            .unwrap(),
        ),
    )
    .unwrap();
    let df_d = mdl_d.discount(4.0).unwrap();
    let eval_md = |md: f64| {
        SpikeHikeModel::new(
            0.1,
            0.01,
            0.04,
            vec![],
            vec![],
            Some(PoissonSpike::double_exponential(1e-8, 5.0, 0.8, 0.01, md).unwrap()),
        )
        .unwrap()
        .discount(4.0)
        .unwrap()
    };
    // Keep central FD step strictly inside the analytic strip (pole is at 5.0 / (1 - e^-20) ~ 5 + 1.03e-8).
    let h = 1e-11;
    let fd = (eval_md(5.0 + h) - eval_md(5.0 - h)) / (2.0 * h);
    assert!(
        (df_d.d[0] - fd).abs() < 1e-4 * (1.0 + fd.abs()),
        "removable-singularity Dual derivative {} vs FD {fd}",
        df_d.d[0]
    );
}

#[test]
fn meeting_calibration_ift_ad_spikes_poisson_and_markov() {
    let build_f64 = |amp: f64, lam: f64| {
        SpikeHikeModel::new(
            0.15,
            0.010,
            0.045,
            vec![MeetingJump::new(0.10, vec![(0.5, 0.0), (0.5, 0.0025)]).unwrap()],
            vec![ScheduledSpike::deterministic(0.20, 5.0 / 252.0, amp).unwrap()],
            Some(PoissonSpike::exponential(lam, 40.0, 0.005).unwrap()),
        )
        .unwrap()
    };
    let quote_f64 = [MeetingCalibrationQuote::SofrFuture {
        t0: 0.0,
        t1: 0.25,
        rate: 0.0468,
        weight: 100.0,
    }];
    let cfg = MeetingCalibrationConfig::default();

    let cal_p1 = |amp: f64, lam: f64| -> f64 {
        calibrate_meeting_probabilities(&build_f64(amp, lam), &quote_f64, &cfg)
            .unwrap()
            .model
            .meetings[0]
            .outcomes[1]
            .0
    };
    let h_a = 1e-7;
    let fd_amp = (cal_p1(0.0030 + h_a, 3.0) - cal_p1(0.0030 - h_a, 3.0)) / (2.0 * h_a);
    let h_l = 1e-5;
    let fd_lam = (cal_p1(0.0030, 3.0 + h_l) - cal_p1(0.0030, 3.0 - h_l)) / (2.0 * h_l);
    assert!(fd_amp.abs() > 10.0, "expected substantial amp sensitivity");
    assert!(fd_lam.abs() > 1e-2, "expected substantial lam sensitivity");

    // Dual<2> simultaneous IFT AD wrt ScheduledSpike amplitude and PoissonSpike intensity
    let mdl_d = SpikeHikeModel::new(
        Dual::<2>::from_value(0.15),
        Dual::from_value(0.010),
        Dual::from_value(0.045),
        vec![
            MeetingJump::new(
                0.10,
                vec![
                    (Dual::from_value(0.5), Dual::from_value(0.0)),
                    (Dual::from_value(0.5), Dual::from_value(0.0025)),
                ],
            )
            .unwrap(),
        ],
        vec![ScheduledSpike::deterministic(0.20, 5.0 / 252.0, Dual::variable(0.0030, 0)).unwrap()],
        Some(
            PoissonSpike::exponential(
                Dual::variable(3.0, 1),
                Dual::from_value(40.0),
                Dual::from_value(0.005),
            )
            .unwrap(),
        ),
    )
    .unwrap();
    let quote_d = [MeetingCalibrationQuote::SofrFuture {
        t0: 0.0,
        t1: 0.25,
        rate: Dual::from_value(0.0468),
        weight: 100.0,
    }];
    let res_d = calibrate_meeting_probabilities(&mdl_d, &quote_d, &cfg).unwrap();
    let p1_d = res_d.model.meetings[0].outcomes[1].0;
    assert!(
        (p1_d.d[0] - fd_amp).abs() < 1e-5 * fd_amp.abs(),
        "Dual dp1/d(amp) {} vs FD {fd_amp}",
        p1_d.d[0]
    );
    assert!(
        (p1_d.d[1] - fd_lam).abs() < 1e-5 * fd_lam.abs(),
        "Dual dp1/d(lam) {} vs FD {fd_lam}",
        p1_d.d[1]
    );

    // TapeVar reverse-mode IFT AD wrt ScheduledSpike amplitude & PoissonSpike intensity
    let _guard = TapeScope::guard();
    let amp_t = TapeScope::with_active(|t| t.input(0.0030));
    let lam_t = TapeScope::with_active(|t| t.input(3.0));
    let mdl_t = SpikeHikeModel::new(
        ql_ad::TapeVar::from_f64(0.15),
        ql_ad::TapeVar::from_f64(0.010),
        ql_ad::TapeVar::from_f64(0.045),
        vec![
            MeetingJump::new(
                0.10,
                vec![
                    (ql_ad::TapeVar::from_f64(0.5), ql_ad::TapeVar::from_f64(0.0)),
                    (
                        ql_ad::TapeVar::from_f64(0.5),
                        ql_ad::TapeVar::from_f64(0.0025),
                    ),
                ],
            )
            .unwrap(),
        ],
        vec![ScheduledSpike::deterministic(0.20, 5.0 / 252.0, amp_t).unwrap()],
        Some(
            PoissonSpike::exponential(
                lam_t,
                ql_ad::TapeVar::from_f64(40.0),
                ql_ad::TapeVar::from_f64(0.005),
            )
            .unwrap(),
        ),
    )
    .unwrap();
    let quote_t = [MeetingCalibrationQuote::SofrFuture {
        t0: 0.0,
        t1: 0.25,
        rate: ql_ad::TapeVar::from_f64(0.0468),
        weight: 100.0,
    }];
    let res_t = calibrate_meeting_probabilities(&mdl_t, &quote_t, &cfg).unwrap();
    let adj = TapeScope::gradient_from(res_t.model.meetings[0].outcomes[1].0);
    assert!(
        (adj.gradient(amp_t) - fd_amp).abs() < 1e-5 * fd_amp.abs(),
        "TapeVar dp1/d(amp) {} vs FD {fd_amp}",
        adj.gradient(amp_t)
    );
    assert!(
        (adj.gradient(lam_t) - fd_lam).abs() < 1e-5 * fd_lam.abs(),
        "TapeVar dp1/d(lam) {} vs FD {fd_lam}",
        adj.gradient(lam_t)
    );

    // Also verify IFT AD wrt MarkovMeetingChain parameters
    let build_markov_f64 = |hj: f64| {
        let chain = MarkovMeetingChain {
            initial_regime_probs: [0.6, 0.4],
            steps: vec![MarkovMeetingStep {
                time: 0.15,
                regime_outcomes: [vec![(0.5, 0.0), (0.5, hj)], vec![(0.3, 0.0), (0.7, 0.002)]],
                transition: [[1.0, 0.0], [0.0, 1.0]],
            }],
        };
        SpikeHikeModel::new(
            0.15,
            0.010,
            0.045,
            vec![MeetingJump::new(0.10, vec![(0.5, 0.0), (0.5, 0.0025)]).unwrap()],
            vec![],
            None,
        )
        .unwrap()
        .with_markov_meetings(chain)
        .unwrap()
    };
    let cal_m = |hj: f64| {
        calibrate_meeting_probabilities(&build_markov_f64(hj), &quote_f64, &cfg)
            .unwrap()
            .model
            .meetings[0]
            .outcomes[1]
            .0
    };
    let fd_mk = (cal_m(0.0020 + h_a) - cal_m(0.0020 - h_a)) / (2.0 * h_a);
    let chain_d = MarkovMeetingChain {
        initial_regime_probs: [Dual::<1>::from_value(0.6), Dual::from_value(0.4)],
        steps: vec![MarkovMeetingStep {
            time: 0.15,
            regime_outcomes: [
                vec![
                    (Dual::from_value(0.5), Dual::from_value(0.0)),
                    (Dual::from_value(0.5), Dual::variable(0.0020, 0)),
                ],
                vec![
                    (Dual::from_value(0.3), Dual::from_value(0.0)),
                    (Dual::from_value(0.7), Dual::from_value(0.002)),
                ],
            ],
            transition: [
                [Dual::from_value(1.0), Dual::from_value(0.0)],
                [Dual::from_value(0.0), Dual::from_value(1.0)],
            ],
        }],
    };
    let mdl_mk_d = SpikeHikeModel::new(
        Dual::from_value(0.15),
        Dual::from_value(0.010),
        Dual::from_value(0.045),
        vec![
            MeetingJump::new(
                0.10,
                vec![
                    (Dual::from_value(0.5), Dual::from_value(0.0)),
                    (Dual::from_value(0.5), Dual::from_value(0.0025)),
                ],
            )
            .unwrap(),
        ],
        vec![],
        None,
    )
    .unwrap()
    .with_markov_meetings(chain_d)
    .unwrap();
    let quote_mk_d = [MeetingCalibrationQuote::SofrFuture {
        t0: 0.0,
        t1: 0.25,
        rate: Dual::from_value(0.0468),
        weight: 100.0,
    }];
    let p1_mk_d = calibrate_meeting_probabilities(&mdl_mk_d, &quote_mk_d, &cfg)
        .unwrap()
        .model
        .meetings[0]
        .outcomes[1]
        .0;
    assert!(
        (p1_mk_d.d[0] - fd_mk).abs() < 1e-5 * (1.0 + fd_mk.abs()),
        "Dual Markov dp1/d(hj) {} vs FD {fd_mk}",
        p1_mk_d.d[0]
    );
}

#[test]
fn zero_probability_outcomes_and_near_pole_output_guards() {
    let curve = sample_curve_f64();

    // 1. Softmax underflow zero-probability meeting outcome matches deterministic single-outcome model
    let m_underflow = SpikeHikeModel::new(
        0.15,
        0.01,
        0.04,
        vec![MeetingJump::from_softmax_logits(0.25, &[-1000.0, 0.02], &[-1000.0, 0.0]).unwrap()],
        vec![],
        None,
    )
    .unwrap();
    let m_det = SpikeHikeModel::new(
        0.15,
        0.01,
        0.04,
        vec![MeetingJump::deterministic(0.25, 0.02).unwrap()],
        vec![],
        None,
    )
    .unwrap();
    assert!((m_underflow.discount(1.0).unwrap() - m_det.discount(1.0).unwrap()).abs() < 1e-14);
    assert!(
        (m_underflow.compounded_forward(0.5, 1.0).unwrap()
            - m_det.compounded_forward(0.5, 1.0).unwrap())
        .abs()
            < 1e-13
    );
    assert!(
        (m_underflow.compounded_forward(1.0, 1.5).unwrap()
            - m_det.compounded_forward(1.0, 1.5).unwrap())
        .abs()
            < 1e-13
    );
    assert!(
        (m_underflow.sofr_futures_convexity(1.0, 1.5).unwrap()
            - m_det.sofr_futures_convexity(1.0, 1.5).unwrap())
        .abs()
            < 1e-13
    );
    assert!(
        (m_underflow
            .price_compounded_caplet_fourier_fitted(&curve, 0.5, 1.0, 0.045, 100.0, true)
            .unwrap()
            - m_det
                .price_compounded_caplet_fourier_fitted(&curve, 0.5, 1.0, 0.045, 100.0, true)
                .unwrap())
        .abs()
            < 1e-12
    );

    // 2. Discrete ScheduledSpike with p = 0.0 extreme outcome matches deterministic spike
    let s_zero = SpikeHikeModel::new(
        0.15,
        0.01,
        0.04,
        vec![],
        vec![ScheduledSpike::discrete(0.25, 0.5, vec![(0.0, -2000.0), (1.0, 0.01)]).unwrap()],
        None,
    )
    .unwrap();
    let s_det = SpikeHikeModel::new(
        0.15,
        0.01,
        0.04,
        vec![],
        vec![ScheduledSpike::deterministic(0.25, 0.5, 0.01).unwrap()],
        None,
    )
    .unwrap();
    assert!((s_zero.discount(1.0).unwrap() - s_det.discount(1.0).unwrap()).abs() < 1e-14);
    assert!(
        (s_zero.compounded_forward(0.5, 1.0).unwrap()
            - s_det.compounded_forward(0.5, 1.0).unwrap())
        .abs()
            < 1e-13
    );
    assert!(
        (s_zero.sofr_futures_convexity(0.5, 1.0).unwrap()
            - s_det.sofr_futures_convexity(0.5, 1.0).unwrap())
        .abs()
            < 1e-13
    );
    assert!(
        (s_zero
            .price_compounded_caplet_fourier_fitted(&curve, 0.25, 0.75, 0.045, 100.0, true)
            .unwrap()
            - s_det
                .price_compounded_caplet_fourier_fitted(&curve, 0.25, 0.75, 0.045, 100.0, true)
                .unwrap())
        .abs()
            < 1e-12
    );

    // 3. Near-pole impulse_exponential(2.0, 0.1, 9.99) overflows exp(1998): must return Err(MomentExplosion) with 0 leaked ops.
    let _guard = TapeScope::guard();
    let near_pole = SpikeHikeModel::new(
        ql_ad::TapeVar::from_f64(0.15),
        ql_ad::TapeVar::from_f64(0.01),
        TapeScope::with_active(|t| t.input(0.04)),
        vec![],
        vec![],
        Some(
            PoissonSpike::impulse_exponential(
                TapeScope::with_active(|t| t.input(2.0)),
                0.1,
                TapeScope::with_active(|t| t.input(9.99)),
            )
            .unwrap(),
        ),
    )
    .unwrap();
    let len_before = TapeScope::with_active(|t| t.len());
    assert!(matches!(
        near_pole.sofr_futures_rate(0.0, 1.0),
        Err(SpikeHikeError::MomentExplosion(_))
    ));
    assert_eq!(TapeScope::with_active(|t| t.len()), len_before);
    assert!(matches!(
        near_pole.sofr_futures_convexity(0.0, 1.0),
        Err(SpikeHikeError::MomentExplosion(_))
    ));
    assert_eq!(TapeScope::with_active(|t| t.len()), len_before);
    assert!(matches!(
        near_pole.integrated_rate_char_func(
            0.0,
            1.0,
            Complex::from_f64(0.0, -1.0),
            PricingMeasure::RiskNeutral
        ),
        Err(SpikeHikeError::MomentExplosion(_))
    ));
    assert_eq!(TapeScope::with_active(|t| t.len()), len_before);
}

#[test]
fn zero_vol_markov_exact_mixture_and_deep_strike_lewis_bounds() {
    // 1. 2-step zero-vol MarkovMeetingChain: exact discrete mixture gives d2C/dK^2 == 0.0 away from atoms.
    let make_markov = |_: ()| {
        let chain = MarkovMeetingChain {
            initial_regime_probs: [Dual2::<1>::from_value(0.6), Dual2::from_value(0.4)],
            steps: vec![
                MarkovMeetingStep {
                    time: 0.20,
                    regime_outcomes: [
                        vec![
                            (Dual2::from_value(0.3), Dual2::from_value(-0.0050)),
                            (Dual2::from_value(0.7), Dual2::from_value(0.0050)),
                        ],
                        vec![
                            (Dual2::from_value(0.8), Dual2::from_value(-0.0050)),
                            (Dual2::from_value(0.2), Dual2::from_value(0.0050)),
                        ],
                    ],
                    transition: [
                        [Dual2::from_value(1.0), Dual2::from_value(0.0)],
                        [Dual2::from_value(0.0), Dual2::from_value(1.0)],
                    ],
                },
                MarkovMeetingStep {
                    time: 0.50,
                    regime_outcomes: [
                        vec![
                            (Dual2::from_value(0.25), Dual2::from_value(-0.0050)),
                            (Dual2::from_value(0.75), Dual2::from_value(0.0050)),
                        ],
                        vec![
                            (Dual2::from_value(0.65), Dual2::from_value(-0.0050)),
                            (Dual2::from_value(0.35), Dual2::from_value(0.0050)),
                        ],
                    ],
                    transition: [
                        [Dual2::from_value(0.8), Dual2::from_value(0.2)],
                        [Dual2::from_value(0.3), Dual2::from_value(0.7)],
                    ],
                },
            ],
        };
        SpikeHikeModel::hull_white(
            Dual2::from_value(0.1),
            Dual2::from_value(0.0),
            Dual2::from_value(0.04),
        )
        .unwrap()
        .with_markov_meetings(chain)
        .unwrap()
    };
    let mdl_mk = make_markov(());
    let curve_d2 = FlatForwardCurve::new(ref_date(), Dual2::<1>::from_value(0.04));
    let k_var = Dual2::variable(0.0420, 0);
    let pv_unshifted = mdl_mk
        .price_compounded_caplet(0.25, 0.75, k_var, Dual2::from_value(1.0), true)
        .unwrap();
    let pv_fitted = mdl_mk
        .price_compounded_caplet_fitted(&curve_d2, 0.25, 0.75, k_var, Dual2::from_value(1.0), true)
        .unwrap();
    let pv_fft = mdl_mk
        .price_compounded_caplet_fourier_fitted(
            &curve_d2,
            0.25,
            0.75,
            k_var,
            Dual2::from_value(1.0),
            true,
        )
        .unwrap();
    assert_eq!(pv_unshifted.d2[0][0], 0.0);
    assert_eq!(pv_fitted.d2[0][0], 0.0);
    assert_eq!(pv_fft.d2[0][0], 0.0);
    assert!((pv_fitted.val - pv_fft.val).abs() < 1e-15);

    // Brute-force 16-path verification of unshifted 2-step Markov caplet price
    let init_p = [0.6, 0.4];
    let tr = [[0.8, 0.2], [0.3, 0.7]];
    let r0_o = [
        [(0.3, -0.0050), (0.7, 0.0050)],
        [(0.8, -0.0050), (0.2, 0.0050)],
    ];
    let r1_o = [
        [(0.25, -0.0050), (0.75, 0.0050)],
        [(0.65, -0.0050), (0.35, 0.0050)],
    ];
    let kt = 1.0 + 0.5 * 0.0420;
    let mut exact_pv = 0.0;
    for r0 in 0..2 {
        for &(p0, h0) in &r0_o[r0] {
            for r1 in 0..2 {
                for &(p1, h1) in &r1_o[r1] {
                    let prob = init_p[r0] * p0 * tr[r0][r1] * p1;
                    let int_0_t1 = 0.04 * 0.75 + 0.55 * h0 + 0.25 * h1;
                    let int_t0_t1 = 0.04 * 0.50 + 0.50 * h0 + 0.25 * h1;
                    exact_pv += prob * (-int_0_t1).exp() * (int_t0_t1.exp() - kt).max(0.0);
                }
            }
        }
    }
    assert!(
        (pv_unshifted.val - exact_pv).abs() < 1e-14,
        "Markov exact mixture mismatch: {} vs {exact_pv}",
        pv_unshifted.val
    );

    // 2. Deep strikes under PoissonSpike::exponential: non-negative, >= intrinsic, and exact Put-Call parity.
    let curve = sample_curve_f64();
    let notional = 1_000_000.0;
    let p0 = curve.discount_factor(0.25);
    let p1 = curve.discount_factor(0.75);
    for &sigma in &[0.0, 1e-4, 0.01] {
        let mdl = SpikeHikeModel::new(
            0.15,
            sigma,
            0.04,
            vec![],
            vec![],
            Some(PoissonSpike::exponential(4.0, 30.0, 0.01).unwrap()),
        )
        .unwrap();
        for &strike in &[-0.50, 2.0, 2000.0] {
            let kt = 1.0 + 0.5 * strike;
            let intr_cap = notional * (p0 - kt * p1).max(0.0);
            let intr_flr = notional * (kt * p1 - p0).max(0.0);
            let cap = mdl
                .price_compounded_caplet_fitted(&curve, 0.25, 0.75, strike, notional, true)
                .unwrap();
            let flr = mdl
                .price_compounded_caplet_fitted(&curve, 0.25, 0.75, strike, notional, false)
                .unwrap();
            assert!(
                cap.is_finite() && cap >= 0.0 && cap >= intr_cap - 1e-9,
                "sigma={sigma}, k={strike}: cap={cap} < intr={intr_cap}"
            );
            assert!(
                flr.is_finite() && flr >= 0.0 && flr >= intr_flr - 1e-9,
                "sigma={sigma}, k={strike}: flr={flr} < intr={intr_flr}"
            );
            let rhs = notional * (p0 - kt * p1);
            assert!(
                ((cap - flr) - rhs).abs() < 1e-10 * notional * (1.0 + kt),
                "sigma={sigma}, k={strike}: parity diff={} vs {rhs}",
                cap - flr
            );
        }
    }
}

#[test]
fn twelve_meeting_commensurate_lattice_ad_and_tiny_vol_fourier() {
    // 1. 12-meeting commensurate lattice at sigma = 0: exact Dual.val() == f64 primal parity and FD match
    let curve = sample_curve_f64();
    let eval_f64 = |h_bump: f64| -> f64 {
        let meetings: Vec<_> = (1..=12)
            .map(|k| {
                let b = if k == 1 { h_bump } else { 0.0 };
                MeetingJump::new(
                    0.03 * k as f64,
                    vec![
                        (0.15, -0.0025 + b),
                        (0.50, 0.0),
                        (0.25, 0.0025),
                        (0.10, 0.0050),
                    ],
                )
                .unwrap()
            })
            .collect();
        SpikeHikeModel::new(0.15, 0.0, 0.04, meetings, vec![], None)
            .unwrap()
            .price_compounded_caplet_fitted(&curve, 0.50, 0.75, 0.0425, 1_000_000.0, true)
            .unwrap()
    };
    let pv_f64 = eval_f64(0.0);
    let h = 1e-7;
    let fd1 = (eval_f64(h) - eval_f64(-h)) / (2.0 * h);
    let h2 = 1e-4;
    let fd2 = (eval_f64(h2) - 2.0 * pv_f64 + eval_f64(-h2)) / (h2 * h2);

    let curve_d = SlopedZeroCurve {
        ref_date: ref_date(),
        r0: Dual::<1>::from_value(0.042),
        slope: Dual::<1>::from_value(0.0045),
    };
    let meetings_d: Vec<_> = (1..=12)
        .map(|k| {
            let h0 = if k == 1 {
                Dual::variable(-0.0025, 0)
            } else {
                Dual::from_value(-0.0025)
            };
            MeetingJump::new(
                0.03 * k as f64,
                vec![
                    (Dual::from_value(0.15), h0),
                    (Dual::from_value(0.50), Dual::from_value(0.0)),
                    (Dual::from_value(0.25), Dual::from_value(0.0025)),
                    (Dual::from_value(0.10), Dual::from_value(0.0050)),
                ],
            )
            .unwrap()
        })
        .collect();
    let pv_d = SpikeHikeModel::new(
        Dual::from_value(0.15),
        Dual::from_value(0.0),
        Dual::from_value(0.04),
        meetings_d,
        vec![],
        None,
    )
    .unwrap()
    .price_compounded_caplet_fitted(
        &curve_d,
        0.50,
        0.75,
        Dual::from_value(0.0425),
        Dual::from_value(1_000_000.0),
        true,
    )
    .unwrap();
    assert!(
        (pv_d.val() - pv_f64).abs() <= 1e-12,
        "12-meeting primal mismatch: Dual.val()={} vs f64={pv_f64}",
        pv_d.val()
    );
    assert!(
        (pv_d.d[0] - fd1).abs() < 1e-6 * fd1.abs(),
        "12-meeting Dual d1 {} vs FD {fd1}",
        pv_d.d[0]
    );

    let curve_d2 = SlopedZeroCurve {
        ref_date: ref_date(),
        r0: Dual2::<1>::from_value(0.042),
        slope: Dual2::<1>::from_value(0.0045),
    };
    let meetings_d2: Vec<_> = (1..=12)
        .map(|k| {
            let h0 = if k == 1 {
                Dual2::variable(-0.0025, 0)
            } else {
                Dual2::from_value(-0.0025)
            };
            MeetingJump::new(
                0.03 * k as f64,
                vec![
                    (Dual2::from_value(0.15), h0),
                    (Dual2::from_value(0.50), Dual2::from_value(0.0)),
                    (Dual2::from_value(0.25), Dual2::from_value(0.0025)),
                    (Dual2::from_value(0.10), Dual2::from_value(0.0050)),
                ],
            )
            .unwrap()
        })
        .collect();
    let pv_d2 = SpikeHikeModel::new(
        Dual2::from_value(0.15),
        Dual2::from_value(0.0),
        Dual2::from_value(0.04),
        meetings_d2,
        vec![],
        None,
    )
    .unwrap()
    .price_compounded_caplet_fitted(
        &curve_d2,
        0.50,
        0.75,
        Dual2::from_value(0.0425),
        Dual2::from_value(1_000_000.0),
        true,
    )
    .unwrap();
    assert!((pv_d2.val - pv_f64).abs() <= 1e-12);
    assert!((pv_d2.d1[0] - fd1).abs() < 1e-6 * fd1.abs());
    assert!(
        (pv_d2.d2[0][0] - fd2).abs() < 1e-4 * (1.0 + fd2.abs()),
        "12-meeting Dual2 d2 {} vs FD {fd2}",
        pv_d2.d2[0][0]
    );

    // 2. price_compounded_caplet_fourier_fitted at sigma = 1e-8 matches exact mixture & FD
    let eval_tiny = |r0: f64| {
        let c = FlatForwardCurve::new(ref_date(), r0);
        SpikeHikeModel::hull_white(0.0, 1e-8, r0)
            .unwrap()
            .price_compounded_caplet_fitted(&c, 0.25, 0.75, -0.005, 100.0, true)
            .unwrap()
    };
    let h_r = 1e-7;
    let fd_r0 = (eval_tiny(-0.005 + h_r) - eval_tiny(-0.005 - h_r)) / (2.0 * h_r);

    let r_d = Dual::<1>::variable(-0.005, 0);
    let c_d = FlatForwardCurve::new(ref_date(), r_d);
    let m_d =
        SpikeHikeModel::hull_white(Dual::from_value(0.0), Dual::from_value(1e-8), r_d).unwrap();
    let pv_exact_d = m_d
        .price_compounded_caplet_fitted(
            &c_d,
            0.25,
            0.75,
            Dual::from_value(-0.005),
            Dual::from_value(100.0),
            true,
        )
        .unwrap();
    let pv_fft_d = m_d
        .price_compounded_caplet_fourier_fitted(
            &c_d,
            0.25,
            0.75,
            Dual::from_value(-0.005),
            Dual::from_value(100.0),
            true,
        )
        .unwrap();
    assert!((pv_fft_d.val() - pv_exact_d.val()).abs() < 1e-14);
    assert!(
        (pv_fft_d.d[0] - pv_exact_d.d[0]).abs() < 1e-12,
        "sigma=1e-8 Fourier Dual d(PV)/dr0 {} vs exact {}",
        pv_fft_d.d[0],
        pv_exact_d.d[0]
    );
    assert!(
        (pv_fft_d.d[0] - fd_r0).abs() < 1e-6 * fd_r0.abs(),
        "sigma=1e-8 Fourier Dual d(PV)/dr0 {} vs FD {fd_r0}",
        pv_fft_d.d[0]
    );

    let _guard = TapeScope::guard();
    let r_t = TapeScope::with_active(|t| t.input(-0.005));
    let c_t = FlatForwardCurve::new(ref_date(), r_t);
    let m_t = SpikeHikeModel::hull_white(
        ql_ad::TapeVar::from_f64(0.0),
        ql_ad::TapeVar::from_f64(1e-8),
        r_t,
    )
    .unwrap();
    let pv_fft_t = m_t
        .price_compounded_caplet_fourier_fitted(
            &c_t,
            0.25,
            0.75,
            ql_ad::TapeVar::from_f64(-0.005),
            ql_ad::TapeVar::from_f64(100.0),
            true,
        )
        .unwrap();
    let adj = TapeScope::gradient_from(pv_fft_t);
    assert!(
        (adj.gradient(r_t) - fd_r0).abs() < 1e-6 * fd_r0.abs(),
        "sigma=1e-8 Fourier TapeVar d(PV)/dr0 {} vs FD {fd_r0}",
        adj.gradient(r_t)
    );
}

#[test]
fn sigma_calibration_multi_quote_rejects_zero_vega_tail_plateaus() {
    let curve_f64 = sample_curve_f64();
    let cfg = SigmaCalibrationConfig::default();

    // ITM caplets, ITM floorlets (negative & sub-intrinsic prices), OTM caplets at 0.0,
    // and unattainable upper-bound prices must all fail with CalibrationFailed.
    let cases: &[(&str, f64, f64, bool, f64)] = &[
        ("itm_cap_neg", 0.030, 0.030, true, -0.5),
        ("itm_cap_sub_intrinsic", 0.030, 0.030, true, 0.20),
        ("itm_floor_neg", 0.060, 0.060, false, -0.5),
        ("itm_floor_sub_intrinsic", 0.060, 0.060, false, 0.20),
        ("otm_cap_zero", 0.045, 0.050, true, 0.0),
        ("deep_otm_cap_neg", 0.150, 0.180, true, -0.5),
        ("above_sigma_max", 0.045, 0.050, true, 1.0e4),
    ];

    for &(label, k1, k2, is_cap, mkt_px) in cases {
        for &init_sig in &[0.0, 1e-6, 0.001, 0.01, 0.25] {
            let init = SpikeHikeModel::hull_white(0.15, init_sig, 0.04).unwrap();
            let quotes = [
                CapletCalibrationQuote {
                    t0: 0.25,
                    t1: 0.75,
                    strike: k1,
                    notional: 100.0,
                    is_cap,
                    market_price: mkt_px,
                    weight: 1.0,
                },
                CapletCalibrationQuote {
                    t0: 0.50,
                    t1: 1.00,
                    strike: k2,
                    notional: 100.0,
                    is_cap,
                    market_price: mkt_px,
                    weight: 1.0,
                },
            ];
            let res = calibrate_sigma_to_caplets(&init, &curve_f64, &quotes, &cfg);
            assert!(
                matches!(res, Err(SpikeHikeError::CalibrationFailed(_))),
                "{label} (init={init_sig}): expected CalibrationFailed, got {res:?}"
            );
        }

        // Verify exact TapeScope rollback (0 leaked ops) on rejected TapeVar calibrations.
        let _guard = TapeScope::guard();
        let curve_t = SlopedZeroCurve {
            ref_date: ref_date(),
            r0: ql_ad::TapeVar::from_f64(0.042),
            slope: ql_ad::TapeVar::from_f64(0.0045),
        };
        let init_t = SpikeHikeModel::hull_white(
            ql_ad::TapeVar::from_f64(0.15),
            ql_ad::TapeVar::from_f64(0.01),
            ql_ad::TapeVar::from_f64(0.04),
        )
        .unwrap();
        let p1 = TapeScope::with_active(|t| t.input(mkt_px));
        let p2 = TapeScope::with_active(|t| t.input(mkt_px));
        let quotes_t = [
            CapletCalibrationQuote {
                t0: 0.25,
                t1: 0.75,
                strike: ql_ad::TapeVar::from_f64(k1),
                notional: ql_ad::TapeVar::from_f64(100.0),
                is_cap,
                market_price: p1,
                weight: 1.0,
            },
            CapletCalibrationQuote {
                t0: 0.50,
                t1: 1.00,
                strike: ql_ad::TapeVar::from_f64(k2),
                notional: ql_ad::TapeVar::from_f64(100.0),
                is_cap,
                market_price: p2,
                weight: 1.0,
            },
        ];
        let len_before = TapeScope::with_active(|t| t.len());
        let res_t = calibrate_sigma_to_caplets(&init_t, &curve_t, &quotes_t, &cfg);
        assert!(
            matches!(res_t, Err(SpikeHikeError::CalibrationFailed(_))),
            "{label} (TapeVar): expected CalibrationFailed, got {res_t:?}"
        );
        assert_eq!(
            TapeScope::with_active(|t| t.len()),
            len_before,
            "{label}: TapeScope leaked ops on CalibrationFailed"
        );
    }

    // Opposite-tail unattainable strip, flat zero-vega plateau, and strictly-clamped lower boundary
    // must also reject with CalibrationFailed and 0 leaked TapeScope ops.
    let extra_reject_strips: &[(
        &str,
        SigmaCalibrationConfig,
        [CapletCalibrationQuote<f64>; 2],
    )] = &[
        (
            "mixed_opposite_tail",
            cfg,
            [
                CapletCalibrationQuote {
                    t0: 0.25,
                    t1: 0.75,
                    strike: 0.025,
                    notional: 100.0,
                    is_cap: true,
                    market_price: -0.5,
                    weight: 1.0,
                },
                CapletCalibrationQuote {
                    t0: 0.50,
                    t1: 1.00,
                    strike: 0.200,
                    notional: 100.0,
                    is_cap: true,
                    market_price: 5.0e3,
                    weight: 1.0,
                },
            ],
        ),
        (
            "flat_zero_vega_plateau",
            SigmaCalibrationConfig {
                sigma_min: 1e-6,
                sigma_max: 0.005,
                tol: 1e-12,
                max_iter: 100,
            },
            [
                CapletCalibrationQuote {
                    t0: 0.25,
                    t1: 0.50,
                    strike: 0.50,
                    notional: 100.0,
                    is_cap: true,
                    market_price: 0.01,
                    weight: 1.0,
                },
                CapletCalibrationQuote {
                    t0: 0.50,
                    t1: 0.75,
                    strike: 0.60,
                    notional: 100.0,
                    is_cap: true,
                    market_price: 0.02,
                    weight: 1.0,
                },
            ],
        ),
        (
            "atm_zero_and_otm_zero_at_sigma_min",
            cfg,
            [
                CapletCalibrationQuote {
                    t0: 0.25,
                    t1: 0.75,
                    strike: 0.0442,
                    notional: 100.0,
                    is_cap: true,
                    market_price: 0.0,
                    weight: 1.0,
                },
                CapletCalibrationQuote {
                    t0: 0.50,
                    t1: 1.00,
                    strike: 0.055,
                    notional: 100.0,
                    is_cap: true,
                    market_price: 0.0,
                    weight: 1.0,
                },
            ],
        ),
    ];
    for (label, c, qs) in extra_reject_strips {
        for &init_sig in &[0.0, 0.001, 0.01, 0.10] {
            let init = SpikeHikeModel::hull_white(0.15, init_sig, 0.04).unwrap();
            let res = calibrate_sigma_to_caplets(&init, &curve_f64, qs, c);
            assert!(
                matches!(res, Err(SpikeHikeError::CalibrationFailed(_))),
                "{label} (init={init_sig}): expected CalibrationFailed, got {res:?}"
            );
        }
        let _guard = TapeScope::guard();
        let curve_t = SlopedZeroCurve {
            ref_date: ref_date(),
            r0: ql_ad::TapeVar::from_f64(0.042),
            slope: ql_ad::TapeVar::from_f64(0.0045),
        };
        let init_t = SpikeHikeModel::hull_white(
            ql_ad::TapeVar::from_f64(0.15),
            ql_ad::TapeVar::from_f64(0.01),
            ql_ad::TapeVar::from_f64(0.04),
        )
        .unwrap();
        let qs_t: Vec<_> = qs
            .iter()
            .map(|q| CapletCalibrationQuote {
                t0: q.t0,
                t1: q.t1,
                strike: ql_ad::TapeVar::from_f64(q.strike),
                notional: ql_ad::TapeVar::from_f64(q.notional),
                is_cap: q.is_cap,
                market_price: TapeScope::with_active(|t| t.input(q.market_price)),
                weight: q.weight,
            })
            .collect();
        let len_before = TapeScope::with_active(|t| t.len());
        let res_t = calibrate_sigma_to_caplets(&init_t, &curve_t, &qs_t, c);
        assert!(
            matches!(res_t, Err(SpikeHikeError::CalibrationFailed(_))),
            "{label} (TapeVar): expected CalibrationFailed, got {res_t:?}"
        );
        assert_eq!(TapeScope::with_active(|t| t.len()), len_before);
    }
}

#[test]
fn sigma_calibration_multi_quote_scale_invariance_multistart_and_boundary_recovery() {
    let curve_f64 = sample_curve_f64();
    let default_cfg = SigmaCalibrationConfig::default();

    let mk_strip = |true_sig: f64,
                    t0: f64,
                    t1: f64,
                    strikes: [f64; 2],
                    notional: f64,
                    weight: f64|
     -> [CapletCalibrationQuote<f64>; 2] {
        let m = SpikeHikeModel::hull_white(0.15, true_sig, 0.04).unwrap();
        let p0 = m
            .price_compounded_caplet_fitted(&curve_f64, t0, t1, strikes[0], notional, true)
            .unwrap();
        let p1 = m
            .price_compounded_caplet_fitted(&curve_f64, t0, t1, strikes[1], notional, true)
            .unwrap();
        [
            CapletCalibrationQuote {
                t0,
                t1,
                strike: strikes[0],
                notional,
                is_cap: true,
                market_price: p0,
                weight,
            },
            CapletCalibrationQuote {
                t0,
                t1,
                strike: strikes[1],
                notional,
                is_cap: true,
                market_price: p1,
                weight,
            },
        ]
    };

    // 1. Scale-invariant unit-notional & tiny-weight low-vol wing + near-sigma_min ATM strips.
    let wing_unit = mk_strip(0.005, 0.25, 0.50, [0.054, 0.055], 1.0, 1.0);
    let wing_tiny_w = mk_strip(0.005, 0.25, 0.50, [0.054, 0.055], 1.0, 1e-5);
    for (label, qs) in [("wing_unit", &wing_unit), ("wing_tiny_w", &wing_tiny_w)] {
        for &init_sig in &[0.0, 0.001, 0.005, 0.01, 0.20] {
            let init = SpikeHikeModel::hull_white(0.15, init_sig, 0.04).unwrap();
            let res = calibrate_sigma_to_caplets(&init, &curve_f64, qs, &default_cfg).unwrap();
            assert!(
                (res.sigma - 0.005).abs() < 1e-11,
                "{label} (init={init_sig}): expected 0.005, got {}",
                res.sigma
            );
        }
    }
    // Verify Dual2 & TapeVar IFT AD on tiny-weight unit-notional wing strip match central FD.
    {
        let h_w = 1e-10;
        let mut qp = wing_tiny_w;
        qp[0].market_price += h_w;
        let mut qm = wing_tiny_w;
        qm[0].market_price -= h_w;
        let init_w = SpikeHikeModel::hull_white(0.15, 0.0, 0.04).unwrap();
        let sp = calibrate_sigma_to_caplets(&init_w, &curve_f64, &qp, &default_cfg)
            .unwrap()
            .sigma;
        let sm = calibrate_sigma_to_caplets(&init_w, &curve_f64, &qm, &default_cfg)
            .unwrap()
            .sigma;
        let fd1_w = (sp - sm) / (2.0 * h_w);
        let fd2_w = (sp - 2.0 * 0.005 + sm) / (h_w * h_w);
        let curve_w_d2 = SlopedZeroCurve {
            ref_date: ref_date(),
            r0: Dual2::<1>::from_value(0.042),
            slope: Dual2::<1>::from_value(0.0045),
        };
        let init_w_d2 = SpikeHikeModel::hull_white(
            Dual2::<1>::from_value(0.15),
            Dual2::from_value(0.0),
            Dual2::from_value(0.04),
        )
        .unwrap();
        let qs_w_d2 = [
            CapletCalibrationQuote {
                t0: 0.25,
                t1: 0.50,
                strike: Dual2::from_value(0.054),
                notional: Dual2::from_value(1.0),
                is_cap: true,
                market_price: Dual2::variable(wing_tiny_w[0].market_price, 0),
                weight: 1e-5,
            },
            CapletCalibrationQuote {
                t0: 0.25,
                t1: 0.50,
                strike: Dual2::from_value(0.055),
                notional: Dual2::from_value(1.0),
                is_cap: true,
                market_price: Dual2::from_value(wing_tiny_w[1].market_price),
                weight: 1e-5,
            },
        ];
        let res_w_d2 =
            calibrate_sigma_to_caplets(&init_w_d2, &curve_w_d2, &qs_w_d2, &default_cfg).unwrap();
        assert!(
            (res_w_d2.sigma.d1[0] - fd1_w).abs() < 1e-4 * fd1_w.abs(),
            "wing_tiny_w Dual2 d1 {} vs FD {fd1_w}",
            res_w_d2.sigma.d1[0]
        );
        assert!(
            (res_w_d2.sigma.d2[0][0] - fd2_w).abs() < 5e-3 * fd2_w.abs(),
            "wing_tiny_w Dual2 d2 {} vs FD {fd2_w}",
            res_w_d2.sigma.d2[0][0]
        );
        let _guard = TapeScope::guard();
        let curve_w_t = SlopedZeroCurve {
            ref_date: ref_date(),
            r0: ql_ad::TapeVar::from_f64(0.042),
            slope: ql_ad::TapeVar::from_f64(0.0045),
        };
        let init_w_t = SpikeHikeModel::hull_white(
            ql_ad::TapeVar::from_f64(0.15),
            ql_ad::TapeVar::from_f64(0.0),
            ql_ad::TapeVar::from_f64(0.04),
        )
        .unwrap();
        let p0_t = TapeScope::with_active(|t| t.input(wing_tiny_w[0].market_price));
        let qs_w_t = [
            CapletCalibrationQuote {
                t0: 0.25,
                t1: 0.50,
                strike: ql_ad::TapeVar::from_f64(0.054),
                notional: ql_ad::TapeVar::from_f64(1.0),
                is_cap: true,
                market_price: p0_t,
                weight: 1e-5,
            },
            CapletCalibrationQuote {
                t0: 0.25,
                t1: 0.50,
                strike: ql_ad::TapeVar::from_f64(0.055),
                notional: ql_ad::TapeVar::from_f64(1.0),
                is_cap: true,
                market_price: ql_ad::TapeVar::from_f64(wing_tiny_w[1].market_price),
                weight: 1e-5,
            },
        ];
        let sig_w_t = calibrate_sigma_to_caplets(&init_w_t, &curve_w_t, &qs_w_t, &default_cfg)
            .unwrap()
            .sigma;
        let g_w = TapeScope::gradient_from(sig_w_t).gradient(p0_t);
        assert!(
            (g_w - res_w_d2.sigma.d1[0]).abs() < 1e-10 * res_w_d2.sigma.d1[0].abs(),
            "wing_tiny_w TapeVar d1 {g_w} vs Dual2 {}",
            res_w_d2.sigma.d1[0]
        );
    }

    let near_min_cfg = SigmaCalibrationConfig {
        sigma_min: 0.001,
        sigma_max: 0.50,
        tol: 1e-12,
        max_iter: 100,
    };
    let near_min_qs = mk_strip(0.001001, 0.25, 0.50, [0.044, 0.045], 1.0, 1.0);
    for &init_sig in &[0.0, 0.001, 0.01, 0.25] {
        let init = SpikeHikeModel::hull_white(0.15, init_sig, 0.04).unwrap();
        let res =
            calibrate_sigma_to_caplets(&init, &curve_f64, &near_min_qs, &near_min_cfg).unwrap();
        assert!(
            (res.sigma - 0.001001).abs() < 1e-11,
            "near_min (init={init_sig}): expected 0.001001, got {}",
            res.sigma
        );
    }

    // 2. Multi-start convergence from sigma = 0.0 and 0.001 across ATM, OTM, high-vol, and mixed strips.
    let multistart_cases = [
        ("near_atm_low_vol", 0.005, 0.25, 0.75, [0.044, 0.046], 100.0),
        ("high_vol_1m", 0.080, 0.25, 0.75, [0.040, 0.055], 1.0e6),
        (
            "mixed_deep_otm_atm",
            0.015,
            0.25,
            0.75,
            [0.200, 0.0445],
            100.0,
        ),
        ("otm_mid_vol", 0.015, 0.25, 0.75, [0.052, 0.058], 100.0),
        ("otm_high_vol", 0.080, 0.25, 0.75, [0.065, 0.085], 100.0),
    ];
    for &(label, true_sig, t0, t1, strikes, notional) in &multistart_cases {
        let qs = mk_strip(true_sig, t0, t1, strikes, notional, 1.0);
        for &init_sig in &[0.0, 0.001, 0.45] {
            let init = SpikeHikeModel::hull_white(0.15, init_sig, 0.04).unwrap();
            let res = calibrate_sigma_to_caplets(&init, &curve_f64, &qs, &default_cfg).unwrap();
            assert!(
                (res.sigma - true_sig).abs() < 1e-10,
                "{label} (init={init_sig}): expected {true_sig}, got {}",
                res.sigma
            );
        }
    }

    // Steep-skew interior strip starting from init.sigma = 0.0 with exact Dual2 IFT AD.
    let m_low = SpikeHikeModel::hull_white(0.15, 0.010, 0.04).unwrap();
    let m_high = SpikeHikeModel::hull_white(0.15, 0.024, 0.04).unwrap();
    let p_skew0 = m_low
        .price_compounded_caplet_fitted(&curve_f64, 0.25, 0.75, 0.043, 100.0, true)
        .unwrap();
    let p_skew1 = m_high
        .price_compounded_caplet_fitted(&curve_f64, 0.25, 0.75, 0.049, 100.0, true)
        .unwrap();
    let skew_qs_f64 = |dp0: f64| {
        [
            CapletCalibrationQuote {
                t0: 0.25,
                t1: 0.75,
                strike: 0.043,
                notional: 100.0,
                is_cap: true,
                market_price: p_skew0 + dp0,
                weight: 1.0,
            },
            CapletCalibrationQuote {
                t0: 0.25,
                t1: 0.75,
                strike: 0.049,
                notional: 100.0,
                is_cap: true,
                market_price: p_skew1,
                weight: 1.0,
            },
        ]
    };
    let init0 = SpikeHikeModel::hull_white(0.15, 0.0, 0.04).unwrap();
    let skew_sig0 = calibrate_sigma_to_caplets(&init0, &curve_f64, &skew_qs_f64(0.0), &default_cfg)
        .unwrap()
        .sigma;
    let h = 1e-5;
    let sp = calibrate_sigma_to_caplets(&init0, &curve_f64, &skew_qs_f64(h), &default_cfg)
        .unwrap()
        .sigma;
    let sm = calibrate_sigma_to_caplets(&init0, &curve_f64, &skew_qs_f64(-h), &default_cfg)
        .unwrap()
        .sigma;
    let fd1 = (sp - sm) / (2.0 * h);
    let fd2 = (sp - 2.0 * skew_sig0 + sm) / (h * h);

    let curve_d2 = SlopedZeroCurve {
        ref_date: ref_date(),
        r0: Dual2::<1>::from_value(0.042),
        slope: Dual2::<1>::from_value(0.0045),
    };
    let init0_d2 = SpikeHikeModel::hull_white(
        Dual2::<1>::from_value(0.15),
        Dual2::from_value(0.0),
        Dual2::from_value(0.04),
    )
    .unwrap();
    let skew_qs_d2 = [
        CapletCalibrationQuote {
            t0: 0.25,
            t1: 0.75,
            strike: Dual2::from_value(0.043),
            notional: Dual2::from_value(100.0),
            is_cap: true,
            market_price: Dual2::variable(p_skew0, 0),
            weight: 1.0,
        },
        CapletCalibrationQuote {
            t0: 0.25,
            t1: 0.75,
            strike: Dual2::from_value(0.049),
            notional: Dual2::from_value(100.0),
            is_cap: true,
            market_price: Dual2::from_value(p_skew1),
            weight: 1.0,
        },
    ];
    let skew_res_d2 =
        calibrate_sigma_to_caplets(&init0_d2, &curve_d2, &skew_qs_d2, &default_cfg).unwrap();
    assert!((skew_res_d2.sigma.val - skew_sig0).abs() < 1e-13);
    assert!(
        (skew_res_d2.sigma.d1[0] - fd1).abs() < 1e-6 * (1.0 + fd1.abs()),
        "steep-skew Dual2 d1 {} vs FD {fd1}",
        skew_res_d2.sigma.d1[0]
    );
    assert!(
        (skew_res_d2.sigma.d2[0][0] - fd2).abs() < 2e-4 * (1.0 + fd2.abs()),
        "steep-skew Dual2 d2 {} vs FD {fd2}",
        skew_res_d2.sigma.d2[0][0]
    );

    // 3. Exact sigma_min & sigma_max multi-quote boundary recovery + mixed-skew stationary minimum
    //    at sigma_min = 0.005 (all with exact Dual2 IFT AD).
    let bnd_cfg = SigmaCalibrationConfig {
        sigma_min: 0.005,
        sigma_max: 0.080,
        tol: 1e-12,
        max_iter: 100,
    };
    for &true_sig in &[0.005, 0.080] {
        let qs = mk_strip(true_sig, 0.25, 0.75, [0.044, 0.048], 100.0, 1.0);
        for &init_sig in &[0.0, 0.005, 0.02, 0.080, 0.20] {
            let init = SpikeHikeModel::hull_white(0.15, init_sig, 0.04).unwrap();
            let res = calibrate_sigma_to_caplets(&init, &curve_f64, &qs, &bnd_cfg).unwrap();
            assert!(
                (res.sigma - true_sig).abs() < 1e-11,
                "boundary true_sig={true_sig} (init={init_sig}): got {}",
                res.sigma
            );
        }
        // Check Dual2 IFT AD right at exact boundary against unconstrained FD on wider bracket.
        let qs_d2 = [
            CapletCalibrationQuote {
                t0: 0.25,
                t1: 0.75,
                strike: Dual2::from_value(0.044),
                notional: Dual2::from_value(100.0),
                is_cap: true,
                market_price: Dual2::variable(qs[0].market_price, 0),
                weight: 1.0,
            },
            CapletCalibrationQuote {
                t0: 0.25,
                t1: 0.75,
                strike: Dual2::from_value(0.048),
                notional: Dual2::from_value(100.0),
                is_cap: true,
                market_price: Dual2::from_value(qs[1].market_price),
                weight: 1.0,
            },
        ];
        let res_d2 = calibrate_sigma_to_caplets(&init0_d2, &curve_d2, &qs_d2, &bnd_cfg).unwrap();
        let mut qp = qs;
        qp[0].market_price += h;
        let mut qm = qs;
        qm[0].market_price -= h;
        let bnd_fd1 = (calibrate_sigma_to_caplets(&init0, &curve_f64, &qp, &default_cfg)
            .unwrap()
            .sigma
            - calibrate_sigma_to_caplets(&init0, &curve_f64, &qm, &default_cfg)
                .unwrap()
                .sigma)
            / (2.0 * h);
        let bnd_fd2 = (calibrate_sigma_to_caplets(&init0, &curve_f64, &qp, &default_cfg)
            .unwrap()
            .sigma
            - 2.0 * true_sig
            + calibrate_sigma_to_caplets(&init0, &curve_f64, &qm, &default_cfg)
                .unwrap()
                .sigma)
            / (h * h);
        assert!(
            (res_d2.sigma.d1[0] - bnd_fd1).abs() < 1e-6 * (1.0 + bnd_fd1.abs()),
            "boundary {true_sig} Dual2 d1 {} vs FD {bnd_fd1}",
            res_d2.sigma.d1[0]
        );
        assert!(
            (res_d2.sigma.d2[0][0] - bnd_fd2).abs() < 5e-4 * (1.0 + bnd_fd2.abs()),
            "boundary {true_sig} Dual2 d2 {} vs FD {bnd_fd2}",
            res_d2.sigma.d2[0][0]
        );
    }

    // Mixed-skew strip whose exact stationary global minimum sits right at sigma_min = 0.005.
    let curve_d1 = SlopedZeroCurve {
        ref_date: ref_date(),
        r0: Dual::<1>::from_value(0.042),
        slope: Dual::<1>::from_value(0.0045),
    };
    let m_bnd_d1 = SpikeHikeModel::hull_white(
        Dual::<1>::from_value(0.15),
        Dual::variable(0.005, 0),
        Dual::from_value(0.04),
    )
    .unwrap();
    let pv0_d = m_bnd_d1
        .price_compounded_caplet_fitted(
            &curve_d1,
            0.25,
            0.75,
            Dual::from_value(0.043),
            Dual::from_value(100.0),
            true,
        )
        .unwrap();
    let pv1_d = m_bnd_d1
        .price_compounded_caplet_fitted(
            &curve_d1,
            0.25,
            0.75,
            Dual::from_value(0.048),
            Dual::from_value(100.0),
            true,
        )
        .unwrap();
    let delta0 = 0.005;
    let mkt0 = pv0_d.val() + delta0;
    let mkt1 = pv1_d.val() - delta0 * (pv0_d.d[0] / pv1_d.d[0]);
    let mixed_bnd_qs = [
        CapletCalibrationQuote {
            t0: 0.25,
            t1: 0.75,
            strike: 0.043,
            notional: 100.0,
            is_cap: true,
            market_price: mkt0,
            weight: 1.0,
        },
        CapletCalibrationQuote {
            t0: 0.25,
            t1: 0.75,
            strike: 0.048,
            notional: 100.0,
            is_cap: true,
            market_price: mkt1,
            weight: 1.0,
        },
    ];
    for &init_sig in &[0.0, 0.005, 0.02, 0.08] {
        let init = SpikeHikeModel::hull_white(0.15, init_sig, 0.04).unwrap();
        let res = calibrate_sigma_to_caplets(&init, &curve_f64, &mixed_bnd_qs, &bnd_cfg).unwrap();
        assert!(
            (res.sigma - 0.005).abs() < 1e-11,
            "mixed_bnd (init={init_sig}): expected 0.005, got {}",
            res.sigma
        );
    }

    // Shifting mixed_bnd_qs downward so unconstrained stationary point falls strictly below
    // sigma_min = 0.005 must still reject as clamped at boundary.
    let mut clamped_qs = mixed_bnd_qs;
    clamped_qs[0].market_price -= 0.02;
    assert!(matches!(
        calibrate_sigma_to_caplets(&init0, &curve_f64, &clamped_qs, &bnd_cfg),
        Err(SpikeHikeError::CalibrationFailed(_))
    ));

    // Exact Dual2 IFT AD on the mixed-skew stationary minimum at sigma_min = 0.005.
    let mixed_bnd_d2 = [
        CapletCalibrationQuote {
            t0: 0.25,
            t1: 0.75,
            strike: Dual2::from_value(0.043),
            notional: Dual2::from_value(100.0),
            is_cap: true,
            market_price: Dual2::variable(mkt0, 0),
            weight: 1.0,
        },
        CapletCalibrationQuote {
            t0: 0.25,
            t1: 0.75,
            strike: Dual2::from_value(0.048),
            notional: Dual2::from_value(100.0),
            is_cap: true,
            market_price: Dual2::from_value(mkt1),
            weight: 1.0,
        },
    ];
    let mb_res_d2 =
        calibrate_sigma_to_caplets(&init0_d2, &curve_d2, &mixed_bnd_d2, &bnd_cfg).unwrap();
    let mut mb_p = mixed_bnd_qs;
    mb_p[0].market_price += h;
    let mut mb_m = mixed_bnd_qs;
    mb_m[0].market_price -= h;
    let mb_sp = calibrate_sigma_to_caplets(&init0, &curve_f64, &mb_p, &default_cfg)
        .unwrap()
        .sigma;
    let mb_sm = calibrate_sigma_to_caplets(&init0, &curve_f64, &mb_m, &default_cfg)
        .unwrap()
        .sigma;
    let mb_fd1 = (mb_sp - mb_sm) / (2.0 * h);
    let mb_fd2 = (mb_sp - 2.0 * 0.005 + mb_sm) / (h * h);
    assert!(
        (mb_res_d2.sigma.d1[0] - mb_fd1).abs() < 1e-6 * (1.0 + mb_fd1.abs()),
        "mixed_bnd Dual2 d1 {} vs FD {mb_fd1}",
        mb_res_d2.sigma.d1[0]
    );
    assert!(
        (mb_res_d2.sigma.d2[0][0] - mb_fd2).abs() < 5e-4 * (1.0 + mb_fd2.abs()),
        "mixed_bnd Dual2 d2 {} vs FD {mb_fd2}",
        mb_res_d2.sigma.d2[0][0]
    );

    // Mixed-skew stationary minimum at sigma_max = 0.080 + clamped-above rejection.
    let m_top_d1 = SpikeHikeModel::hull_white(
        Dual::<1>::from_value(0.15),
        Dual::variable(0.080, 0),
        Dual::from_value(0.04),
    )
    .unwrap();
    let tv0 = m_top_d1
        .price_compounded_caplet_fitted(
            &curve_d1,
            0.25,
            0.75,
            Dual::from_value(0.043),
            Dual::from_value(100.0),
            true,
        )
        .unwrap();
    let tv1 = m_top_d1
        .price_compounded_caplet_fitted(
            &curve_d1,
            0.25,
            0.75,
            Dual::from_value(0.055),
            Dual::from_value(100.0),
            true,
        )
        .unwrap();
    let tmkt0 = tv0.val() + 0.05;
    let tmkt1 = tv1.val() - 0.05 * (tv0.d[0] / tv1.d[0]);
    let top_bnd_qs = [
        CapletCalibrationQuote {
            t0: 0.25,
            t1: 0.75,
            strike: 0.043,
            notional: 100.0,
            is_cap: true,
            market_price: tmkt0,
            weight: 1.0,
        },
        CapletCalibrationQuote {
            t0: 0.25,
            t1: 0.75,
            strike: 0.055,
            notional: 100.0,
            is_cap: true,
            market_price: tmkt1,
            weight: 1.0,
        },
    ];
    let top_res = calibrate_sigma_to_caplets(&init0, &curve_f64, &top_bnd_qs, &bnd_cfg).unwrap();
    assert!((top_res.sigma - 0.080).abs() < 1e-11);
    let mut clamped_hi = top_bnd_qs;
    clamped_hi[0].market_price += 0.20;
    assert!(matches!(
        calibrate_sigma_to_caplets(&init0, &curve_f64, &clamped_hi, &bnd_cfg),
        Err(SpikeHikeError::CalibrationFailed(_))
    ));
}

#[test]
fn markov_meeting_chain_causal_independence_of_future_transitions() {
    let curve_f64 = sample_curve_f64();

    // 1. TapeVar & Dual2 gradients wrt future step (time = 1.50 > 0.75) transition entries must
    //    be identically 0.0 for all t <= 0.75 quantities (discount, forward, futures, exact & Fourier caplet).
    {
        let _guard = TapeScope::guard();
        let curve_t = SlopedZeroCurve {
            ref_date: ref_date(),
            r0: ql_ad::TapeVar::from_f64(0.042),
            slope: ql_ad::TapeVar::from_f64(0.0045),
        };
        let p00 = TapeScope::with_active(|t| t.input(0.6));
        let p01 = TapeScope::with_active(|t| t.input(0.4));
        let p10 = TapeScope::with_active(|t| t.input(0.3));
        let p11 = TapeScope::with_active(|t| t.input(0.7));
        let mk_t = SpikeHikeModel::hull_white(
            ql_ad::TapeVar::from_f64(0.15),
            ql_ad::TapeVar::from_f64(0.01),
            ql_ad::TapeVar::from_f64(0.04),
        )
        .unwrap()
        .with_markov_meetings(MarkovMeetingChain {
            initial_regime_probs: [ql_ad::TapeVar::from_f64(0.5), ql_ad::TapeVar::from_f64(0.5)],
            steps: vec![
                MarkovMeetingStep {
                    time: 0.40,
                    regime_outcomes: [
                        vec![
                            (ql_ad::TapeVar::from_f64(0.5), ql_ad::TapeVar::from_f64(0.0)),
                            (
                                ql_ad::TapeVar::from_f64(0.5),
                                ql_ad::TapeVar::from_f64(0.0025),
                            ),
                        ],
                        vec![
                            (
                                ql_ad::TapeVar::from_f64(0.5),
                                ql_ad::TapeVar::from_f64(-0.0025),
                            ),
                            (ql_ad::TapeVar::from_f64(0.5), ql_ad::TapeVar::from_f64(0.0)),
                        ],
                    ],
                    transition: [
                        [ql_ad::TapeVar::from_f64(1.0), ql_ad::TapeVar::from_f64(0.0)],
                        [ql_ad::TapeVar::from_f64(0.0), ql_ad::TapeVar::from_f64(1.0)],
                    ],
                },
                MarkovMeetingStep {
                    time: 1.50,
                    regime_outcomes: [
                        vec![(
                            ql_ad::TapeVar::from_f64(1.0),
                            ql_ad::TapeVar::from_f64(0.005),
                        )],
                        vec![(
                            ql_ad::TapeVar::from_f64(1.0),
                            ql_ad::TapeVar::from_f64(-0.005),
                        )],
                    ],
                    transition: [[p00, p01], [p10, p11]],
                },
            ],
        })
        .unwrap();

        let u_t = Complex::new(
            TapeScope::with_active(|t| t.input(2.5)),
            ql_ad::TapeVar::from_f64(-0.5),
        );
        let cf_q = mk_t
            .integrated_rate_char_func(0.25, 0.75, u_t, PricingMeasure::RiskNeutral)
            .unwrap();
        let cf_t1 = mk_t
            .integrated_rate_char_func(0.25, 0.75, u_t, PricingMeasure::ForwardT1)
            .unwrap();
        let outputs = [
            ("discount(0.75)", mk_t.discount(0.75).unwrap()),
            (
                "discount_fitted(0.75)",
                mk_t.discount_fitted(&curve_t, 0.75).unwrap(),
            ),
            (
                "compounded_forward(0.25,0.75)",
                mk_t.compounded_forward(0.25, 0.75).unwrap(),
            ),
            (
                "sofr_futures(0.25,0.75)",
                mk_t.sofr_futures_rate(0.25, 0.75).unwrap(),
            ),
            ("char_func_q.re", cf_q.re),
            ("char_func_q.im", cf_q.im),
            ("char_func_t1.re", cf_t1.re),
            ("char_func_t1.im", cf_t1.im),
            (
                "caplet_fitted(0.25,0.75)",
                mk_t.price_compounded_caplet_fitted(
                    &curve_t,
                    0.25,
                    0.75,
                    ql_ad::TapeVar::from_f64(0.045),
                    ql_ad::TapeVar::from_f64(1.0e6),
                    true,
                )
                .unwrap(),
            ),
            (
                "caplet_fourier(0.25,0.75)",
                mk_t.price_compounded_caplet_fourier_fitted(
                    &curve_t,
                    0.25,
                    0.75,
                    ql_ad::TapeVar::from_f64(0.045),
                    ql_ad::TapeVar::from_f64(1.0e6),
                    true,
                )
                .unwrap(),
            ),
        ];
        for (name, out) in outputs {
            let g = TapeScope::gradient_from(out);
            for (lbl, v) in [("p00", p00), ("p01", p01), ("p10", p10), ("p11", p11)] {
                assert_eq!(
                    g.gradient(v),
                    0.0,
                    "non-causal TapeVar gradient d({name})/d({lbl}) = {}",
                    g.gradient(v)
                );
            }
        }
    }

    // Dual2 check on future transition entry (including when ALL steps are strictly after t).
    let curve_d2 = SlopedZeroCurve {
        ref_date: ref_date(),
        r0: Dual2::<2>::from_value(0.042),
        slope: Dual2::<2>::from_value(0.0045),
    };
    let mk_future_only = SpikeHikeModel::hull_white(
        Dual2::<2>::from_value(0.15),
        Dual2::from_value(0.01),
        Dual2::from_value(0.04),
    )
    .unwrap()
    .with_markov_meetings(MarkovMeetingChain {
        initial_regime_probs: [Dual2::variable(0.5, 0), Dual2::from_value(0.5)],
        steps: vec![MarkovMeetingStep {
            time: 1.50,
            regime_outcomes: [
                vec![(Dual2::from_value(1.0), Dual2::variable(0.005, 1))],
                vec![(Dual2::from_value(1.0), Dual2::from_value(-0.005))],
            ],
            transition: [
                [Dual2::from_value(1.0), Dual2::from_value(0.0)],
                [Dual2::from_value(0.0), Dual2::from_value(1.0)],
            ],
        }],
    })
    .unwrap();
    let df_d2 = mk_future_only.discount(0.75).unwrap();
    let cap_d2 = mk_future_only
        .price_compounded_caplet_fourier_fitted(
            &curve_d2,
            0.25,
            0.75,
            Dual2::from_value(0.045),
            Dual2::from_value(1.0e6),
            true,
        )
        .unwrap();
    assert_eq!(df_d2.d1, [0.0, 0.0]);
    assert_eq!(df_d2.d2, [[0.0, 0.0], [0.0, 0.0]]);
    assert_eq!(cap_d2.d1, [0.0, 0.0]);
    assert_eq!(cap_d2.d2, [[0.0, 0.0], [0.0, 0.0]]);

    // 2. Valid PROB_SUM_TOL future transition row [0.5, 0.5 + 5e-10] at t = 1.50 must not perturb
    //    Put-Call parity on [0.25, 0.75] (both exact mixture and Fourier pricers).
    let notional = 1.0e6;
    let strike = 0.045;
    let mk_tol = SpikeHikeModel::hull_white(0.15, 0.01, 0.04)
        .unwrap()
        .with_markov_meetings(MarkovMeetingChain {
            initial_regime_probs: [0.5, 0.5],
            steps: vec![
                MarkovMeetingStep {
                    time: 0.40,
                    regime_outcomes: [
                        vec![(0.5, 0.0), (0.5, 0.0025)],
                        vec![(0.5, -0.0025), (0.5, 0.0)],
                    ],
                    transition: [[1.0, 0.0], [0.0, 1.0]],
                },
                MarkovMeetingStep {
                    time: 1.50,
                    regime_outcomes: [vec![(1.0, 0.005)], vec![(1.0, -0.005)]],
                    transition: [[0.5, 0.5 + 5e-10], [0.5, 0.5]],
                },
            ],
        })
        .unwrap();
    let p0 = curve_f64.discount_factor(0.25);
    let p1 = curve_f64.discount_factor(0.75);
    let parity_rhs = notional * (p0 - (1.0 + 0.5 * strike) * p1);
    let cap_mix = mk_tol
        .price_compounded_caplet_fitted(&curve_f64, 0.25, 0.75, strike, notional, true)
        .unwrap();
    let flr_mix = mk_tol
        .price_compounded_caplet_fitted(&curve_f64, 0.25, 0.75, strike, notional, false)
        .unwrap();
    assert!(
        ((cap_mix - flr_mix) - parity_rhs).abs() < 1e-12 * notional,
        "mixture Put-Call parity violated: err = {}",
        ((cap_mix - flr_mix) - parity_rhs).abs()
    );
    let cap_fft = mk_tol
        .price_compounded_caplet_fourier_fitted(&curve_f64, 0.25, 0.75, strike, notional, true)
        .unwrap();
    let flr_fft = mk_tol
        .price_compounded_caplet_fourier_fitted(&curve_f64, 0.25, 0.75, strike, notional, false)
        .unwrap();
    assert!(
        ((cap_fft - flr_fft) - parity_rhs).abs() < 1e-9 * notional,
        "Fourier Put-Call parity violated: err = {}",
        ((cap_fft - flr_fft) - parity_rhs).abs()
    );
}

#[test]
fn underflowed_softmax_tapevar_and_zero_prob_markov_regime() {
    let curve_f64 = sample_curve_f64();

    // 1. Underflowed softmax logit (-1000.0) paired with extreme jump (-1000.0) across f64/Dual/TapeVar.
    let m_f64 = SpikeHikeModel::new(
        0.15,
        0.01,
        0.04,
        vec![MeetingJump::from_softmax_logits(0.25, &[-1000.0, 0.02], &[-1000.0, 0.0]).unwrap()],
        vec![],
        None,
    )
    .unwrap();
    let df_f64 = m_f64.discount(1.0).unwrap();
    let df_fit_f64 = m_f64.discount_fitted(&curve_f64, 1.0).unwrap();
    let fwd_f64 = m_f64.compounded_forward(0.5, 1.0).unwrap();
    let fut_f64 = m_f64.sofr_futures_rate(0.5, 1.0).unwrap();
    assert!((df_f64 - 0.94649927).abs() < 1e-6, "got {df_f64}");

    let curve_d = SlopedZeroCurve {
        ref_date: ref_date(),
        r0: Dual::<1>::from_value(0.042),
        slope: Dual::<1>::from_value(0.0045),
    };
    let m_d = SpikeHikeModel::new(
        Dual::from_value(0.15),
        Dual::from_value(0.01),
        Dual::from_value(0.04),
        vec![
            MeetingJump::from_softmax_logits(
                0.25,
                &[Dual::from_value(-1000.0), Dual::from_value(0.02)],
                &[Dual::from_value(-1000.0), Dual::variable(0.0, 0)],
            )
            .unwrap(),
        ],
        vec![],
        None,
    )
    .unwrap();
    assert!((m_d.discount(1.0).unwrap().val() - df_f64).abs() < 1e-14);
    assert!((m_d.discount_fitted(&curve_d, 1.0).unwrap().val() - df_fit_f64).abs() < 1e-14);
    assert!((m_d.compounded_forward(0.5, 1.0).unwrap().val() - fwd_f64).abs() < 1e-13);
    assert!((m_d.sofr_futures_rate(0.5, 1.0).unwrap().val() - fut_f64).abs() < 1e-13);

    {
        let _guard = TapeScope::guard();
        let curve_t = SlopedZeroCurve {
            ref_date: ref_date(),
            r0: ql_ad::TapeVar::from_f64(0.042),
            slope: ql_ad::TapeVar::from_f64(0.0045),
        };
        let z1 = TapeScope::with_active(|t| t.input(0.0));
        let m_t = SpikeHikeModel::new(
            ql_ad::TapeVar::from_f64(0.15),
            ql_ad::TapeVar::from_f64(0.01),
            ql_ad::TapeVar::from_f64(0.04),
            vec![
                MeetingJump::from_softmax_logits(
                    0.25,
                    &[
                        ql_ad::TapeVar::from_f64(-1000.0),
                        ql_ad::TapeVar::from_f64(0.02),
                    ],
                    &[ql_ad::TapeVar::from_f64(-1000.0), z1],
                )
                .unwrap(),
            ],
            vec![],
            None,
        )
        .unwrap();
        let df_t = m_t.discount(1.0).unwrap();
        let df_fit_t = m_t.discount_fitted(&curve_t, 1.0).unwrap();
        let fwd_t = m_t.compounded_forward(0.5, 1.0).unwrap();
        let fut_t = m_t.sofr_futures_rate(0.5, 1.0).unwrap();
        assert!((df_t.val() - df_f64).abs() < 1e-14);
        assert!((df_fit_t.val() - df_fit_f64).abs() < 1e-14);
        assert!((fwd_t.val() - fwd_f64).abs() < 1e-13);
        assert!((fut_t.val() - fut_f64).abs() < 1e-13);
        assert_eq!(TapeScope::gradient_from(df_t).gradient(z1), 0.0);
    }

    // 2. MarkovMeetingChain with zero-probability regime [0.0, 1.0] and -2000.0 inactive outcome,
    // plus 2-step zero-probability transition into an inactive regime, across f64/Dual/TapeVar.
    let ref_det = SpikeHikeModel::new(
        0.15,
        0.01,
        0.04,
        vec![MeetingJump::deterministic(0.25, 0.01).unwrap()],
        vec![],
        None,
    )
    .unwrap();
    let ref_df = ref_det.discount(1.0).unwrap();
    let ref_fwd = ref_det.compounded_forward(0.5, 1.0).unwrap();
    let ref_cap = ref_det
        .price_compounded_caplet_fitted(&curve_f64, 0.25, 0.75, 0.045, 100.0, true)
        .unwrap();

    let mk_chain_f64 = MarkovMeetingChain {
        initial_regime_probs: [0.0, 1.0],
        steps: vec![MarkovMeetingStep {
            time: 0.25,
            regime_outcomes: [vec![(1.0, -2000.0)], vec![(1.0, 0.01)]],
            transition: [[1.0, 0.0], [0.0, 1.0]],
        }],
    };
    let mk_f64 = SpikeHikeModel::hull_white(0.15, 0.01, 0.04)
        .unwrap()
        .with_markov_meetings(mk_chain_f64)
        .unwrap();
    assert!((mk_f64.discount(1.0).unwrap() - ref_df).abs() < 1e-14);
    assert!(
        (mk_f64.discount_fitted(&curve_f64, 1.0).unwrap() - curve_f64.discount_factor(1.0)).abs()
            < 1e-14
    );
    assert!((mk_f64.compounded_forward(0.5, 1.0).unwrap() - ref_fwd).abs() < 1e-13);
    assert!(
        (mk_f64
            .price_compounded_caplet_fitted(&curve_f64, 0.25, 0.75, 0.045, 100.0, true)
            .unwrap()
            - ref_cap)
            .abs()
            < 1e-12
    );
    assert!(
        (mk_f64
            .price_compounded_caplet_fourier_fitted(&curve_f64, 0.25, 0.75, 0.045, 100.0, true)
            .unwrap()
            - ref_cap)
            .abs()
            < 1e-10
    );

    // 2-step Markov transition [[0.0, 1.0], [0.0, 1.0]] with active step-1 AD in Dual & TapeVar.
    let mk2_d = SpikeHikeModel::hull_white(
        Dual::<1>::from_value(0.15),
        Dual::from_value(0.01),
        Dual::from_value(0.04),
    )
    .unwrap()
    .with_markov_meetings(MarkovMeetingChain {
        initial_regime_probs: [Dual::from_value(0.5), Dual::from_value(0.5)],
        steps: vec![
            MarkovMeetingStep {
                time: 0.20,
                regime_outcomes: [
                    vec![(Dual::from_value(1.0), Dual::variable(0.005, 0))],
                    vec![(Dual::from_value(1.0), Dual::variable(0.005, 0))],
                ],
                transition: [
                    [Dual::from_value(1.0), Dual::from_value(0.0)],
                    [Dual::from_value(0.0), Dual::from_value(1.0)],
                ],
            },
            MarkovMeetingStep {
                time: 0.45,
                regime_outcomes: [
                    vec![(Dual::from_value(1.0), Dual::from_value(-2000.0))],
                    vec![(Dual::from_value(1.0), Dual::from_value(0.01))],
                ],
                transition: [
                    [Dual::from_value(0.0), Dual::from_value(1.0)],
                    [Dual::from_value(0.0), Dual::from_value(1.0)],
                ],
            },
        ],
    })
    .unwrap();
    let df_mk2_d = mk2_d.discount(1.0).unwrap();
    let cap_mk2_d = mk2_d
        .price_compounded_caplet_fitted(
            &curve_d,
            0.25,
            0.75,
            Dual::from_value(0.045),
            Dual::from_value(100.0),
            true,
        )
        .unwrap();
    assert!(df_mk2_d.all_lanes_finite() && cap_mk2_d.all_lanes_finite());

    let _guard = TapeScope::guard();
    let curve_t = SlopedZeroCurve {
        ref_date: ref_date(),
        r0: ql_ad::TapeVar::from_f64(0.042),
        slope: ql_ad::TapeVar::from_f64(0.0045),
    };
    let h1_t = TapeScope::with_active(|t| t.input(0.005));
    let mk2_t = SpikeHikeModel::hull_white(
        ql_ad::TapeVar::from_f64(0.15),
        ql_ad::TapeVar::from_f64(0.01),
        ql_ad::TapeVar::from_f64(0.04),
    )
    .unwrap()
    .with_markov_meetings(MarkovMeetingChain {
        initial_regime_probs: [ql_ad::TapeVar::from_f64(0.5), ql_ad::TapeVar::from_f64(0.5)],
        steps: vec![
            MarkovMeetingStep {
                time: 0.20,
                regime_outcomes: [
                    vec![(ql_ad::TapeVar::from_f64(1.0), h1_t)],
                    vec![(ql_ad::TapeVar::from_f64(1.0), h1_t)],
                ],
                transition: [
                    [ql_ad::TapeVar::from_f64(1.0), ql_ad::TapeVar::from_f64(0.0)],
                    [ql_ad::TapeVar::from_f64(0.0), ql_ad::TapeVar::from_f64(1.0)],
                ],
            },
            MarkovMeetingStep {
                time: 0.45,
                regime_outcomes: [
                    vec![(
                        ql_ad::TapeVar::from_f64(1.0),
                        ql_ad::TapeVar::from_f64(-2000.0),
                    )],
                    vec![(
                        ql_ad::TapeVar::from_f64(1.0),
                        ql_ad::TapeVar::from_f64(0.01),
                    )],
                ],
                transition: [
                    [ql_ad::TapeVar::from_f64(0.0), ql_ad::TapeVar::from_f64(1.0)],
                    [ql_ad::TapeVar::from_f64(0.0), ql_ad::TapeVar::from_f64(1.0)],
                ],
            },
        ],
    })
    .unwrap();
    let df_mk2_t = mk2_t.discount(1.0).unwrap();
    assert!((df_mk2_t.val() - df_mk2_d.val()).abs() < 1e-14);
    assert!((TapeScope::gradient_from(df_mk2_t).gradient(h1_t) - df_mk2_d.d[0]).abs() < 1e-12);
    let cap_mk2_t = mk2_t
        .price_compounded_caplet_fitted(
            &curve_t,
            0.25,
            0.75,
            ql_ad::TapeVar::from_f64(0.045),
            ql_ad::TapeVar::from_f64(100.0),
            true,
        )
        .unwrap();
    assert!((cap_mk2_t.val() - cap_mk2_d.val()).abs() < 1e-12);
    assert!((TapeScope::gradient_from(cap_mk2_t).gradient(h1_t) - cap_mk2_d.d[0]).abs() < 1e-10);
}

#[test]
fn zero_vol_poisson_intensity_zero_dual2_atom_extraction_and_gamma() {
    let curve_f64 = sample_curve_f64();
    let notional = 1_000_000.0;
    let strike = 0.042;
    let eval_f64 = |lam: f64, k: f64| -> f64 {
        let m = SpikeHikeModel::new(
            0.15,
            0.0,
            0.04,
            vec![MeetingJump::new(0.40, vec![(0.5, -0.005), (0.5, 0.005)]).unwrap()],
            vec![],
            Some(PoissonSpike::exponential(lam, 30.0, 0.01).unwrap()),
        )
        .unwrap();
        m.price_compounded_caplet_fitted(&curve_f64, 0.25, 0.75, k, notional, true)
            .unwrap()
    };

    let pv0 = eval_f64(0.0, strike);
    let h_lam = 1e-6;
    let fd_lam = (eval_f64(h_lam, strike) - pv0) / h_lam;
    let h_k = 1e-6;
    let fd_k = (eval_f64(0.0, strike + h_k) - eval_f64(0.0, strike - h_k)) / (2.0 * h_k);

    let curve_d2 = SlopedZeroCurve {
        ref_date: ref_date(),
        r0: Dual2::<2>::from_value(0.042),
        slope: Dual2::<2>::from_value(0.0045),
    };
    let lam_var = Dual2::<2>::variable(0.0, 0);
    let k_var = Dual2::<2>::variable(strike, 1);
    let mdl_d2 = SpikeHikeModel::new(
        Dual2::from_value(0.15),
        Dual2::from_value(0.0),
        Dual2::from_value(0.04),
        vec![
            MeetingJump::new(
                0.40,
                vec![
                    (Dual2::from_value(0.5), Dual2::from_value(-0.005)),
                    (Dual2::from_value(0.5), Dual2::from_value(0.005)),
                ],
            )
            .unwrap(),
        ],
        vec![],
        Some(
            PoissonSpike::exponential(lam_var, Dual2::from_value(30.0), Dual2::from_value(0.01))
                .unwrap(),
        ),
    )
    .unwrap();
    let pv_d2 = mdl_d2
        .price_compounded_caplet_fitted(
            &curve_d2,
            0.25,
            0.75,
            k_var,
            Dual2::from_value(notional),
            true,
        )
        .unwrap();

    assert!(
        (pv_d2.val - pv0).abs() < 1e-11,
        "Dual2.val()={} vs f64={pv0}",
        pv_d2.val
    );
    assert!(
        (pv_d2.d1[0] - fd_lam).abs() < 5e-4 * fd_lam.abs(),
        "d(PV)/d(lam)={} vs forward FD={fd_lam}",
        pv_d2.d1[0]
    );
    assert!(
        (pv_d2.d1[1] - fd_k).abs() < 1e-6 * fd_k.abs(),
        "d(PV)/dK={} vs central FD={fd_k}",
        pv_d2.d1[1]
    );
    assert_eq!(
        pv_d2.d2[1][1], 0.0,
        "expected exact zero strike gamma at sigma=0, lam=0, got {}",
        pv_d2.d2[1][1]
    );

    // TapeVar gradient wrt intensity at 0.0 matches Dual2 & forward FD.
    let _guard = TapeScope::guard();
    let curve_t = SlopedZeroCurve {
        ref_date: ref_date(),
        r0: ql_ad::TapeVar::from_f64(0.042),
        slope: ql_ad::TapeVar::from_f64(0.0045),
    };
    let lam_t = TapeScope::with_active(|t| t.input(0.0));
    let mdl_t = SpikeHikeModel::new(
        ql_ad::TapeVar::from_f64(0.15),
        ql_ad::TapeVar::from_f64(0.0),
        ql_ad::TapeVar::from_f64(0.04),
        vec![
            MeetingJump::new(
                0.40,
                vec![
                    (
                        ql_ad::TapeVar::from_f64(0.5),
                        ql_ad::TapeVar::from_f64(-0.005),
                    ),
                    (
                        ql_ad::TapeVar::from_f64(0.5),
                        ql_ad::TapeVar::from_f64(0.005),
                    ),
                ],
            )
            .unwrap(),
        ],
        vec![],
        Some(
            PoissonSpike::exponential(
                lam_t,
                ql_ad::TapeVar::from_f64(30.0),
                ql_ad::TapeVar::from_f64(0.01),
            )
            .unwrap(),
        ),
    )
    .unwrap();
    let pv_t = mdl_t
        .price_compounded_caplet_fitted(
            &curve_t,
            0.25,
            0.75,
            ql_ad::TapeVar::from_f64(strike),
            ql_ad::TapeVar::from_f64(notional),
            true,
        )
        .unwrap();
    assert!((pv_t.val() - pv0).abs() < 1e-11);
    let g_lam = TapeScope::gradient_from(pv_t).gradient(lam_t);
    assert!(
        (g_lam - pv_d2.d1[0]).abs() < 1e-10 * pv_d2.d1[0].abs(),
        "TapeVar d(PV)/d(lam)={g_lam} vs Dual2={}",
        pv_d2.d1[0]
    );

    // Pure zero-vol Poisson without meetings at lam = Dual2::variable(0.0, 0).
    let eval_no_mtg = |lam: f64| -> f64 {
        SpikeHikeModel::new(
            0.15,
            0.0,
            0.04,
            vec![],
            vec![],
            Some(PoissonSpike::exponential(lam, 30.0, 0.01).unwrap()),
        )
        .unwrap()
        .price_compounded_caplet_fitted(&curve_f64, 0.25, 0.75, 0.046, notional, true)
        .unwrap()
    };
    let fd_no_mtg = (eval_no_mtg(h_lam) - eval_no_mtg(0.0)) / h_lam;
    let pv_no_mtg_d2 = SpikeHikeModel::new(
        Dual2::from_value(0.15),
        Dual2::from_value(0.0),
        Dual2::from_value(0.04),
        vec![],
        vec![],
        Some(
            PoissonSpike::exponential(lam_var, Dual2::from_value(30.0), Dual2::from_value(0.01))
                .unwrap(),
        ),
    )
    .unwrap()
    .price_compounded_caplet_fitted(
        &curve_d2,
        0.25,
        0.75,
        Dual2::variable(0.046, 1),
        Dual2::from_value(notional),
        true,
    )
    .unwrap();
    assert!((pv_no_mtg_d2.val - eval_no_mtg(0.0)).abs() < 1e-12);
    assert!(
        (pv_no_mtg_d2.d1[0] - fd_no_mtg).abs() < 1e-3 * (1.0 + fd_no_mtg.abs()),
        "no-meeting d(PV)/d(lam)={} vs FD={fd_no_mtg}",
        pv_no_mtg_d2.d1[0]
    );
    assert_eq!(pv_no_mtg_d2.d2[1][1], 0.0);
}

#[test]
fn spike_hike_pure_gaussian_limit_keeps_the_small_futures_bias_and_option_premium() {
    type D = Dual<1>;
    let c = D::from_value;
    let curve = FlatForwardCurve::new(Date::EPOCH, c(0.));
    let span = 0.25_f64;
    let unit = (span.powi(3) / 3.).sqrt() / std::f64::consts::TAU.sqrt();
    for sigma in [0., 1e-16, 1e-10] {
        let s = Dual::variable(sigma, 0);
        let m = SpikeHikeModel::hull_white(c(0.), s, c(0.)).unwrap();
        let fitted = m.fitted(&curve);
        let bias = sigma * sigma * span * span / 3.;
        for r in [
            fitted.sofr_futures_rate(0., span).unwrap(),
            fitted.sofr_futures_convexity(0., span).unwrap(),
            m.sofr_futures_convexity(0., span).unwrap(),
        ] {
            assert!((r.val - bias).abs() <= bias * 1e-14);
            assert!((r.d[0] - 2. * sigma * span * span / 3.).abs() <= sigma * 1e-14);
        }
        let forward = m.compounded_forward(0., span).unwrap();
        assert!((forward.val + 0.5 * bias).abs() <= bias * 1e-14);
        let unshifted = m.sofr_futures_rate(0., span).unwrap();
        assert!((unshifted.val - 0.5 * bias).abs() <= bias * 1e-14);
        for cap in [true, false] {
            let exact = fitted
                .price_compounded_caplet(0., span, c(0.), c(1.), cap)
                .unwrap();
            let fourier = m
                .price_compounded_caplet_fourier_fitted(&curve, 0., span, c(0.), c(1.), cap)
                .unwrap();
            for pv in [exact, fourier] {
                assert!((pv.val - unit * sigma).abs() <= unit * sigma * 1e-14);
                assert!((pv.d[0] - unit).abs() < 2e-15);
            }
        }
    }
}

#[test]
fn the_next_meeting_does_not_change_gaussian_vega_or_futures_convexity() {
    type D = Dual<1>;
    let c = D::from_value;
    let curve = FlatForwardCurve::new(Date::EPOCH, c(0.));
    let unit = (1. / (3. * std::f64::consts::TAU)).sqrt();
    for sigma in [0., 1e-16, 1e-12] {
        let s = D::variable(sigma, 0);
        for meeting in [
            MeetingJump::new(1.25, vec![(c(0.5), c(0.)), (c(0.5), c(0.0025))]).unwrap(),
            MeetingJump::deterministic(0.5, c(0.0025)).unwrap(),
        ] {
            let model = SpikeHikeModel::new(c(0.), s, c(0.), vec![meeting], vec![], None).unwrap();
            let fit = model.fitted(&curve);
            for price in [
                fit.price_compounded_caplet(0., 1., c(0.), c(1.), true)
                    .unwrap(),
                model
                    .price_compounded_caplet_fourier_fitted(&curve, 0., 1., c(0.), c(1.), false)
                    .unwrap(),
            ] {
                assert!((price.d[0] - unit).abs() < 2e-15, "{price:?}");
                assert!((price.val - unit * sigma).abs() <= sigma * 2e-15);
            }
            for b in [
                fit.sofr_futures_rate(0., 1.).unwrap(),
                fit.sofr_futures_convexity(0., 1.).unwrap(),
            ] {
                assert!((b.val - sigma * sigma / 3.).abs() <= sigma * sigma * 1e-14);
                assert!((b.d[0] - 2. * sigma / 3.).abs() <= sigma * 1e-14);
            }
        }
    }
}

#[test]
fn deterministic_fitted_carry_survives_rounded_discount_levels_and_gross_strikes() {
    let model = SpikeHikeModel::hull_white(0., 0., 0.).unwrap();
    let n = 1e18;
    for rate in [-1e-18, 1e-18] {
        let curve = FlatForwardCurve::new(Date::EPOCH, rate);
        let fit = model.fitted(&curve);
        let strike = rate * 0.25;
        let query = SpikeHikeMcQuery {
            t0: 0.,
            t1: 1.,
            strikes: vec![strike],
            notional: n,
            cf_u_values: vec![],
        };
        let mc = simulate_spike_hike_mc_fitted(
            &model,
            &curve,
            &query,
            &SpikeHikeMcConfig {
                num_paths: 2,
                ..Default::default()
            },
        )
        .unwrap();
        for r in [
            fit.integrated_drift_phi(1.).unwrap(),
            fit.compounded_forward(0., 1.).unwrap(),
            fit.sofr_futures_rate(0., 1.).unwrap(),
            mc.sofr_futures_rate.mean,
        ] {
            assert!((r / rate - 1.).abs() < 1e-14, "{r}");
        }
        let cap = fit
            .price_compounded_caplet(0., 1., strike, n, true)
            .unwrap();
        let floor = fit
            .price_compounded_caplet(0., 1., strike, n, false)
            .unwrap();
        assert!(((cap - floor) - n * (rate - strike)).abs() < 1e-14);
        assert_eq!(mc.caplet_prices[0].mean, cap);
        assert_eq!(mc.floorlet_prices[0].mean, floor);
    }
}

#[test]
fn zero_width_meeting_atoms_keep_the_intrinsic_branch_at_a_strike_tie() {
    let c = Dual::<2>::from_value;
    let k = Dual::variable(0., 0);
    let price = |meetings, cap| {
        SpikeHikeModel::new(c(0.), Dual::variable(0., 1), c(0.), meetings, vec![], None)
            .unwrap()
            .price_compounded_caplet(0., 1., k, c(1.), cap)
            .unwrap()
            .d
    };
    for cap in [true, false] {
        let sign = if cap { -1. } else { 1. };
        // The fixed-ATM pure Gaussian convention keeps strike risk at zero.
        assert_eq!(price(vec![], cap)[0], 0.);
        let fixed = MeetingJump::deterministic(0.5, c(0.)).unwrap();
        assert_eq!(price(vec![fixed], cap)[0], sign);
        let binary = MeetingJump::new(0.5, vec![(c(0.5), c(0.)), (c(0.5), c(0.005))]).unwrap();
        let other = if cap { (-0.0025_f64).exp() } else { 0. };
        let [strike, vega] = price(vec![binary], cap);
        assert!((strike - sign * 0.5 * (1. + other)).abs() < 1e-14);
        // Only the zero-jump atom contributes right vega at zero diffusion.
        let expected = 0.5 / (3. * std::f64::consts::TAU).sqrt();
        assert!((vega - expected).abs() < 1e-14, "{vega} vs {expected}");
    }
}

#[test]
fn small_symmetric_meeting_retains_the_two_atoms_and_second_moment() {
    let c = Dual::<1>::from_value;
    let curve = FlatForwardCurve::new(Date::EPOCH, c(0.));
    for size in [1e-14, 0.0025] {
        let shift = Dual::variable(size, 0);
        let outcomes = vec![(c(0.5), -shift), (c(0.5), shift)];
        for (meetings, spikes) in [
            (
                vec![MeetingJump::new(0.5, outcomes.clone()).unwrap()],
                vec![],
            ),
            (
                vec![],
                vec![ScheduledSpike::discrete(0.5, 0.5, outcomes).unwrap()],
            ),
        ] {
            let model = SpikeHikeModel::new(c(0.), c(0.), c(0.), meetings, spikes, None).unwrap();
            let fit = model.fitted(&curve);
            // Equal masses at ±u. Fitting the unit discount adds log(cosh u).
            let u = 0.5 * size;
            for cap in [true, false] {
                let pv = fit
                    .price_compounded_caplet(0., 1., c(0.), c(1.), cap)
                    .unwrap();
                assert!((pv.val / (0.5 * u.tanh()) - 1.).abs() < 1e-10, "{pv:?}");
                assert!((pv.d[0] - 0.25 / u.cosh().powi(2)).abs() < 1e-11);
            }
            let f = fit.sofr_futures_rate(0., 1.).unwrap();
            assert!((f.val / u.sinh().powi(2) - 1.).abs() < 1e-9, "{f:?}");
            assert!((f.d[0] / (u.sinh() * u.cosh()) - 1.).abs() < 1e-9);
            let sloped = FlatForwardCurve::new(Date::EPOCH, c(0.02));
            let bias = model
                .sofr_futures_convexity_fitted(&sloped, 0., 1.)
                .unwrap();
            assert!((bias.val / (0.02_f64.exp() * u.sinh().powi(2)) - 1.).abs() < 1e-9);
        }
    }
}

#[test]
fn gaussian_spike_adds_variance_even_when_the_ou_width_is_zero() {
    let c = Dual::<1>::from_value;
    let curve = FlatForwardCurve::new(Date::EPOCH, c(0.));
    let sigma = 1e-16;
    let spike = ScheduledSpike::gaussian(0.5, 0.5, c(0.01), Dual::variable(sigma, 0)).unwrap();
    let model = SpikeHikeModel::new(c(0.), c(0.), c(0.), vec![], vec![spike], None).unwrap();
    let fit = model.fitted(&curve);
    let price = fit
        .price_compounded_caplet(0., 1., c(0.), c(1.), true)
        .unwrap();
    let unit = 0.5 / std::f64::consts::TAU.sqrt();
    assert!((price.val / sigma - unit).abs() < 2e-15);
    assert!((price.d[0] - unit).abs() < 2e-15);
    let bias = fit.sofr_futures_convexity(0., 1.).unwrap();
    assert!((bias.val / (sigma * sigma) - 0.25).abs() < 1e-14);
    assert!((bias.d[0] / sigma - 0.5).abs() < 1e-14);
}

#[test]
fn annualized_growth_and_futures_survive_overflowing_gross_factors() {
    // At kappa = zero the one-year OU integral has variance sigma²/3.
    // The correction exp(variance) overflows while the rate remains finite.
    let sigma = 55_f64;
    let m = SpikeHikeModel::hull_white(0., sigma, 0.).unwrap();
    let expected = (sigma * sigma / 6.).exp_m1();
    for x in [
        m.sofr_futures_rate(0., 1.).unwrap(),
        m.sofr_futures_convexity(0., 1.).unwrap(),
    ] {
        assert!((x / expected - 1.).abs() < 2e-13);
    }
    let curve = FlatForwardCurve::new(Date::EPOCH, 0.71);
    let z = SpikeHikeModel::hull_white(0., 0., 0.).unwrap();
    let fit = z.fitted(&curve);
    let rate = (710_f64 - 1000_f64.ln()).exp();
    for x in [
        fit.compounded_forward(0., 1000.).unwrap(),
        fit.sofr_futures_rate(0., 1000.).unwrap(),
    ] {
        assert!((x / rate - 1.).abs() < 2e-13);
    }
    assert_eq!(fit.sofr_futures_convexity(0., 1000.).unwrap(), 0.);
}

#[test]
fn successful_sigma_fits_only_record_the_final_curve_risk() {
    use ql_ad::TapeVar;
    let m = SpikeHikeModel::hull_white(0.1, 0.01, 0.).unwrap();
    let market = FlatForwardCurve::new(Date::EPOCH, 0.02);
    let premiums = [0.018, 0.024].map(|k| {
        m.price_compounded_caplet_fitted(&market, 0.25, 1., k, 1., true)
            .unwrap()
    });
    let fit = |start| {
        let scope = TapeScope::guard();
        let r = TapeScope::with_active(|t| t.input(0.02));
        let c = TapeVar::from_f64;
        let model = SpikeHikeModel::hull_white(c(0.1), c(start), c(0.)).unwrap();
        let curve = FlatForwardCurve::new(Date::EPOCH, r);
        let quotes = [0, 1].map(|i| CapletCalibrationQuote {
            t0: 0.25,
            t1: 1.,
            strike: c([0.018, 0.024][i]),
            notional: c(1.),
            is_cap: true,
            market_price: c(premiums[i]),
            weight: 1.,
        });
        let result =
            calibrate_sigma_to_caplets(&model, &curve, &quotes, &Default::default()).unwrap();
        let tape = scope.stop().unwrap();
        let delta = tape.gradient_from(result.sigma).gradient(r);
        assert!((result.sigma.val() - 0.01).abs() < 1e-12);
        (result.iterations, tape.len(), delta)
    };
    let (a, na, da) = fit(0.01);
    let (b, nb, db) = fit(0.02);
    assert!(a < b);
    assert_eq!(na, nb);
    assert!(da.abs() > 1. && (da - db).abs() < 1e-9);
}

#[test]
fn sigma_fit_preserves_price_ift_under_extreme_common_weight_scaling() {
    type D = Dual2<1>;
    let c = D::from_value;
    let curve = FlatForwardCurve::new(Date::EPOCH, c(0.));
    let model = SpikeHikeModel::hull_white(c(0.), c(0.03), c(0.)).unwrap();
    let sigma = 0.01;
    let scale = 1. / 3_f64.sqrt();
    let atm = ql_math::erf(sigma * scale / (2. * std::f64::consts::SQRT_2));
    let vega = scale * (0.5 * sigma * scale).norm_pdf();
    let noise = 1e-5;
    let quote = |market_price, weight| CapletCalibrationQuote {
        t0: 0.,
        t1: 1.,
        strike: c(0.),
        notional: c(1.),
        is_cap: true,
        market_price,
        weight,
    };
    let fit = |quotes: &[CapletCalibrationQuote<D>]| {
        calibrate_sigma_to_caplets(&model, &curve, quotes, &SigmaCalibrationConfig::default())
    };
    for w in [1., 1e-190, 1e170] {
        let q = [
            quote(D::variable(atm + noise, 0), w),
            quote(c(atm - noise), w),
        ];
        let r = fit(&q).unwrap();
        let delta = 0.5 / vega;
        assert!((r.sigma.val - sigma).abs() < 2e-12);
        assert!((r.sigma.d1[0] - delta).abs() < 2e-10);
        assert!((r.sigma.d2[0][0] - sigma * scale * scale * 0.25 * delta * delta).abs() < 2e-10);
        assert!((r.residuals[0].val / w + noise).abs() < 1e-12);
        assert!((r.rmse.val - noise).abs() < 1e-12);
    }
    assert!(matches!(
        fit(&[quote(c(-atm), 1.), quote(c(3. * atm), 1.)]),
        Err(SpikeHikeError::CalibrationFailed(_))
    ));
}

#[test]
fn ho_lee_caplet_fit_recovers_the_inverse_price_third_derivative() {
    type J = ql_ad::Jet1<Dual2<1>>;
    let c = J::from_f64;
    let curve = FlatForwardCurve::new(Date::EPOCH, c(0.));
    let model = SpikeHikeModel::hull_white(c(0.), c(0.03), c(0.)).unwrap();
    // One year, zero curve, ATM. P(σ) = 2Φ(σ / (2√3)) − 1.
    let sigma = 0.01;
    let scale = 1. / 3_f64.sqrt();
    let price = ql_math::erf(sigma * scale / (2. * std::f64::consts::SQRT_2));
    let vega = scale * (0.5 * sigma * scale).norm_pdf();
    let quote = |market_price| CapletCalibrationQuote {
        t0: 0.,
        t1: 1.,
        strike: c(0.),
        notional: c(1.),
        is_cap: true,
        market_price,
        weight: 1.,
    };
    for n in 1..=2 {
        let noise = if n == 1 { 0. } else { 1e-5 };
        let quotes = [
            quote(J::variable(Dual2::variable(price + noise, 0))),
            quote(c(price - noise)),
        ];
        let r =
            calibrate_sigma_to_caplets(&model, &curve, &quotes[..n], &Default::default()).unwrap();
        if n == 1 {
            assert!(r.iterations > 1 && r.iterations <= SigmaCalibrationConfig::default().max_iter);
        }
        let delta = 1. / (vega * n as f64);
        let expected = (1. / 12. + sigma * sigma / 72.) * delta.powi(3);
        assert!((r.sigma.val() - sigma).abs() < 1e-12);
        assert!(
            (r.sigma.dv.d2[0][0] - expected).abs() < 2e-9,
            "{:?} vs {expected}",
            r.sigma
        );
    }
}

#[test]
fn cirpp_zero_diffusion_matches_the_curve_for_small_carry_and_remote_discounts() {
    use ql_rates::rfr::{CirppSofrFuturesSpec, price_cirpp_sofr_futures};
    type J = Dual2<2>;
    for carry in [1e-18_f64, -1e-18, 1.1] {
        let curve = FlatForwardCurve::new(ref_date(), J::new(carry, 0));
        for sigma in [J::zero(), J::new(0., 1)] {
            let v = price_cirpp_sofr_futures(
                &CirppSofrFuturesSpec {
                    start_time: 30.,
                    end_time: 30.25,
                    x0: J::from_value(0.02),
                    b_drift: J::from_value(0.005),
                    beta_mean_reversion: J::from_value(0.25),
                    sigma,
                },
                &curve,
            );
            let gross = (carry * 0.25).exp();
            assert!((v.futures_rate_1m_arithmetic.val - carry).abs() < 2e-13 * carry.abs());
            assert!(
                (v.futures_rate_3m_compounded.val - (carry * 0.25).exp_m1() * 4.).abs()
                    < 2e-13 * carry.abs()
            );
            assert_eq!(v.ois_forward_rate.val, v.futures_rate_3m_compounded.val);
            assert_eq!(v.convexity_adjustment_1m.val, 0.);
            assert_eq!(v.convexity_adjustment_3m.val, 0.);
            if sigma.has_nonzero_derivative_lanes() {
                assert_eq!(v.futures_rate_3m_compounded.d1[1], 0.);
                assert!(v.futures_rate_3m_compounded.d2[1][1] > 0.);
            }
            assert!((v.futures_rate_3m_compounded.d1[0] - gross).abs() < 2e-12);
            assert!((v.futures_rate_3m_compounded.d2[0][0] - 0.25 * gross).abs() < 2e-11);
        }
    }
}

#[test]
fn cirpp_convexity_and_its_vega_have_the_small_diffusion_limits() {
    use ql_rates::rfr::{CirppSofrFuturesSpec, price_cirpp_sofr_futures};
    type J = Dual2<1>;
    let curve = FlatForwardCurve::new(ref_date(), J::zero());
    // At stationary mean m=.02, put B(u)=(1-exp(-.25*u+))/.25.
    // X=B(T-u), Y=B(S-u). Integrate m*(X²-Y²)/2 and m*X*(X-Y)
    // over [0,T] and divide by T-S to obtain the sigma² coefficients.
    for (s, arithmetic, compounded) in [
        (0., 0.00019884629671390927, 0.00039769259342781853),
        (0.5, 0.003_379_669_329_475_111, 0.004617841051533463),
        (30., 0.159_828_476_406_397_7, 0.16472591577158473),
    ] {
        for sigma in [1e-14, 1e-8] {
            let v = price_cirpp_sofr_futures(
                &CirppSofrFuturesSpec {
                    start_time: s,
                    end_time: s + 0.25,
                    x0: J::from_value(0.02),
                    b_drift: J::from_value(0.005),
                    beta_mean_reversion: J::from_value(0.25),
                    sigma: J::new(sigma, 0),
                },
                &curve,
            );
            for (bias, c) in [
                (v.convexity_adjustment_1m, arithmetic),
                (v.convexity_adjustment_3m, compounded),
            ] {
                assert!((bias.val / (sigma * sigma) - c).abs() < 5e-13 * c);
                assert!((bias.d1[0] / sigma - 2. * c).abs() < 1e-12 * c);
                assert!((bias.d2[0][0] - 2. * c).abs() < 1e-12 * c);
            }
        }
    }
}
