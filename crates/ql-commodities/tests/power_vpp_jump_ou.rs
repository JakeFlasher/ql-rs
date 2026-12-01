use ql_commodities::*;
use ql_instruments::OptionType;

const FUEL_PRICES_168: [f64; 168] = [
    20.74, 21.65, 20.78, 21.58, 21.43, 20.82, 22.02, 21.52, 21.02, 21.46, 21.75, 20.69, 22.16,
    20.38, 20.82, 20.68, 20.57, 21.92, 22.04, 20.45, 20.75, 21.92, 20.53, 20.67, 20.88, 21.02,
    20.82, 21.67, 21.82, 22.12, 20.45, 20.74, 22.39, 20.95, 21.71, 20.70, 20.94, 21.59, 22.33,
    21.13, 21.50, 21.42, 20.56, 21.23, 21.37, 21.90, 20.62, 21.17, 21.86, 22.04, 22.05, 21.00,
    20.70, 21.12, 21.26, 22.40, 21.31, 22.24, 21.96, 21.02, 21.71, 20.48, 21.36, 21.75, 21.90,
    20.44, 21.26, 22.29, 20.34, 21.79, 21.66, 21.50, 20.76, 20.27, 20.84, 20.24, 21.97, 20.52,
    20.98, 21.40, 20.39, 20.71, 20.78, 20.30, 21.56, 21.72, 20.27, 21.57, 21.82, 20.57, 21.33,
    20.51, 22.32, 21.99, 20.57, 22.11, 21.56, 22.24, 20.62, 21.70, 21.11, 21.19, 21.79, 20.46,
    22.21, 20.82, 20.52, 22.29, 20.71, 21.45, 22.40, 20.63, 20.95, 21.97, 22.20, 20.67, 21.01,
    22.25, 20.76, 21.33, 20.49, 20.33, 21.94, 20.64, 20.99, 21.09, 20.97, 22.17, 20.72, 22.06,
    20.86, 21.40, 21.75, 20.78, 21.79, 20.47, 21.19, 21.60, 20.75, 21.36, 21.61, 20.37, 21.67,
    20.28, 22.33, 21.37, 21.33, 20.87, 21.25, 22.01, 22.08, 20.81, 20.70, 21.84, 21.82, 21.68,
    21.24, 22.36, 20.83, 20.64, 21.03, 20.57, 22.34, 20.96, 21.54, 21.26, 21.43, 22.39,
];

const POWER_PRICES_168: [f64; 168] = [
    40.40, 36.71, 31.87, 25.81, 31.61, 35.00, 46.22, 60.68, 42.45, 38.01, 33.84, 29.79, 31.84,
    38.53, 49.23, 59.92, 43.85, 37.47, 34.89, 29.99, 30.85, 29.19, 29.25, 38.67, 36.90, 25.93,
    22.12, 20.19, 17.19, 19.29, 13.51, 18.14, 33.76, 30.48, 25.63, 18.01, 23.86, 32.41, 48.56,
    64.69, 38.42, 39.31, 32.73, 29.97, 31.41, 35.02, 46.85, 58.12, 39.14, 35.42, 32.61, 28.76,
    29.41, 35.83, 46.73, 61.41, 61.01, 59.43, 60.43, 66.29, 62.79, 62.66, 57.66, 51.63, 62.18,
    60.53, 61.94, 64.86, 59.57, 58.15, 53.74, 48.36, 45.64, 51.21, 51.54, 50.79, 54.50, 49.92,
    41.58, 39.81, 28.86, 37.42, 39.78, 42.36, 45.67, 36.84, 33.91, 28.75, 62.97, 63.84, 62.91,
    68.77, 64.33, 61.95, 59.12, 54.89, 63.62, 60.90, 66.57, 69.51, 64.71, 59.89, 57.28, 57.10,
    65.09, 63.82, 67.52, 70.51, 65.59, 59.36, 58.22, 54.64, 52.17, 53.02, 57.12, 53.50, 53.16,
    49.21, 52.21, 40.96, 49.01, 47.94, 49.89, 53.83, 52.96, 50.33, 51.72, 46.99, 39.06, 47.99,
    47.91, 52.35, 48.51, 47.39, 50.45, 43.66, 25.62, 35.76, 42.76, 46.51, 45.62, 46.79, 48.76,
    41.00, 52.65, 55.57, 57.67, 56.79, 55.15, 54.74, 50.31, 47.49, 53.72, 55.62, 55.89, 58.11,
    54.46, 52.92, 49.61, 44.68, 51.59, 57.44, 56.50, 55.12, 57.22, 54.61, 49.92, 45.20,
];

fn ql_kluge_test_process() -> ExtOuWithJumpsParams {
    ExtOuWithJumpsParams::new(3.0, 0.0, 1.0, 2.0, 3.0, 5.0, 1.0, 2.0)
}

fn ql_kluge_vpp_model() -> KlugeExtOuParams {
    let power = ExtOuWithJumpsParams::new(0.0, 0.0, 7.0, 1.4, 0.0, 200.0, 4.0, 5.0);
    let gas = ExtendedOuParams::new(0.0, 4.45, 1.3_f64.sqrt(), 0.0);
    KlugeExtOuParams::new(power, gas, 0.7)
}

#[test]
fn ext_ou_with_jumps_analytical_forward_moments_chf_and_mc_agreement() {
    let proc = ExtOuWithJumpsParams::new(0.25, 0.15, 3.5, 0.85, 0.0, 6.0, 3.0, 4.5);
    let maturity = 0.75;
    let shape_f = 3.4;

    let fwd = proc.forward_price(maturity, shape_f).unwrap();
    let cal_shape = proc.calibrate_shape(maturity, fwd).unwrap();
    assert!(
        (cal_shape - shape_f).abs() < 1e-13,
        "calibrate_shape roundtrip error: {} vs {}",
        cal_shape,
        shape_f
    );

    // Explicit closed-form check against Kluge (2006) formula
    let exp_x = (-proc.alpha * maturity).exp() * proc.x0;
    let exp_y = (-proc.beta * maturity).exp() * proc.y0;
    let var_x =
        proc.sigma * proc.sigma / (2.0 * proc.alpha) * (1.0 - (-2.0 * proc.alpha * maturity).exp());
    let spike_factor = ((proc.eta - (-proc.beta * maturity).exp()) / (proc.eta - 1.0))
        .powf(proc.jump_intensity / proc.beta);
    let expected_fwd = (shape_f + exp_x + exp_y + 0.5 * var_x).exp() * spike_factor;
    assert!((fwd - expected_fwd).abs() < 1e-12);

    // Exact transition Monte Carlo expectation vs analytical forward F(0, T)
    let n_paths = 120_000;
    let draws = proc
        .simulate_terminal(maturity, shape_f, n_paths, 20261201)
        .unwrap();
    let mean_spot: f64 = draws.iter().map(|d| d[2]).sum::<f64>() / (n_paths as f64);
    let var_spot: f64 = draws
        .iter()
        .map(|d| {
            let diff = d[2] - mean_spot;
            diff * diff
        })
        .sum::<f64>()
        / ((n_paths - 1) as f64);
    let se_spot = (var_spot / (n_paths as f64)).sqrt();
    assert!(
        (mean_spot - fwd).abs() < 3.0 * se_spot,
        "MC mean spot {mean_spot} outside 3*SE ({se_spot}) of exact forward {fwd}"
    );

    // Multi-step exact path invariance: 12 monthly steps match analytical moments & forward
    let monthly_times: Vec<f64> = (1..=12).map(|m| maturity * (m as f64) / 12.0).collect();
    let shapes = vec![shape_f; 12];
    let n_multi = 40_000;
    let mut sum_multi = 0.0;
    let mut sum_sq_multi = 0.0;
    let mut sum_log = 0.0;
    let mut sum_log_sq = 0.0;
    for p in 0..n_multi {
        let path = proc
            .simulate_path(&monthly_times, Some(&shapes), 9000 + p as u64)
            .unwrap();
        let st = path.last().unwrap()[2];
        let ln_s = st.ln();
        sum_multi += st;
        sum_sq_multi += st * st;
        sum_log += ln_s;
        sum_log_sq += ln_s * ln_s;
    }
    let mean_multi = sum_multi / (n_multi as f64);
    let se_multi =
        ((sum_sq_multi / (n_multi as f64) - mean_multi * mean_multi) / (n_multi as f64)).sqrt();
    assert!(
        (mean_multi - fwd).abs() < 3.0 * se_multi,
        "multi-step MC forward {mean_multi} vs {fwd} (SE {se_multi})"
    );

    // Log-spot moments & characteristic function consistency
    let moments = proc.log_spot_moments(maturity, shape_f).unwrap();
    let emp_log_mean = sum_log / (n_multi as f64);
    let emp_log_var = sum_log_sq / (n_multi as f64) - emp_log_mean * emp_log_mean;
    assert!((emp_log_mean - moments.mean).abs() < 5e-3);
    assert!((emp_log_var - moments.variance).abs() < 1e-2);

    // Characteristic function at omega = 0 is (1, 0), and finite-difference cumulants match
    let (re0, im0) = proc
        .characteristic_function_log_spot(0.0, maturity, shape_f)
        .unwrap();
    assert!((re0 - 1.0).abs() < 1e-15 && im0.abs() < 1e-15);

    let h = 1e-4;
    let (re_p, im_p) = proc
        .characteristic_function_log_spot(h, maturity, shape_f)
        .unwrap();
    let (re_m, im_m) = proc
        .characteristic_function_log_spot(-h, maturity, shape_f)
        .unwrap();
    // ln phi(h) = i*k1*h - 0.5*k2*h^2 - i/6*k3*h^3 + 1/24*k4*h^4 + ...
    let ln_re_p = 0.5 * (re_p * re_p + im_p * im_p).ln();
    let ln_im_p = im_p.atan2(re_p);
    let ln_re_m = 0.5 * (re_m * re_m + im_m * im_m).ln();
    let ln_im_m = im_m.atan2(re_m);
    let fd_k1 = (ln_im_p - ln_im_m) / (2.0 * h);
    let fd_k2 = -(ln_re_p + ln_re_m) / (h * h);
    assert!((fd_k1 - moments.mean).abs() < 1e-7);
    assert!((fd_k2 - moments.variance).abs() < 1e-6);

    // Verify 3rd and 4th cumulants (skewness & excess kurtosis) via larger step h3 = 2e-3
    let h3 = 2e-3;
    let eval_ln_chf = |w: f64| -> (f64, f64) {
        let (r, i) = proc
            .characteristic_function_log_spot(w, maturity, shape_f)
            .unwrap();
        (0.5 * (r * r + i * i).ln(), i.atan2(r))
    };
    let (lr1, li1) = eval_ln_chf(h3);
    let (lr2, li2) = eval_ln_chf(2.0 * h3);
    // Im(ln phi(w)) = k1*w - k3*w^3/6 + O(w^5) => 2*li1 - li2 = k3 * h3^3 + O(h3^5)
    let fd_k3 = (2.0 * li1 - li2) / (h3 * h3 * h3);
    // Re(ln phi(w)) = -k2*w^2/2 + k4*w^4/24 + O(w^6) => (lr2 - 4*lr1) = 0.5 * k4 * h3^4 + O(h3^6)
    let fd_k4 = 2.0 * (lr2 - 4.0 * lr1) / (h3 * h3 * h3 * h3);
    assert!((fd_k3 - moments.cumulants[2]).abs() < 1e-5);
    assert!((fd_k4 - moments.cumulants[3]).abs() < 1e-4);
    assert!(moments.skewness > 0.0 && moments.excess_kurtosis > 0.0);

    // Smooth alpha -> 0 and beta -> 0 limits
    let zero_reversion = ExtOuWithJumpsParams::new(0.1, 0.05, 0.0, 0.6, 0.0, 0.0, 2.0, 4.0);
    let tiny_reversion = ExtOuWithJumpsParams::new(0.1, 0.05, 1e-9, 0.6, 0.0, 1e-9, 2.0, 4.0);
    let f_zero = zero_reversion.forward_price(0.5, 3.0).unwrap();
    let f_tiny = tiny_reversion.forward_price(0.5, 3.0).unwrap();
    assert!((f_zero - f_tiny).abs() < 1e-6);

    // Invalid eta <= 1.0 rejected for forward price when jumps active
    let bad_eta = ExtOuWithJumpsParams::new(0.0, 0.0, 1.0, 0.5, 0.0, 2.0, 1.0, 0.95);
    assert!(bad_eta.forward_price(1.0, 3.0).is_err());
}

#[test]
fn kluge_ext_ou_coupled_correlation_and_forward_calibration() {
    let model = ql_kluge_vpp_model();
    let times = vec![0.25, 0.5, 1.0];
    let p_fwds = vec![48.0, 52.0, 55.0];
    let g_fwds = vec![21.0, 22.5, 24.0];
    let (p_sh, g_sh) = model.calibrate_shapes(&times, &p_fwds, &g_fwds).unwrap();
    for i in 0..times.len() {
        assert!((model.power.forward_price(times[i], p_sh[i]).unwrap() - p_fwds[i]).abs() < 1e-12);
        assert!((model.gas.forward_price(times[i], g_sh[i]).unwrap() - g_fwds[i]).abs() < 1e-12);
    }

    let n_paths = 40_000;
    let sim = model
        .simulate_paths(&[0.5], &[p_sh[1]], &[g_sh[1]], n_paths, 777)
        .unwrap();
    let mut sum_x = 0.0;
    let mut sum_u = 0.0;
    let mut sum_xu = 0.0;
    let mut sum_p = 0.0;
    let mut sum_g = 0.0;
    for j in 0..n_paths {
        let [x, _, u] = sim.factor_paths[j][0];
        let [p, g] = sim.spot_paths[j][0];
        sum_x += x;
        sum_u += u;
        sum_xu += x * u;
        sum_p += p;
        sum_g += g;
    }
    let nf = n_paths as f64;
    let emp_cov = sum_xu / nf - (sum_x / nf) * (sum_u / nf);
    let exact_cov = model.covariance_xu(0.5);
    assert!(
        (emp_cov - exact_cov).abs() < 1e-2,
        "empirical cov(X, U) {emp_cov} vs exact {exact_cov}"
    );
    assert!((sum_p / nf - p_fwds[1]).abs() < 0.5);
    assert!((sum_g / nf - g_fwds[1]).abs() < 0.25);
}

#[test]
fn geman_roncoroni_threshold_jump_sign_reversion_and_seasonality() {
    // Parameters from Geman & Roncoroni (2006) / QuantLib `test-suite/vpp.cpp`
    let gr = GemanRoncoroniParams {
        x0: 3.3,
        alpha: 3.1,
        beta: 0.05,
        gamma: -0.09,
        delta: 0.07,
        eps: -0.40,
        zeta: -0.40,
        delta_threshold: 1.6,
        k: 1.0,
        tau: 0.5,
        sig2: 10.0,
        a: -7.0,
        b: -0.3,
        theta1: 35.0,
        theta2: 9.0,
        theta3: 0.10,
        psi: 1.9,
    };
    gr.validate().unwrap();

    // 1. Seasonal shape derivative matches central finite difference
    let t = 0.37;
    let h = 1e-6;
    let num_deriv = (gr.seasonal_shape(t + h) - gr.seasonal_shape(t - h)) / (2.0 * h);
    assert!((gr.seasonal_derivative(t) - num_deriv).abs() < 1e-8);

    // 2. Seasonal jump intensity peaks at tau = 0.5 (value = theta2) and hits 0 at tau + 0.5*k = 1.0
    assert!((gr.jump_intensity(0.5) - gr.theta2).abs() < 1e-14);
    assert!(gr.jump_intensity(1.0).abs() < 1e-14);

    // 3. Threshold jump-sign reversion: upward spike below threshold, downward jump above threshold
    let dt = 1.0 / 365.0;
    let t_peak = 0.5 - 0.5 * dt; // midpoint is 0.5 where intensity = theta2 = 9.0
    let thresh = gr.threshold(0.5);
    let x_below = thresh - 0.25;
    let x_above = thresh + 0.25;
    assert_eq!(gr.jump_sign(0.5, x_below), 1.0);
    assert_eq!(gr.jump_sign(0.5, x_above), -1.0);

    // Below threshold: u_arrival = 0.999999 > exp(-9/365) triggers upward spike +J; u_arrival = 0.01 does not
    let x_no_jump = gr.evolve_step(t_peak, x_below, dt, 0.0, 0.01, 0.8).unwrap();
    let x_up_jump = gr
        .evolve_step(t_peak, x_below, dt, 0.0, 0.999_999, 0.8)
        .unwrap();
    let expected_j = gr.sample_jump_magnitude(0.8);
    assert!(expected_j > 0.0 && expected_j <= gr.psi);
    assert!(
        (x_up_jump - (x_no_jump + expected_j)).abs() < 1e-12,
        "below threshold jump must add +J: got {} vs {}",
        x_up_jump,
        x_no_jump + expected_j
    );

    // Above threshold: strictly downward mean-reverting jump x_above - J
    let x_down_jump = gr.evolve_step(t_peak, x_above, dt, 0.0, 0.01, 0.8).unwrap();
    assert!(
        (x_down_jump - (x_above - expected_j)).abs() < 1e-12,
        "above threshold must revert downward by -J: got {} vs {}",
        x_down_jump,
        x_above - expected_j
    );
    assert!(x_down_jump < x_above);

    // 4. Hourly & daily spot path simulation stays finite, positive, and mean-reverts after spikes
    let daily_times: Vec<f64> = (1..=500).map(|i| (i as f64) / 250.0).collect();
    let log_path = gr.simulate_log_path(&daily_times, 42).unwrap();
    let spot_path = gr.simulate_spot_path(&daily_times, 42).unwrap();
    assert_eq!(log_path.len(), 500);
    assert!(spot_path.iter().all(|&s| s.is_finite() && s > 0.0));
    // Verify any excursion above threshold reverts downward on the very next step
    for i in 0..log_path.len() - 1 {
        let t_mid = 0.5 * (daily_times[i] + daily_times[i + 1]);
        if log_path[i] > gr.threshold(t_mid) {
            assert!(
                log_path[i + 1] < log_path[i],
                "excursion above threshold at step {i} must jump downward"
            );
        }
    }
}

#[test]
fn vpp_intrinsic_dp_matches_quantlib_test_suite_and_enforces_state_constraints() {
    // 1. Exact QuantLib `test-suite/vpp.cpp::testVPPIntrinsicValue` 7-efficiency table
    let efficiencies = [0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.9];
    let expected_ql = [
        0.0,
        2056.04,
        11145.577778,
        26452.04,
        44512.461818,
        62000.626667,
        137591.911111,
    ];
    for (&eff, &exp_val) in efficiencies.iter().zip(&expected_ql) {
        let spec = VppSpec::from_efficiency(eff, 8.0, 40.0, 2, 2, 20.0, 100.0, 3.0);
        let res = price_vpp_intrinsic_dp(&spec, &POWER_PRICES_168, &FUEL_PRICES_168, 0.0).unwrap();
        assert!(
            (res.value - exp_val).abs() < 1e-4,
            "eff={eff}: got {} vs QuantLib {exp_val}",
            res.value
        );
        assert!((res.expected_cashflow - res.value).abs() < 1e-9);

        // Verify min-up and min-down run-length constraints on optimal dispatch schedule
        let mut idx = 0;
        let n = res.dispatch_mw.len();
        // Skip initial block since initial state may already have accumulated hours
        let first_is_on = res.dispatch_mw[0] > 0.0;
        while idx < n && (res.dispatch_mw[idx] > 0.0) == first_is_on {
            idx += 1;
        }
        while idx < n {
            let is_on = res.dispatch_mw[idx] > 0.0;
            let start = idx;
            while idx < n && (res.dispatch_mw[idx] > 0.0) == is_on {
                if is_on {
                    assert!(
                        res.dispatch_mw[idx] >= spec.p_min - 1e-12
                            && res.dispatch_mw[idx] <= spec.p_max + 1e-12
                    );
                }
                idx += 1;
            }
            let run_len = idx - start;
            if idx < n {
                // Interior block must strictly satisfy t_min_up / t_min_down
                if is_on {
                    assert!(
                        run_len >= spec.t_min_up,
                        "ON run {run_len} < {}",
                        spec.t_min_up
                    );
                } else {
                    assert!(
                        run_len >= spec.t_min_down,
                        "OFF run {run_len} < {}",
                        spec.t_min_down
                    );
                }
            }
        }
    }

    // 2. Exact C++ QuantLib `testVPPPricing` intrinsic & 1-start limit oracle (`2056.04` and `2053.28`)
    let mut spec_6_2 = VppSpec::new(2.5, 8.0, 40.0, 6, 2, 20.0, 100.0);
    spec_6_2.carbon_price = 3.0;
    let res_unlim =
        price_vpp_intrinsic_dp(&spec_6_2, &POWER_PRICES_168, &FUEL_PRICES_168, 0.0).unwrap();
    assert!((res_unlim.value - 2056.04).abs() < 1e-9);

    spec_6_2.max_starts = Some(1);
    let res_1start =
        price_vpp_intrinsic_dp(&spec_6_2, &POWER_PRICES_168, &FUEL_PRICES_168, 0.0).unwrap();
    assert!((res_1start.value - 2053.28).abs() < 1e-9);
    assert!(res_1start.n_starts_used <= 1);

    // 3. Initial operational state `(is_on, hours_in_state)` and ramp-rate constraint checks
    let mut spec_init_off = VppSpec::from_efficiency(0.9, 8.0, 40.0, 2, 2, 20.0, 100.0, 3.0);
    spec_init_off.initial_state = Some((false, 2));
    let res_off =
        price_vpp_intrinsic_dp(&spec_init_off, &POWER_PRICES_168, &FUEL_PRICES_168, 0.0).unwrap();
    let mut spec_init_on = spec_init_off.clone();
    spec_init_on.initial_state = Some((true, 2));
    let res_on =
        price_vpp_intrinsic_dp(&spec_init_on, &POWER_PRICES_168, &FUEL_PRICES_168, 0.0).unwrap();
    // Starting already ON saves hour-0 startup cost (100 + 23.74 * 20 = 574.80)
    assert!((res_on.value - res_off.value - 574.80).abs() < 1e-9);

    let mut spec_ramped = VppSpec::from_efficiency(0.5, 8.0, 40.0, 3, 2, 20.0, 100.0, 3.0);
    let res_no_ramp =
        price_vpp_intrinsic_dp(&spec_ramped, &POWER_PRICES_168, &FUEL_PRICES_168, 0.0).unwrap();
    spec_ramped.max_ramp_rate = Some(16.0);
    let res_ramp =
        price_vpp_intrinsic_dp(&spec_ramped, &POWER_PRICES_168, &FUEL_PRICES_168, 0.0).unwrap();
    assert!(res_ramp.value <= res_no_ramp.value + 1e-9);
    for w in res_ramp.dispatch_mw.windows(2) {
        if w[0] > 0.0 && w[1] > 0.0 {
            assert!((w[1] - w[0]).abs() <= 16.0 + 1e-9);
        }
    }
}

#[test]
fn vpp_kluge_stochastic_matches_quantlib_fdm_and_converges_to_intrinsic_at_zero_vol() {
    let mut spec = VppSpec::new(2.5, 8.0, 40.0, 6, 2, 20.0, 100.0);
    spec.carbon_price = 3.0;
    let model = ql_kluge_vpp_model();

    // 1. Exact C++ QuantLib `FdSimpleKlugeExtOUVPPEngine` parity (`5217.6786665039`)
    let dt_h = 1.0 / (365.0 * 24.0);
    let ql_ex_times: Vec<f64> = (0..168).map(|i| (i as f64) * dt_h).collect();
    let shape_times: Vec<f64> = (0..168).map(|i| ((i + 1) as f64) * dt_h).collect();
    let (p_sh, g_sh) = model
        .calibrate_shapes(&shape_times, &POWER_PRICES_168, &FUEL_PRICES_168)
        .unwrap();
    let ql_cfg = VppKlugeGridConfig {
        method: VppStochasticMethod::FdKlugePide {
            t_substeps_per_hour: 1,
            x_grid: 25,
            y_grid: 11,
            g_grid: 10,
            scheme: FdSchemeConfig::hundsdorfer(),
        },
        custom_exercise_times: Some(ql_ex_times),
        custom_shapes: Some((
            shape_times.iter().copied().zip(p_sh).collect(),
            shape_times.iter().copied().zip(g_sh).collect(),
        )),
    };
    let ql_res = price_vpp_kluge_stochastic(
        &spec,
        &model,
        &POWER_PRICES_168,
        &FUEL_PRICES_168,
        0.0,
        &ql_cfg,
    )
    .unwrap();
    assert!(
        (ql_res.total_value - 5217.6786665039).abs() < 0.05,
        "Kluge VPP FDM {} vs QuantLib C++ 5217.6786665039",
        ql_res.total_value
    );

    // 2. Standard stochastic valuation on shorter 48-hour slice: extrinsic >= 0 & zero-vol convergence
    let p_48 = &POWER_PRICES_168[40..88];
    let g_48 = &FUEL_PRICES_168[40..88];
    let cfg = VppKlugeGridConfig {
        method: VppStochasticMethod::FdKlugePide {
            t_substeps_per_hour: 1,
            x_grid: 21,
            y_grid: 9,
            g_grid: 9,
            scheme: FdSchemeConfig::hundsdorfer(),
        },
        custom_exercise_times: None,
        custom_shapes: None,
    };

    let mut prev_val = f64::INFINITY;
    for scale in [1.0, 0.4, 0.1, 0.0] {
        let mut scaled = model;
        scaled.power.sigma *= scale;
        scaled.power.jump_intensity *= scale;
        scaled.gas.sigma *= scale;
        let res = price_vpp_kluge_stochastic(&spec, &scaled, p_48, g_48, 0.02, &cfg).unwrap();
        assert!(
            res.total_value >= res.intrinsic_value - 1e-12 && res.extrinsic_value >= 0.0,
            "scale={scale}: total {} < intrinsic {}",
            res.total_value,
            res.intrinsic_value
        );
        assert!(
            res.total_value <= prev_val + 1e-6,
            "stochastic VPP value should decrease as volatility/spikes scale down: {} vs {}",
            res.total_value,
            prev_val
        );
        prev_val = res.total_value;
        if scale == 0.0 {
            assert!(
                (res.total_value - res.intrinsic_value).abs() < 1e-10,
                "zero-vol limit {} must match intrinsic DP {}",
                res.total_value,
                res.intrinsic_value
            );
        }
    }

    // 3. Regression Monte Carlo cross-check on 48-hour slice
    let lsmc_cfg = VppKlugeGridConfig {
        method: VppStochasticMethod::RegressionMc {
            n_calibration_paths: 600,
            n_pricing_paths: 1200,
            polynomial_order: 3,
            seed: 12345,
        },
        custom_exercise_times: None,
        custom_shapes: None,
    };
    let fd_48 = price_vpp_kluge_stochastic(&spec, &model, p_48, g_48, 0.0, &cfg).unwrap();
    let mc_48 = price_vpp_kluge_stochastic(&spec, &model, p_48, g_48, 0.0, &lsmc_cfg).unwrap();
    assert!(mc_48.total_value >= mc_48.intrinsic_value);
    assert!(
        (mc_48.total_value - fd_48.total_value).abs() / fd_48.total_value < 0.08,
        "LSMC {} vs FD {}",
        mc_48.total_value,
        fd_48.total_value
    );
}

#[test]
fn fd_ext_ou_jump_vanilla_swing_and_storage_parity_and_monotonicity() {
    let kluge = ql_kluge_test_process();
    let t_mat = 14.0 / 365.0 + 352.0 / 366.0; // ActualActual::ISDA(2011-12-18, 2012-12-18)

    // 1. Exact C++ QuantLib `FdExtOUJumpVanillaEngine` parity (European Call, European Put, American Put)
    let mut call_spec = FdExtOuJumpVanillaSpec::european(OptionType::Call, 30.0, t_mat, 0.1);
    call_spec.t_grid = 25;
    call_spec.x_grid = 200;
    call_spec.y_grid = 50;
    let call_eur = price_fd_ext_ou_jump_vanilla(&kluge, &call_spec).unwrap();
    assert!(
        (call_eur - 33.0349006769749).abs() < 1e-3,
        "vanilla call {call_eur} vs QuantLib C++ 33.0349006769749"
    );

    let mut put_spec = call_spec.clone();
    put_spec.option_type = OptionType::Put;
    let put_eur = price_fd_ext_ou_jump_vanilla(&kluge, &put_spec).unwrap();
    assert!(
        (put_eur - 9.46890019517978).abs() < 1e-3,
        "vanilla put {put_eur} vs QuantLib C++ 9.46890019517978"
    );

    let mut put_amer_spec = put_spec.clone();
    put_amer_spec.exercise = FdExerciseStyle::American {
        start_time: 0.0,
        maturity: t_mat,
    };
    let put_amer = price_fd_ext_ou_jump_vanilla(&kluge, &put_amer_spec).unwrap();
    assert!(
        (put_amer - 14.9584353619619).abs() < 2e-3,
        "american put {put_amer} vs QuantLib C++ 14.9584353619619"
    );
    assert!(put_amer > put_eur);

    // 2. Exact C++ QuantLib `FdSimpleExtOUJumpSwingEngine` parity, bounds, and monotonicity
    let swing_times = vec![
        0.0848042518152556,
        0.169503705367168,
        0.248738678044764,
        0.333438131596676,
        0.41540534471143,
        0.500104798263343,
        0.582072011378097,
        0.66677146493001,
        0.751470918481922,
        0.833438131596676,
        0.918137585148589,
        1.00010479826334,
    ];
    let berm_spec = FdExtOuJumpVanillaSpec {
        option_type: OptionType::Put,
        strike: 30.0,
        exercise: FdExerciseStyle::Bermudan {
            exercise_times: swing_times.clone(),
        },
        discount_rate: 0.1,
        shape: None,
        t_grid: 25,
        x_grid: 50,
        y_grid: 25,
        scheme: FdSchemeConfig::hundsdorfer(),
    };
    let berm_put = price_fd_ext_ou_jump_vanilla(&kluge, &berm_spec).unwrap();

    let ql_swing_refs = [
        (1usize, 14.7046449308248),
        (3usize, 41.3759776528464),
        (6usize, 74.6003241621896),
        (12usize, 114.494270750164),
    ];
    let mut prev_swing = 0.0;
    for &(max_r, exp_ql) in &ql_swing_refs {
        let sw_spec = FdExtOuJumpSwingSpec {
            option_type: OptionType::Put,
            payoff_style: SwingPayoffStyle::Forward,
            strike: 30.0,
            exercise_times: swing_times.clone(),
            min_exercises: 0,
            max_exercises: max_r,
            discount_rate: 0.1,
            shape: None,
            t_grid: 25,
            x_grid: 50,
            y_grid: 25,
            scheme: FdSchemeConfig::hundsdorfer(),
        };
        let sw_val = price_fd_ext_ou_jump_swing(&kluge, &sw_spec).unwrap();
        assert!(
            (sw_val - exp_ql).abs() < 2e-3,
            "swing(0, {max_r}) = {sw_val} vs QuantLib C++ {exp_ql}"
        );
        assert!(sw_val > prev_swing);
        assert!(sw_val <= (max_r as f64) * berm_put + 2e-2);
        prev_swing = sw_val;
    }

    // Mandatory min_exercises obligation penalty (`swing_4_6 = 31.2295377016216` in QuantLib C++)
    let sw_min_spec = FdExtOuJumpSwingSpec {
        option_type: OptionType::Put,
        payoff_style: SwingPayoffStyle::Forward,
        strike: 30.0,
        exercise_times: swing_times,
        min_exercises: 4,
        max_exercises: 6,
        discount_rate: 0.1,
        shape: None,
        t_grid: 25,
        x_grid: 50,
        y_grid: 25,
        scheme: FdSchemeConfig::hundsdorfer(),
    };
    let sw_4_6 = price_fd_ext_ou_jump_swing(&kluge, &sw_min_spec).unwrap();
    assert!(
        (sw_4_6 - 31.2295377016216).abs() < 2e-3,
        "swing(4, 6) = {sw_4_6} vs QuantLib C++ 31.2295377016216"
    );
    assert!(sw_4_6 < 74.6003241621896);

    // 3. Exact C++ QuantLib `FdSimpleExtOUStorageEngine` parity (`69.5754977999309`) & ratchets
    let mut daily_times = Vec::with_capacity(366);
    for day in 1..=366 {
        let yf = if day <= 14 {
            (day as f64) / 365.0
        } else {
            14.0 / 365.0 + ((day - 14) as f64) / 366.0
        };
        daily_times.push(yf);
    }
    let ou_stor = ExtendedOuParams::new(3.0, 1.0, 0.5, 3.0);
    let stor_spec = FdExtOuStorageSpec::vanilla_storage(daily_times, 50.0, 0.0, 1.0, 0.1);
    let stor_val = price_fd_ext_ou_storage(&ou_stor, &stor_spec).unwrap();
    assert!(
        (stor_val - 69.5754977999309).abs() < 1e-2,
        "storage {stor_val} vs QuantLib C++ 69.5754977999309"
    );

    // Ratchet & capacity monotonicity on monthly storage grid
    let m_times: Vec<f64> = (1..=12).map(|m| (m as f64) / 12.0).collect();
    let mut base_stor = FdExtOuStorageSpec::vanilla_storage(m_times, 20.0, 5.0, 4.0, 0.05);
    base_stor.inventory_grid = Some(21);
    let v_flat = price_fd_ext_ou_storage(&ou_stor, &base_stor).unwrap();

    let mut bigger_cap = base_stor.clone();
    bigger_cap.capacity = 30.0;
    bigger_cap.inventory_grid = Some(31);
    let v_bigger = price_fd_ext_ou_storage(&ou_stor, &bigger_cap).unwrap();
    assert!(v_bigger >= v_flat - 1e-6);

    // Cavern-pressure ratchet tightening reduces feasible injection at high fill & withdrawal at low fill
    let mut loose_ratchet = base_stor.clone();
    loose_ratchet.ratchets = Some(vec![
        StorageRatchetPoint {
            inventory: 0.0,
            max_injection: 4.0,
            max_withdrawal: 2.5,
        },
        StorageRatchetPoint {
            inventory: 10.0,
            max_injection: 3.5,
            max_withdrawal: 3.5,
        },
        StorageRatchetPoint {
            inventory: 20.0,
            max_injection: 2.0,
            max_withdrawal: 4.0,
        },
    ]);
    let mut tight_ratchet = base_stor.clone();
    tight_ratchet.ratchets = Some(vec![
        StorageRatchetPoint {
            inventory: 0.0,
            max_injection: 2.0,
            max_withdrawal: 1.0,
        },
        StorageRatchetPoint {
            inventory: 10.0,
            max_injection: 1.5,
            max_withdrawal: 1.5,
        },
        StorageRatchetPoint {
            inventory: 20.0,
            max_injection: 0.8,
            max_withdrawal: 2.0,
        },
    ]);
    let v_loose = price_fd_ext_ou_storage(&ou_stor, &loose_ratchet).unwrap();
    let v_tight = price_fd_ext_ou_storage(&ou_stor, &tight_ratchet).unwrap();
    assert!(
        v_tight <= v_loose + 1e-8 && v_loose <= v_flat + 1e-8,
        "ratchet monotonicity violated: tight={v_tight}, loose={v_loose}, flat={v_flat}"
    );

    // 3D jump-OU storage matches 1D OU storage at zero jump intensity and increases with positive spikes
    let jump_zero = ExtOuWithJumpsParams::new(3.0, 0.0, 1.0, 0.5, 3.0, 5.0, 0.0, 3.0);
    let jump_active = ExtOuWithJumpsParams::new(3.0, 0.0, 1.0, 0.5, 3.0, 5.0, 2.0, 3.0);
    let v_jump0 = price_fd_ext_ou_jump_storage(&jump_zero, &loose_ratchet, 8).unwrap();
    let v_jump_pos = price_fd_ext_ou_jump_storage(&jump_active, &loose_ratchet, 12).unwrap();
    assert!((v_jump0 - v_loose).abs() < 1e-6);
    assert!(v_jump_pos > v_jump0);
}
