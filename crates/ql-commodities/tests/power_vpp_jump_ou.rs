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

    // The full jump grid uses a finite tail. Check the exact reductions
    // independently against the discounted forward difference.
    let df = (-0.1 * t_mat).exp();
    for (lambda, k) in [(0., 30.), (kluge.jump_intensity, 0.)] {
        let p = ExtOuWithJumpsParams {
            jump_intensity: lambda,
            ..kluge
        };
        let call = price_fd_ext_ou_jump_vanilla(
            &p,
            &FdExtOuJumpVanillaSpec {
                strike: k,
                ..call_spec.clone()
            },
        )
        .unwrap();
        let put = price_fd_ext_ou_jump_vanilla(
            &p,
            &FdExtOuJumpVanillaSpec {
                strike: k,
                ..put_spec.clone()
            },
        )
        .unwrap();
        let expected = (p.forward_price(t_mat, 0.).unwrap() - k) * df;
        assert!(
            (call - put - expected).abs() < 2e-13,
            "{call} {put} {expected}"
        );
    }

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

fn flat_power_model() -> KlugeExtOuParams {
    let power = ExtOuWithJumpsParams::new(0., 0., 1., 0., 0., 1., 0., 2.);
    KlugeExtOuParams::new(power, power.ou_params(), 0.)
}

#[test]
fn fd_contractual_dates_apply_each_right_once_even_close_to_a_grid_step() {
    let model = flat_power_model();
    for (times, steps) in [
        (vec![0., 1e-8], 10),
        (vec![0.5 - 2e-13, 1.], 2),
        (vec![1. - 5e-14, 1.], 1),
    ] {
        let shape = Some(vec![(times[0], 2_f64.ln()), (times[1], 3_f64.ln())]);
        let mut st = FdExtOuStorageSpec::vanilla_storage(times.clone(), 10., 10., 1., 0.);
        st.t_grid = steps;
        st.x_grid = 3;
        st.liquidate_terminal_inventory = false;
        st.shape = shape.clone();
        let sw = FdExtOuJumpSwingSpec {
            option_type: OptionType::Call,
            payoff_style: SwingPayoffStyle::Forward,
            strike: 0.,
            exercise_times: times,
            min_exercises: 2,
            max_exercises: 2,
            discount_rate: 0.,
            shape,
            t_grid: steps,
            x_grid: 3,
            y_grid: 3,
            scheme: FdSchemeConfig::default(),
        };
        for price in [
            price_fd_ext_ou_storage(&model.gas, &st).unwrap(),
            price_fd_ext_ou_jump_storage(&model.power, &st, 3).unwrap(),
            price_fd_ext_ou_jump_swing(&model.power, &sw).unwrap(),
        ] {
            assert!((price - 5.).abs() < 1e-12, "steps {steps} price {price}");
        }
    }
}

#[test]
fn fd_storage_respects_the_actual_opening_inventory_on_coarse_grids() {
    let model = flat_power_model();
    let mut st = FdExtOuStorageSpec::vanilla_storage(vec![0.], 10., 2.5, 3., 0.);
    st.inventory_grid = Some(2);
    st.x_grid = 3;
    st.liquidate_terminal_inventory = false;
    for load in [0., 1., 2.5, 3., 3.2, 9.] {
        st.initial_load = load;
        for price in [
            price_fd_ext_ou_storage(&model.gas, &st).unwrap(),
            price_fd_ext_ou_jump_storage(&model.power, &st, 3).unwrap(),
        ] {
            assert_eq!(price, load.min(3.));
        }
    }
}

#[test]
fn vpp_ramp_limits_are_reachable_in_physical_mw() {
    for ramp in [3., 2., 0.2, 0.1] {
        let mut spec = VppSpec::new(1., 1., 11., 1, 1, 0., 0.);
        spec.max_ramp_rate = Some(ramp);
        spec.initial_state = Some((false, 1));
        let out = price_vpp_intrinsic_dp(&spec, &[2.; 3], &[1.; 3], 0.).unwrap();
        assert_eq!(out.dispatch_mw, [1., 1. + ramp, 1. + 2. * ramp]);
        assert_eq!(out.n_starts_used, 1);
        assert!((out.value - (3. + 3. * ramp)).abs() < 1e-14);
    }
}

#[test]
fn vpp_discounting_uses_the_same_custom_dates_for_intrinsic_and_stochastic_value() {
    let spec = VppSpec::new(1., 1., 1., 1, 1, 0., 0.);
    let times = vec![0.25, 1.];
    for method in [
        VppStochasticMethod::default(),
        VppStochasticMethod::RegressionMc {
            n_calibration_paths: 32,
            n_pricing_paths: 64,
            polynomial_order: 2,
            seed: 42,
        },
    ] {
        let config = VppKlugeGridConfig {
            method,
            custom_exercise_times: Some(times.clone()),
            custom_shapes: None,
        };
        let out = price_vpp_kluge_stochastic(
            &spec,
            &flat_power_model(),
            &[2., 3.],
            &[1.; 2],
            0.1,
            &config,
        )
        .unwrap();
        assert!((out.total_value - ((-0.025f64).exp() + 2. * (-0.1f64).exp())).abs() < 1e-14);
        assert_eq!(out.intrinsic_value, out.total_value);
        assert_eq!(out.extrinsic_value, 0.);
    }
}

#[test]
fn exact_ou_steps_reproduce_the_affine_mean_and_the_calibrated_strip() {
    let mut model = flat_power_model();
    model.gas = ExtendedOuParams::new(1., 1000., 0., 1.);
    model.gas.discretization = ExtendedOuDiscretization::GaussLobatto;
    assert!((model.gas.expectation(0., 1., 1.) - 1.).abs() < 1e-14);
    model.gas.ou_slope = 1.;
    model.gas.kappa = 2.;
    let times = [0.5, 1.];
    for mode in [
        ExtendedOuDiscretization::GaussLobatto,
        ExtendedOuDiscretization::MidPoint,
        ExtendedOuDiscretization::Trapezoidal,
    ] {
        model.gas.discretization = mode;
        let (p, g) = model.calibrate_shapes(&times, &[2.; 2], &[1.; 2]).unwrap();
        let sim = model.simulate_paths(&times, &p, &g, 1, 42).unwrap();
        for [_, gas] in &sim.spot_paths[0] {
            assert!((gas - 1.).abs() < 2e-15, "{mode:?} {gas}");
        }
    }
}

#[test]
fn power_jump_distribution_keeps_small_quantiles_and_extreme_laplace_arguments() {
    let g = GemanRoncoroniParams {
        x0: 0.,
        alpha: 0.,
        beta: 0.,
        gamma: 0.,
        delta: 0.,
        eps: 0.,
        zeta: 0.,
        delta_threshold: 0.,
        k: 1.,
        tau: 0.,
        sig2: 0.,
        a: 0.,
        b: 0.,
        theta1: 1.,
        theta2: 1.,
        theta3: 1e-18,
        psi: 1.,
    };
    for u in [0.1, 0.5, 0.9] {
        assert!((g.sample_jump_magnitude(u) - u).abs() < 2e-16);
    }
    let p = ExtOuWithJumpsParams::new(0., 0., 0., 0., 0., 50., 1., 2.);
    let expected = (2. + 1e20 * (-50f64).exp()).ln() / 50. - (2. + 1e20_f64).ln() / 50.;
    assert!((p.spike_laplace_log(-1e20, 1.).unwrap() - expected).abs() < 2e-15);
}

#[test]
fn oversized_power_grids_and_nonfinite_results_are_typed_errors() {
    let model = flat_power_model();
    let mut spec = VppSpec::new(1., 1., 2., 1, 1, 0., 0.);
    spec.max_starts = Some(usize::MAX);
    assert!(price_vpp_intrinsic_dp(&spec, &[1.], &[1.], 0.).is_err());
    let mut st = FdExtOuStorageSpec::vanilla_storage(vec![1.], 10., 1., 1., 0.);
    st.inventory_grid = Some(usize::MAX);
    assert!(price_fd_ext_ou_storage(&model.gas, &st).is_err());
    assert!(price_fd_ext_ou_jump_storage(&model.power, &st, usize::MAX).is_err());
    assert!(
        model
            .power
            .simulate_terminal(1., 0., usize::MAX, 42)
            .is_err()
    );
    assert!(model.gas.forward_price(1., 1000.).is_err());
    assert!(model.power.simulate_terminal(1., 1000., 2, 42).is_err());
    let mut sw = FdExtOuJumpVanillaSpec::european(OptionType::Call, 1., 1., 0.);
    sw.scheme.theta = f64::NAN;
    assert!(price_fd_ext_ou_jump_vanilla(&model.power, &sw).is_err());
}

#[test]
fn vpp_breakpoint_dispatch_matches_exhaustive_hourly_schedules() {
    // Four hours, integral bounds and linear payoffs suffice for an integer optimum.
    let mut spec = VppSpec::new(1., 1., 6., 2, 1, 1., 1.);
    spec.max_ramp_rate = Some(2.);
    spec.max_starts = Some(1);
    for on in [false, true] {
        spec.initial_state = Some((on, 1));
        for n in 0..81 {
            let power =
                std::array::from_fn::<_, 4, _>(|t| [0., 2., 6.][(n / 3usize.pow(t as u32)) % 3]);
            let mut best = f64::NEG_INFINITY;
            for k in 0..2401 {
                let mut prev = if on { -1_i32 } else { 0 };
                let mut starts = 0;
                let mut cash = 0.;
                for (i, &p) in power.iter().enumerate() {
                    let level = (k / 7_i32.pow(i as u32)) % 7;
                    if prev == 0 && level > 0 {
                        starts += 1;
                        if level != 1 || starts > 1 {
                            break;
                        }
                        cash -= 3.;
                    } else if prev != 0 && level == 0 {
                        if prev != 1 || (i == 1 && !on) || i == 0 {
                            break;
                        }
                        if i >= 2 && (k / 7_i32.pow((i - 2) as u32)) % 7 == 0 {
                            break;
                        }
                    } else if prev > 0 && (prev - level).abs() > 2 {
                        break;
                    }
                    prev = level;
                    cash += f64::from(level) * (p - 2.);
                    if i == 3 {
                        best = best.max(cash);
                    }
                }
            }
            let out = price_vpp_intrinsic_dp(&spec, &power, &[2.; 4], 0.).unwrap();
            assert_eq!(out.value, best, "{power:?} on={on}");
            assert_eq!(out.expected_cashflow, best);
        }
    }
}

#[test]
fn flat_kluge_spread_greeks_are_independent_of_the_unused_grid() {
    let power = ExtOuWithJumpsParams::new(0., 0., 0., 0., 0., 0., 0., 2.);
    let model = KlugeExtOuParams::new(power, power.ou_params(), 0.);
    let engine = FdKlugeExtOuSpreadEngine::new();
    for n in [2, 3, 4, 10, 11, 20] {
        let spec = FdKlugeExtOuSpreadSpec::european(OptionType::Call, 0.5, 0., 0.5, 0.)
            .with_grids(5, n, 11, n);
        let price = engine.price(&model, &spec).unwrap();
        assert_eq!(price.npv, 0.5);
        assert_eq!([price.d_dx0, price.d_dy0, price.d_du0], [1., 1., -0.5]);
    }
}

#[test]
fn immediate_kluge_spread_checks_unrepresentable_price_and_derivatives() {
    let mut spec = FdKlugeExtOuSpreadSpec::european(OptionType::Call, 0.5, 0., 0., 0.);
    spec.power_shape = Some(vec![(0., 1000.)]);
    assert!(
        FdKlugeExtOuSpreadEngine::new()
            .price(&flat_power_model(), &spec)
            .is_err()
    );
}

#[test]
fn standardized_log_moments_do_not_depend_on_the_log_price_unit() {
    for sigma in [0.1, 1e-100, 1e-200] {
        let power = ExtOuWithJumpsParams::new(0., 0., 0., sigma, 0., 0., 0., 1e-300);
        let out = power.log_spot_moments(1., 0.).unwrap();
        assert_eq!(out.std_dev, sigma);
        assert_eq!(out.skewness, 0.);
        assert_eq!(out.excess_kurtosis, 0.);
    }
    for eta in [2., 1e100, 1e200] {
        let power = ExtOuWithJumpsParams::new(0., 0., 0., 0., 0., 0., 1., eta);
        let out = power.log_spot_moments(1., 0.).unwrap();
        assert!((out.std_dev * eta - 2_f64.sqrt()).abs() < 2e-15);
        assert!((out.skewness - 3. / 2_f64.sqrt()).abs() < 5e-15);
        assert!((out.excess_kurtosis - 6.).abs() < 1e-14);
    }
}

#[test]
fn returning_power_and_stored_inventory_follow_the_exact_forward() {
    for sigma in [0., 1e-14, 0.01] {
        let p = ExtOuWithJumpsParams::new(3., 0.4, 1., sigma, 0., 2., 0., 3.);
        let df = (-0.05_f64).exp();
        let f = p.forward_price(1., 0.).unwrap();
        let k = f;
        let spec = FdExtOuJumpVanillaSpec::european(OptionType::Call, k, 1., 0.05);
        let price = price_fd_ext_ou_jump_vanilla(&p, &spec).unwrap();
        let control = ql_vol::black76_price(f, k, p.ou_params().std_deviation(1.), 1., df, true);
        assert!((price - control).abs() < 2e-14, "{sigma} {price} {control}");
        let mut st = FdExtOuStorageSpec::vanilla_storage(vec![1.], 2., 1., 0., 0.05);
        let inventory = price_fd_ext_ou_jump_storage(&p, &st, 8).unwrap();
        let gas = price_fd_ext_ou_storage(&p.ou_params(), &st).unwrap();
        assert!((inventory - f * df).abs() < 1e-12, "{sigma} {inventory}");
        assert!(
            (gas - p.ou_params().forward_price(1., 0.).unwrap() * df).abs() < 1e-12,
            "{sigma} {gas}"
        );
        st.liquidate_terminal_inventory = false;
        assert_eq!(price_fd_ext_ou_jump_storage(&p, &st, 8).unwrap(), 0.);
    }
}

#[test]
fn zero_volatility_storage_swing_and_dispatch_use_the_observed_path() {
    let p = ExtOuWithJumpsParams::new(3., 0.4, 1., 0., 0., 2., 0., 3.);
    let times = vec![0.1, 0.4, 1.];
    let mut cash: Vec<_> = times
        .iter()
        .map(|&t| (p.forward_price(t, 0.).unwrap() - 5.) * (-0.05 * t).exp())
        .collect();
    cash.sort_by(|x, y| y.total_cmp(x));
    let swing = FdExtOuJumpSwingSpec {
        option_type: OptionType::Call,
        payoff_style: SwingPayoffStyle::Forward,
        strike: 5.,
        exercise_times: times.clone(),
        min_exercises: 1,
        max_exercises: 2,
        discount_rate: 0.05,
        shape: None,
        t_grid: 1,
        x_grid: 3,
        y_grid: 2,
        scheme: FdSchemeConfig::default(),
    };
    let v = price_fd_ext_ou_jump_swing(&p, &swing).unwrap();
    assert!((v - cash[0] - cash[1]).abs() < 1e-12, "{v} {cash:?}");
    let mut storage = FdExtOuStorageSpec::vanilla_storage(times, 2., 2., 1., 0.05);
    storage.withdrawal_cost = 5.;
    storage.liquidate_terminal_inventory = false;
    assert!((price_fd_ext_ou_jump_storage(&p, &storage, 2).unwrap() - v).abs() < 1e-12);

    let m = KlugeExtOuParams::new(p, ExtendedOuParams::new(0., 1., 0., 0.), 0.);
    let plant = VppSpec::new(1., 1., 1., 1, 1, 0., 0.);
    let expected = (p.forward_price(1., 0.).unwrap() - 1.) * (-0.05_f64).exp();
    for method in [
        VppStochasticMethod::default(),
        VppStochasticMethod::RegressionMc {
            n_calibration_paths: 32,
            n_pricing_paths: 64,
            polynomial_order: 3,
            seed: 7,
        },
    ] {
        let r = price_vpp_kluge_stochastic(
            &plant,
            &m,
            &[2.],
            &[1.],
            0.05,
            &VppKlugeGridConfig {
                method,
                custom_exercise_times: Some(vec![1.]),
                custom_shapes: Some((vec![(1., 0.)], vec![(1., 0.)])),
            },
        )
        .unwrap();
        assert!((r.total_value - expected).abs() < 1e-12, "{r:?}");
        assert_eq!(r.intrinsic_value, (-0.05_f64).exp());
    }
}

#[test]
fn lognormal_spark_spread_matches_forward_parity_and_factor_risk() {
    for sigma in [0., 1e-14, 0.01, 0.35] {
        let p = ExtOuWithJumpsParams::new(3., 0.4, 1., sigma, 0., 2., 0., 3.);
        let g = ExtendedOuParams::new(0., 0.7, sigma * 0.6, 0.3);
        let m = KlugeExtOuParams::new(p, g, -0.5);
        let spec = FdKlugeExtOuSpreadSpec::european(OptionType::Call, 1.5, 0.1, 1., 0.05)
            .with_grids(12, 21, 15, 7);
        let engine = FdKlugeExtOuSpreadEngine::new();
        let call = engine.price(&m, &spec).unwrap();
        let put = engine
            .price(
                &m,
                &FdKlugeExtOuSpreadSpec {
                    option_type: OptionType::Put,
                    ..spec
                },
            )
            .unwrap();
        let fp = p.forward_price(1., 0.).unwrap();
        let fg = 1.5 * g.forward_price(1., 0.).unwrap();
        let df = (-0.05_f64).exp();
        for (lhs, rhs) in [
            (call.npv - put.npv, (fp - fg - 0.1) * df),
            (call.d_dx0 - put.d_dx0, fp * (-p.alpha).exp() * df),
            (call.d_dy0 - put.d_dy0, fp * (-p.beta).exp() * df),
            (call.d_du0 - put.d_du0, -fg * (-g.kappa).exp() * df),
        ] {
            assert!((lhs - rhs).abs() < 1e-10, "{sigma} {lhs} vs {rhs}");
        }
    }
}

#[test]
fn positive_spike_moments_are_required_only_for_exposed_payoffs() {
    let mut p = ExtOuWithJumpsParams::new(0., 0., 1., 0.2, 0., 5., 1., 1.);
    let call = FdExtOuJumpVanillaSpec::european(OptionType::Call, 0., 1., 0.);
    assert!(matches!(
        price_fd_ext_ou_jump_vanilla(&p, &call),
        Err(CommodityError::InvalidInput(_))
    ));
    let put = FdExtOuJumpVanillaSpec {
        option_type: OptionType::Put,
        strike: 1.,
        ..call.clone()
    };
    let capped = price_fd_ext_ou_jump_vanilla(&p, &put).unwrap();
    assert!((0. ..=1.).contains(&capped));
    let mut storage = FdExtOuStorageSpec::vanilla_storage(vec![1.], 2., 1., 0., 0.);
    assert!(price_fd_ext_ou_jump_storage(&p, &storage, 8).is_err());
    storage.liquidate_terminal_inventory = false;
    assert_eq!(price_fd_ext_ou_jump_storage(&p, &storage, 8).unwrap(), 0.);
    let mut sw = FdExtOuJumpSwingSpec {
        option_type: OptionType::Put,
        payoff_style: SwingPayoffStyle::Forward,
        strike: 0.25,
        exercise_times: vec![0., 1.],
        min_exercises: 1,
        max_exercises: 1,
        discount_rate: 0.,
        shape: None,
        t_grid: 8,
        x_grid: 11,
        y_grid: 8,
        scheme: FdSchemeConfig::default(),
    };
    // A compulsory forward put left to the future would have an infinite expected loss.
    assert!((price_fd_ext_ou_jump_swing(&p, &sw).unwrap() + 0.75).abs() < 1e-10);
    sw.exercise_times.remove(0);
    assert!(matches!(
        price_fd_ext_ou_jump_swing(&p, &sw),
        Err(CommodityError::InvalidInput(_))
    ));
    sw.min_exercises = 0;
    assert!(price_fd_ext_ou_jump_swing(&p, &sw).is_ok());
    storage.max_withdrawal_rate = 1.;
    storage.initial_load = 0.;
    assert_eq!(price_fd_ext_ou_jump_storage(&p, &storage, 8).unwrap(), 0.);
    storage.exercise_times.insert(0, 0.);
    storage.max_injection_rate = 1.;
    assert!(matches!(
        price_fd_ext_ou_jump_storage(&p, &storage, 8),
        Err(CommodityError::InvalidInput(_))
    ));
    p.eta = 1.005;
    assert!(
        (price_fd_ext_ou_jump_vanilla(&p, &call).unwrap() - p.forward_price(1., 0.).unwrap()).abs()
            < 1e-13
    );
}

#[test]
fn spike_grid_converges_to_the_no_decay_forward() {
    // At beta=0 the log spike is a sum of Poisson-many positive
    // exponentials. With K=0.5 the call is always in the money.
    let f = (1_f64 / 1.1).exp();
    let mut previous = f64::INFINITY;
    for steps in [8, 32, 128] {
        let p = ExtOuWithJumpsParams::new(0., 0., 1., 0., 0., 0., 1., 2.1);
        let mut s = FdExtOuJumpVanillaSpec::european(OptionType::Call, 0.5, 1., 0.);
        s.t_grid = steps;
        s.x_grid = 3;
        s.y_grid = 16;
        let value = price_fd_ext_ou_jump_vanilla(&p, &s).unwrap();
        for beta in [1e-14, 1e-310] {
            let tiny =
                price_fd_ext_ou_jump_vanilla(&ExtOuWithJumpsParams { beta, ..p }, &s).unwrap();
            assert!((value - tiny).abs() < 1e-10, "{value} {tiny}");
        }
        let error = (value - (f - 0.5)).abs();
        assert!(error < previous, "{value}");
        previous = error;
    }
    assert!(previous < 3e-5, "{previous}");
}

#[test]
fn spike_grid_sensitivities_follow_bermudan_exercise() {
    let power = ExtOuWithJumpsParams::new(0.5, 0.4, 1.3, 0.25, 0., 0.07, 0.6, 2.1);
    let model = KlugeExtOuParams::new(power, ExtendedOuParams::new(0.1, 0.4, 0.4, 0.), 0.5);
    let spec = FdKlugeExtOuSpreadSpec {
        exercise: FdExerciseStyle::Bermudan {
            exercise_times: vec![0.25, 0.75],
        },
        ..FdKlugeExtOuSpreadSpec::european(OptionType::Call, 1.5, 0.2, 0.75, 0.05)
            .with_grids(10, 11, 8, 7)
    };
    let value = FdKlugeExtOuSpreadEngine::new()
        .price(&model, &spec)
        .unwrap();
    // With nonnegative strike and heat rate each exercise is bounded
    // by power alone, and stopping is bounded by the strip.
    let strip: f64 = [0.25, 0.75]
        .into_iter()
        .map(|t| power.forward_price(t, 0.).unwrap() * (-0.05 * t).exp())
        .sum();
    assert!((0. ..=strip).contains(&value.npv), "{value:?}");
    for (i, slope) in [value.d_dx0, value.d_dy0, value.d_du0]
        .into_iter()
        .enumerate()
    {
        let bumped = |h: f64| {
            let mut m = model;
            match i {
                0 => m.power.x0 += h,
                1 => m.power.y0 += h,
                _ => m.gas.u0 += h,
            }
            price_fd_kluge_ext_ou_spread(&m, &spec).unwrap()
        };
        let fd = (bumped(1e-6) - bumped(-1e-6)) / 2e-6;
        assert!((fd - slope).abs() < 1e-7, "{fd} {slope}");
    }
}

#[test]
fn vpp_regression_is_invariant_to_dollars_or_cents() {
    let power = ExtOuWithJumpsParams::new(3., 0.1, 1., 0.75, 2., 4., 0.55, 3.);
    let model = KlugeExtOuParams::new(power, ExtendedOuParams::new(2., 0.8, 0.5, 2.), 0.65);
    let cfg = VppKlugeGridConfig {
        method: VppStochasticMethod::RegressionMc {
            n_calibration_paths: 256,
            n_pricing_paths: 512,
            polynomial_order: 5,
            seed: 7,
        },
        custom_exercise_times: Some((1..=8).map(|i| i as f64 / 8.).collect()),
        custom_shapes: None,
    };
    let price = |scale: f64| {
        let p = [45., 55., 27., 14., 55., 88., 49., 37.].map(|x| x * scale);
        let g = [24., 21., 21., 25., 30., 36., 25., 22.].map(|x| x * scale);
        let mut plant = VppSpec::new(2., 1., 3., 3, 2, 0.4, 8. * scale);
        plant.initial_state = Some((false, 3));
        price_vpp_kluge_stochastic(&plant, &model, &p, &g, 0.05, &cfg)
            .unwrap()
            .total_value
            / scale
    };
    let dollars = price(1.);
    let cents = price(100.);
    assert!((dollars - cents).abs() < 1e-9, "{dollars} {cents}");
}

#[test]
fn expiry_only_swing_and_storage_have_the_vanilla_limit() {
    let p = ExtOuWithJumpsParams::new(0.6, 0.02, 1.2, 0.7, 0.1, 0.4, 0., 3.);
    let k = 1.5;
    let f = p.forward_price(1., 0.).unwrap();
    let expected = ql_vol::black76_price(
        f,
        k,
        p.ou_params().std_deviation(1.),
        1.,
        (-0.03_f64).exp(),
        true,
    );
    let swing = FdExtOuJumpSwingSpec {
        option_type: OptionType::Call,
        payoff_style: SwingPayoffStyle::Forward,
        strike: k,
        exercise_times: vec![1.],
        min_exercises: 0,
        max_exercises: 1,
        discount_rate: 0.03,
        shape: None,
        t_grid: 1,
        x_grid: 3,
        y_grid: 2,
        scheme: FdSchemeConfig::default(),
    };
    let mut storage = FdExtOuStorageSpec::vanilla_storage(vec![1.], 2., 2., 1., 0.03);
    storage.withdrawal_cost = k;
    storage.liquidate_terminal_inventory = false;
    storage.t_grid = 1;
    storage.x_grid = 3;
    let sw = price_fd_ext_ou_jump_swing(&p, &swing).unwrap();
    let st = price_fd_ext_ou_jump_storage(&p, &storage, 2).unwrap();
    assert!(
        (sw - expected).abs() < 1e-12 && (st - expected).abs() < 1e-12,
        "{sw} {st} {expected}"
    );
}

#[test]
fn bermudan_spread_rejects_bad_intermediate_discounts() {
    use ql_time::Date;
    struct Bad(f64);
    impl ql_curves::YieldTermStructure<f64> for Bad {
        fn reference_date(&self) -> Date {
            Date::EPOCH
        }
        fn discount_factor(&self, t: f64) -> f64 {
            if t == 0.5 { self.0 } else { (-0.02 * t).exp() }
        }
        fn zero_rate(&self, _t: f64) -> f64 {
            0.02
        }
        fn instantaneous_forward(&self, _t: f64) -> f64 {
            0.02
        }
    }
    let spec = FdKlugeExtOuSpreadSpec {
        exercise: FdExerciseStyle::Bermudan {
            exercise_times: vec![0.5, 1.],
        },
        ..FdKlugeExtOuSpreadSpec::european(OptionType::Call, 1., 0., 1., 0.)
            .with_grids(10, 11, 7, 5)
    };
    for lambda in [0., 1.] {
        let p = ExtOuWithJumpsParams::new(0.5, 0.2, 1., 0.2, 0., 4., lambda, 2.1);
        let m = KlugeExtOuParams::new(p, ExtendedOuParams::new(0., 0., 0., 0.), 0.);
        for bad in [0., -1., f64::NAN] {
            let result = FdKlugeExtOuSpreadEngine::new().price_with_curve(&m, &spec, &Bad(bad));
            assert!(matches!(result, Err(CommodityError::InvalidInput(_))));
        }
    }
}

#[test]
fn vpp_regression_distinguishes_spikes_from_ou_moves_at_the_same_spot() {
    let times = [1., 1.15];
    let seed = 19_u64;
    let n = 8192;
    let cfg = VppKlugeGridConfig {
        method: VppStochasticMethod::RegressionMc {
            n_calibration_paths: 4096,
            n_pricing_paths: n,
            polynomial_order: 1,
            seed,
        },
        custom_exercise_times: Some(times.to_vec()),
        custom_shapes: None,
    };
    let mut plant = VppSpec::new(1., 1., 1., 2, 1, 3000., 0.);
    plant.initial_state = Some((false, 1));
    let gas = [0.01, 50.];
    let power = [40., 40.];
    let p = ExtOuWithJumpsParams::new(0., 0., 20., 2.8, 0., 0.2, 2., 4.);
    let m = KlugeExtOuParams::new(p, ExtendedOuParams::new(0., 0., 0., 0.), 0.);
    let result = price_vpp_kluge_stochastic(&plant, &m, &power, &gas, 0., &cfg).unwrap();

    // Compare on the pricing draws with a feasible rule. Start today
    // if two hours of expected margins pay for today's start. Otherwise
    // decide at the last observation using the then-current margin.
    let (ps, gs) = m.calibrate_shapes(&times, &power, &gas).unwrap();
    let paths = m
        .simulate_paths(
            &times,
            &ps,
            &gs,
            n,
            seed.wrapping_add(0x7F4A_7C15_9E37_79B9),
        )
        .unwrap();
    let mut value = 0.;
    for (factors, spots) in paths.factor_paths.iter().zip(&paths.spot_paths) {
        let now = spots[0][0] - gas[0] * (1. + plant.start_up_fuel);
        let state = ExtOuWithJumpsParams {
            x0: factors[0][0],
            y0: factors[0][1],
            ..p
        };
        let next = state.forward_price(times[1] - times[0], ps[1]).unwrap();
        let start = now + next > gas[1];
        let last = spots[1][0] - gas[1];
        value += if start {
            now + last
        } else {
            (last - gas[1] * plant.start_up_fuel).max(0.)
        };
    }
    let control = value / (n as f64);
    assert!(
        (result.total_value - control).abs() < 0.1,
        "{} {control}",
        result.total_value
    );
}

fn tolling_inputs<T: ql_ad::Real>(
    margins: &[f64],
    startup: f64,
    part: f64,
    vol: T,
) -> (
    BurgerMultiFuelTollingPlantSpec<T>,
    EydelandWolyniecRampOutageVtaSpec<T>,
) {
    let c = T::from_f64;
    let n = margins.len();
    let power = margins.iter().map(|&m| c(100. + m)).collect::<Vec<_>>();
    let fuel = vec![c(100.); n];
    let times = (1..=n).map(|i| i as f64).collect::<Vec<_>>();
    let plant = BurgerMultiFuelTollingPlantSpec {
        power_forwards: power.clone(),
        gas_forwards: fuel.clone(),
        coal_forwards: fuel.clone(),
        carbon_forwards: vec![c(0.); n],
        dispatch_times: times.clone(),
        capacity_mw: c(1.),
        period_hours: c(1.),
        gas_heat_rate: c(1.),
        gas_emission_factor: c(0.4),
        gas_vom_cost: c(0.),
        coal_heat_rate: c(1.),
        coal_emission_factor: c(0.8),
        coal_vom_cost: c(0.),
        vol_power: vol,
        vol_gas: c(0.),
        vol_coal: c(0.),
        vol_carbon: c(0.),
        rho_power_gas: c(0.),
        rho_power_coal: c(0.),
        rho_power_carbon: c(0.),
        rho_gas_coal: c(0.),
        start_up_cost: c(startup),
        min_load_fraction: c(part),
        part_load_heat_rate_penalty: c(0.),
        risk_free_rate: c(0.),
    };
    let ramp = EydelandWolyniecRampOutageVtaSpec {
        power_forwards: power,
        gas_forwards: fuel,
        spinning_reserve_prices: vec![c(0.); n],
        dispatch_times: times.into_iter().map(c).collect(),
        capacity_mw: c(1.),
        block_hours: c(1.),
        full_load_heat_rate: c(1.),
        part_load_heat_rate: c(1.),
        min_stable_load_fraction: c(part),
        vom_cost_per_mwh: c(0.),
        startup_cost: c(startup),
        fast_ramp_penalty_cost: c(0.),
        outage_failure_rate_lambda: c(0.),
        outage_repair_rate_mu: c(1.),
        spread_volatility: vol,
        risk_free_rate: c(0.),
    };
    (plant, ramp)
}

#[test]
fn signed_dispatch_cash_matches_all_three_period_schedules() {
    for margins in [
        [80., -80., 80.],
        [80., -8., 80.],
        [-5., -4., -3.],
        [0., 0., 0.],
        [8., -3., 12.],
    ] {
        for startup in [0., 5., 25.] {
            for part in [0.25, 0.5, 1.] {
                let (plant, mut ramp) = tolling_inputs(&margins, startup, part, 0.);
                for penalty in [0., 3.] {
                    ramp.fast_ramp_penalty_cost = penalty;
                    let best = (0..27)
                        .map(|mut policy| {
                            let (mut value, mut previous) = (0., 0);
                            for margin in margins {
                                let next = policy % 3;
                                policy /= 3;
                                value += [0., part, 1.][next] * margin;
                                if previous == 0 && next != 0 {
                                    value -= startup;
                                }
                                if previous != 2 && next == 2 {
                                    value -= penalty;
                                }
                                previous = next;
                            }
                            value
                        })
                        .fold(0., f64::max);
                    let vta = evaluate_eydeland_wolyniec_ramp_outage_virtual_tolling(&ramp);
                    assert_eq!(vta.steady_state_availability, 1.);
                    assert_eq!(vta.forced_outage_penalty_cost, 0.);
                    assert_eq!(vta.ramp_and_startup_constrained_vta_npv, best);
                    if penalty == 0. {
                        let burger = price_burger_multifuel_tolling_power_plant(&plant);
                        assert_eq!(burger.tolling_plant_npv, best);
                        assert_eq!(burger.fuel_switching_option_value, 0.);
                    }
                }
            }
        }
    }
}

#[test]
fn startup_decision_uses_observed_margin_and_gaussian_risk() {
    use ql_ad::Dual2;
    let vol = Dual2::<1>::variable(0.2, 0);
    let (plant, ramp) = tolling_inputs(&[0.], 10., 0.5, vol);
    let burger = price_burger_multifuel_tolling_power_plant(&plant);
    let vta = evaluate_eydeland_wolyniec_ramp_outage_virtual_tolling(&ramp);
    let density = (-0.125_f64).exp() / std::f64::consts::TAU.sqrt();
    for p in [
        burger.tolling_plant_npv,
        vta.ramp_and_startup_constrained_vta_npv,
    ] {
        assert!((p.val - 3.955_931_148_026_120_5).abs() < 2e-13);
        assert!((p.d1[0] - 100. * density).abs() < 2e-12);
        assert!((p.d2[0][0] - 125. * density).abs() < 2e-11);
    }
    assert_eq!(burger.fuel_switching_option_value.val, 0.);
    let (mut plant, mut ramp) = tolling_inputs(&[0.], 0., 0.5, 0.2);
    plant.dispatch_times[0] = 0.;
    ramp.dispatch_times[0] = 0.;
    assert_eq!(
        price_burger_multifuel_tolling_power_plant(&plant).tolling_plant_npv,
        0.
    );
    assert_eq!(
        evaluate_eydeland_wolyniec_ramp_outage_virtual_tolling(&ramp)
            .ramp_and_startup_constrained_vta_npv,
        0.
    );
}

#[test]
fn reserve_metrics_follow_the_selected_dispatch() {
    let (_, mut ramp) = tolling_inputs(&[12.], 100., 0.5, 0.);
    for reserve in [-100., 50.] {
        ramp.spinning_reserve_prices[0] = reserve;
        let off = evaluate_eydeland_wolyniec_ramp_outage_virtual_tolling(&ramp);
        assert_eq!(off.ramp_and_startup_constrained_vta_npv, 0.);
        assert_eq!(off.optimal_part_load_reserve_periods, 0);
        assert_eq!(off.ancillary_spinning_reserve_uplift, 0.);
    }
    ramp.startup_cost = 0.;
    let with_reserve = evaluate_eydeland_wolyniec_ramp_outage_virtual_tolling(&ramp);
    assert_eq!(with_reserve.ramp_and_startup_constrained_vta_npv, 31.);
    assert_eq!(with_reserve.ancillary_spinning_reserve_uplift, 19.);
    assert_eq!(with_reserve.optimal_part_load_reserve_periods, 1);
}

#[test]
fn multi_fuel_gaussian_winner_matches_conditional_integration() {
    let (mut plant, _) = tolling_inputs(&[0.], 2.5, 0.5, 0.15);
    plant.gas_forwards[0] = 95.;
    plant.coal_forwards[0] = 105.;
    plant.vol_gas = 0.08;
    plant.vol_coal = 0.12;
    plant.rho_power_gas = 0.2;
    plant.rho_power_coal = -0.2;
    plant.rho_gas_coal = 0.3;
    let value = price_burger_multifuel_tolling_power_plant(&plant);
    // Condition on gas margin and integrate the remaining Bachelier payoff.
    for (got, reference) in [
        (value.unconstrained_multifuel_npv, 10.234_344_046_399_643),
        (value.tolling_plant_npv, 8.678_675_578_440_36),
        (value.clean_spark_only_npv, 8.964_713_039_716_995),
        (value.clean_dark_only_npv, 6.282_026_498_443_713),
    ] {
        assert!(
            (got - reference).abs() < 5e-12,
            "got {got}, expected {reference}"
        );
    }
    assert!((value.implied_gas_vs_coal_switching_carbon_price + 25.).abs() < 1e-14);
    std::mem::swap(
        &mut plant.gas_emission_factor,
        &mut plant.coal_emission_factor,
    );
    let reversed = price_burger_multifuel_tolling_power_plant(&plant);
    assert!((reversed.implied_gas_vs_coal_switching_carbon_price - 25.).abs() < 1e-14);
    plant.coal_emission_factor = plant.gas_emission_factor;
    assert!(
        price_burger_multifuel_tolling_power_plant(&plant)
            .implied_gas_vs_coal_switching_carbon_price
            .is_nan()
    );
}

#[test]
fn nearly_deterministic_second_fuel_keeps_the_single_fuel_lower_bound() {
    let (mut plant, _) = tolling_inputs(&[0.], 5., 0.2, 0.);
    plant.vol_gas = 1e-10;
    plant.vol_coal = 0.5;
    for coal in [110., 150.] {
        plant.coal_forwards[0] = coal;
        for r in [-1., -0.999, 0., 0.5, 0.999, 1.] {
            plant.rho_gas_coal = r;
            let v = price_burger_multifuel_tolling_power_plant(&plant);
            let gain = v.unconstrained_multifuel_npv - v.clean_dark_only_npv;
            assert!(
                gain >= -1e-13 && gain <= v.clean_spark_only_npv + 1e-13,
                "{gain} at {r}"
            );
            if r == 0. {
                // To first order, gas is used when the coal margin is negative.
                let prob = ql_ad::Real::norm_cdf((coal - 100.) / (0.5 * coal));
                assert!((gain - prob * v.clean_spark_only_npv).abs() < 2e-13);
            }
        }
    }
}

#[test]
fn geman_roncoroni_integrated_variance_and_step_additivity() {
    let gr = GemanRoncoroniParams {
        x0: 0.,
        alpha: 0.,
        beta: 0.,
        gamma: 0.,
        delta: 0.,
        eps: 0.,
        zeta: 0.,
        delta_threshold: 1000.,
        k: 1.,
        tau: 0.,
        sig2: 0.,
        a: 1.,
        b: 0.,
        theta1: 0.,
        theta2: 0.,
        theta3: 1.,
        psi: 1.,
    };
    let expected = 0.5_f64.sqrt();
    assert!((gr.std_deviation(0., 1.) - expected).abs() < 1e-14);
    let evolved = gr.evolve_step(0., 0., 1., 1., 0.1, 0.2).unwrap();
    assert!(
        (evolved - expected).abs() < 1e-14,
        "1-year evolve_step {evolved} vs sqrt(0.5) {expected}"
    );

    // Small-dt cancellation guard at sig2 + a == 0, t0 == 0: int_0^dt sin^2(pi*u) du ~ pi^2 * dt^3 / 3.
    let cancel_gr = GemanRoncoroniParams {
        sig2: 1.,
        a: -1.,
        ..gr
    };
    let dt = 1e-6;
    let exact_small = (std::f64::consts::PI * std::f64::consts::PI * dt * dt * dt / 3.).sqrt();
    let got_small = cancel_gr.std_deviation(0., dt);
    assert!(
        (got_small - exact_small).abs() / exact_small < 1e-10,
        "small-dt std {got_small:e} vs {exact_small:e}"
    );
    // At a seasonal minimum a short memory leaves a small positive
    // variance. Integrate exp(-2 theta u) sin²(pi u) over one year.
    let theta = 1e9_f64;
    let fast = GemanRoncoroniParams {
        theta1: theta,
        ..cancel_gr
    };
    let pi = std::f64::consts::PI;
    let expected = pi / (2. * theta.sqrt() * theta.hypot(pi));
    assert!((fast.std_deviation(0., 1.) / expected - 1.).abs() < 1e-13);
    // The deviation may fit even when its square does not.
    for scale in [1e-200, 1e200] {
        let flat = GemanRoncoroniParams {
            sig2: scale,
            a: 0.,
            ..gr
        };
        assert!((flat.std_deviation(0., scale) / scale - 1.).abs() < 1e-14);
    }

    // Exact Chapman-Kolmogorov variance additivity under mean reversion theta1 > 0.
    let mr = GemanRoncoroniParams {
        sig2: 10.,
        a: -7.,
        b: -0.3,
        theta1: 35.,
        ..gr
    };
    let (t0, dt1, dt2) = (0.1, 0.259, 0.441);
    let v_tot = mr.std_deviation(t0, dt1 + dt2).powi(2);
    let v_split = (-2. * mr.theta1 * dt2).exp() * mr.std_deviation(t0, dt1).powi(2)
        + mr.std_deviation(t0 + dt1, dt2).powi(2);
    assert!(
        (v_tot - v_split).abs() / v_tot < 1e-14,
        "CK additivity mismatch: {v_tot:e} vs {v_split:e}"
    );
}

#[test]
fn kluge_covariance_xu_and_correlation_survive_extreme_scales() {
    let base = ExtOuWithJumpsParams::new(0., 0., 1., 0.4, 0., 0., 0., 2.);
    for (alpha, sigma, dt, kappa) in [
        (1e308, 1., 1e-310, 1e307),
        (1e308, 1., 1e-310, 1e308),
        (1e150, 1e100, 1e100, 1e151),
        (1e200, 1e180, 1., 2e200),
        (1e220, 0.5, 1., 1e100),
    ] {
        let p = ExtOuWithJumpsParams {
            alpha,
            sigma,
            ..base
        };
        let m = KlugeExtOuParams::new(p, ExtendedOuParams::new(0., kappa, sigma, 0.), 0.5);
        let cov = m.covariance_xu(dt);
        let corr = m.effective_step_correlation(dt);
        assert!(
            cov.is_finite() && cov > 0.,
            "non-finite/non-positive cov {cov:e} for ({alpha:e}, {sigma:e}, {dt:e}, {kappa:e})"
        );
        assert!(
            corr.is_finite() && (0. ..=0.5 + 1e-15).contains(&corr),
            "bad corr {corr:e} for ({alpha:e}, {sigma:e}, {dt:e}, {kappa:e})"
        );
    }

    let huge = KlugeExtOuParams::new(
        ExtOuWithJumpsParams {
            alpha: 1e200,
            sigma: 1e180,
            ..base
        },
        ExtendedOuParams::new(0., 2e200, 1e180, 0.),
        0.5,
    );
    let expected_cov = 0.5e160 / 3.0;
    assert!((huge.covariance_xu(1.) - expected_cov).abs() / expected_cov < 1e-12);

    let asym = KlugeExtOuParams::new(
        ExtOuWithJumpsParams {
            alpha: 1e220,
            sigma: 0.5,
            ..base
        },
        ExtendedOuParams::new(0., 1e100, 0.5, 0.),
        0.5,
    );
    assert!((asym.effective_step_correlation(1.) - 1e-60).abs() / 1e-60 < 1e-12);

    // A subnormal intermediate can be followed by a large volatility or
    // division by a small decay factor, leaving a normal result.
    let m = KlugeExtOuParams::new(
        ExtOuWithJumpsParams {
            alpha: 0.,
            sigma: 1e-120,
            ..base
        },
        ExtendedOuParams::new(0., 0., 1e300, 0.),
        1e-200,
    );
    assert!((m.covariance_xu(1.) / 1e-20 - 1.).abs() < 1e-14);
    let m = KlugeExtOuParams::new(
        ExtOuWithJumpsParams {
            alpha: 1e30,
            ..base
        },
        ExtendedOuParams::new(0., 2e30, 1., 0.),
        1e-300,
    );
    assert!((m.effective_step_correlation(1.) / m.rho - 2. * 2f64.sqrt() / 3.).abs() < 1e-14);
}

#[test]
fn pure_jump_fd_puts_remain_non_negative_and_bounded() {
    let base = ExtOuWithJumpsParams::new(0., 0., 1., 0., 0., 0., 0., 2.);
    for (beta, lambda, eta) in [
        (0., 1., 1.005),
        (0., 1., 1.1),
        (0., 10., 1.5),
        (10., 5., 1.1),
        (0., 20., 5.),
        (50., 50., 2.),
        (0., 700., 1.005),
    ] {
        let p = ExtOuWithJumpsParams {
            jump_intensity: lambda,
            beta,
            eta,
            ..base
        };
        let mut spec = FdExtOuJumpVanillaSpec::european(OptionType::Put, 1.5, 1., 0.);
        spec.x_grid = 3;
        spec.y_grid = 16;
        spec.t_grid = 5;
        for sigma in [0., 1e-10] {
            let put =
                price_fd_ext_ou_jump_vanilla(&ExtOuWithJumpsParams { sigma, ..p }, &spec).unwrap();
            assert!(
                (0. ..=1.5).contains(&put),
                "put out of bounds [0, 1.5]: {put} for ({sigma}, {beta}, {lambda}, {eta})"
            );
        }
    }

    // Deep ITM pure-jump put must stay bounded in [0, K] without tail extrapolation blowup.
    let deep_p = ExtOuWithJumpsParams {
        jump_intensity: 1.,
        beta: 0.,
        eta: 1.1,
        ..base
    };
    let mut deep_spec = FdExtOuJumpVanillaSpec::european(OptionType::Put, 1e6, 1., 0.);
    deep_spec.x_grid = 3;
    deep_spec.y_grid = 16;
    deep_spec.t_grid = 5;
    for sigma in [0., 1e-10] {
        let p = ExtOuWithJumpsParams { sigma, ..deep_p };
        let deep_put = price_fd_ext_ou_jump_vanilla(&p, &deep_spec).unwrap();
        assert!(
            (0. ..=1e6).contains(&deep_put),
            "deep-ITM put {deep_put:e} out of bounds [0, 1e6]"
        );
    }
}

#[test]
fn no_decay_put_keeps_the_rare_exercise_tail() {
    // Independent Poisson/Erlang sum with 130 decimal digits. For n
    // jumps integrate (K-exp(y)) against Gamma(n, eta) up to log K.
    let spec = FdExtOuJumpVanillaSpec::european(OptionType::Put, 1.01, 1., 0.);
    for (lambda, eta, expected) in [
        (10., 1., 4.76925819904729e-7),
        (700., 1., 1.1721716510946228e-305),
        (700., 2., 6.324067272947183e-305),
    ] {
        let power = ExtOuWithJumpsParams::new(0., 0., 1., 0., 0., 0., lambda, eta);
        let put = price_fd_ext_ou_jump_vanilla(&power, &spec).unwrap();
        let model = KlugeExtOuParams::new(power, power.ou_params(), 0.);
        let spread = FdKlugeExtOuSpreadSpec::european(OptionType::Put, 0., spec.strike, 1., 0.);
        let one_leg = price_fd_kluge_ext_ou_spread(&model, &spread).unwrap();
        for price in [put, one_leg] {
            let upper = (spec.strike - 1.) * (-lambda * spec.strike.powf(-eta)).exp();
            assert!(price <= upper);
            assert!(
                (price / expected - 1.).abs() < 1e-11,
                "{lambda} {eta} {price:e}"
            );
        }
    }
}

#[test]
fn large_jump_cfl_respects_the_moment_bounds_or_returns_a_work_error() {
    let power = ExtOuWithJumpsParams::new(0., 0., 1., 0.04, 0., 10., 700., 70.);
    let mut spec = FdExtOuJumpVanillaSpec::european(OptionType::Put, 100., 1., 0.);
    spec.x_grid = 3;
    spec.y_grid = 64;
    spec.t_grid = 1;
    // Put-call parity and (S-K)^+ <= S²/(4K) give a two-sided bound.
    let lower = spec.strike - power.forward_price(1., 0.).unwrap();
    let second =
        (2. * power.ou_params().variance(1.) + power.spike_laplace_log(2., 1.).unwrap()).exp();
    let put = price_fd_ext_ou_jump_vanilla(&power, &spec).unwrap();
    assert!(
        (lower..=lower + second / (4. * spec.strike)).contains(&put),
        "{put}"
    );
    let excessive = ExtOuWithJumpsParams {
        jump_intensity: 1e12,
        ..power
    };
    assert!(matches!(
        price_fd_ext_ou_jump_vanilla(&excessive, &spec),
        Err(CommodityError::InvalidInput(_))
    ));
}

#[test]
fn a_single_optional_jump_put_has_the_same_tail_as_vanilla() {
    let power = ExtOuWithJumpsParams::new(0., 0., 1., 0.2, 0., 10., 5., 1.1);
    let mut spec = FdExtOuJumpVanillaSpec::european(OptionType::Put, 1.5, 1., 0.);
    spec.x_grid = 3;
    spec.y_grid = 16;
    spec.t_grid = 5;
    let put = price_fd_ext_ou_jump_vanilla(&power, &spec).unwrap();
    for payoff_style in [SwingPayoffStyle::VanillaOption, SwingPayoffStyle::Forward] {
        let swing = FdExtOuJumpSwingSpec {
            option_type: OptionType::Put,
            payoff_style,
            strike: spec.strike,
            exercise_times: vec![1.],
            min_exercises: 0,
            max_exercises: 1,
            discount_rate: spec.discount_rate,
            shape: None,
            t_grid: spec.t_grid,
            x_grid: spec.x_grid,
            y_grid: spec.y_grid,
            scheme: spec.scheme,
        };
        assert_eq!(price_fd_ext_ou_jump_swing(&power, &swing).unwrap(), put);
    }
}
