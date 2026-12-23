#![feature(portable_simd)]

use ql_ad::{
    ArenaTape, CONST_IDX, F64x8, Real, SimdAdjointAccumulator, SimdReal, SimdTapeScope, TapeScope,
    TapeVar, TapeVar8, sum_simd_lanes,
};

fn assert_lane_parity(label: &str, got: [f64; 8], expected: [f64; 8], tol: f64) {
    for lane in 0..8 {
        let g = got[lane];
        let e = expected[lane];
        assert!(
            g.is_finite() && e.is_finite(),
            "{label} lane {lane}: non-finite got={g} expected={e}"
        );
        let scale = 1.0_f64.max(e.abs());
        let diff = (g - e).abs();
        assert!(
            diff <= tol * scale,
            "{label} lane {lane}: got={g:.17e}, expected={e:.17e}, diff={diff:.3e}, tol={:.3e}",
            tol * scale
        );
    }
}

fn assert_lane_bit_exact(label: &str, got: [f64; 8], expected: [f64; 8]) {
    for lane in 0..8 {
        assert_eq!(
            got[lane].to_bits(),
            expected[lane].to_bits(),
            "{label} lane {lane}: got={:.17e} expected={:.17e}",
            got[lane],
            expected[lane]
        );
    }
}

fn scalar_eval<F>(inputs: &[[f64; 8]], kernel: F) -> ([f64; 8], Vec<[f64; 8]>)
where
    F: Fn(&[TapeVar<f64>]) -> TapeVar<f64>,
{
    let n_in = inputs.len();
    let mut vals = [0.0; 8];
    let mut grads = vec![[0.0; 8]; n_in];
    for lane in 0..8 {
        let _guard = TapeScope::guard();
        let vars: Vec<TapeVar<f64>> = inputs
            .iter()
            .map(|arr| TapeScope::with_active(|t| t.input(arr[lane])))
            .collect();
        let out = kernel(&vars);
        vals[lane] = out.val;
        let adj = TapeScope::gradient_from(out);
        for (k, &v) in vars.iter().enumerate() {
            grads[k][lane] = adj.gradient(v);
        }
    }
    (vals, grads)
}

#[test]
fn division_preserves_representable_partials_when_denominator_square_is_extreme() {
    let _guard = SimdTapeScope::guard();
    let scales = F64x8::from_array([1e-200, -1e-200, 1e-160, 1e200, -1e200, 2.0, -4.0, 0.5]);
    let numerator = SimdTapeScope::input_lanes(scales);
    let denominator = SimdTapeScope::input_lanes(scales);
    let inv = F64x8::splat(1.0) / scales;
    for quotient in [numerator / denominator, scales / denominator] {
        assert_eq!(quotient.to_array(), [1.0; 8]);
        let adjoints = SimdTapeScope::gradient_from(quotient);
        assert_eq!(adjoints.gradient(denominator), -inv);
    }
}

#[test]
fn arithmetic_powi_abs_min_max_bit_exact_lane_parity() {
    let x_arr = [-3.5, -1.25, -0.5, 0.0, 0.5, 1.25, 2.5, 4.0];
    let y_arr = [2.0, -2.5, 1.5, 1e-200, -0.5, 1.25, -3.0, 2.0];
    let z_arr = [0.25, 1.0, 2.25, 4.0, 6.25, 9.0, 12.25, 16.0];

    let _guard = SimdTapeScope::guard();
    let x = SimdTapeScope::input_lanes(F64x8::from_array(x_arr));
    let y = SimdTapeScope::input_lanes(F64x8::from_array(y_arr));
    let z = SimdTapeScope::input_lanes(F64x8::from_array(z_arr));

    // Exercise +, -, *, /, unary -, mixed f64 & F64x8, Assign ops, abs, sqrt, powi, min/max.
    let mut acc = (x + y) * (x - y) / (y * y + 1.0) - (-x);
    acc += 0.75;
    acc -= F64x8::splat(0.25);
    acc *= 2.0;
    acc /= F64x8::splat(1.5);
    let zero_num_div = (x * 0.0) / y; // lane 3: 0.0 / 1e-200 exercises safe zero-num partial
    let p_terms = x.powi(0) + x.powi(1) + x.powi(2) + x.powi(3) + z.powi(-1) + z.powi(-2);
    let m_terms = x.abs() + z.sqrt() + x.min_val(y) + x.max_val(y) + (3.0 - y) + (4.0 / z);
    let out = acc + zero_num_div + p_terms + m_terms;

    let simd_adj = SimdTapeScope::gradient_from(out);
    let (ref_val, ref_grads) = scalar_eval(&[x_arr, y_arr, z_arr], |v| {
        let (x, y, z) = (v[0], v[1], v[2]);
        let mut acc = (x + y) * (x - y) / (y * y + 1.0) - (-x);
        acc += TapeVar::from_f64(0.75);
        acc -= TapeVar::from_f64(0.25);
        acc *= TapeVar::from_f64(2.0);
        acc /= TapeVar::from_f64(1.5);
        let zero_num_div = (x * 0.0) / y;
        let p_terms =
            TapeVar::one() + x + x * x + (x * x) * x + (1.0 / z) + TapeVar::one() / (z * z);
        let m_terms = x.abs() + z.sqrt() + x.min_val(y) + x.max_val(y) + (3.0 - y) + (4.0 / z);
        acc + zero_num_div + p_terms + m_terms
    });

    assert_lane_bit_exact("arithmetic primal", out.to_array(), ref_val);
    assert_lane_parity(
        "arithmetic dx",
        simd_adj.gradient(x).to_array(),
        ref_grads[0],
        1e-15,
    );
    assert_lane_parity(
        "arithmetic dy",
        simd_adj.gradient(y).to_array(),
        ref_grads[1],
        1e-15,
    );
    assert_lane_parity(
        "arithmetic dz",
        simd_adj.gradient(z).to_array(),
        ref_grads[2],
        1e-15,
    );

    // Exact bit parity on pure algebraic + min/max + abs + sqrt kernel.
    let pure_out = (x * y + z.sqrt()).max_val(x.abs() - y) + x.min_val(y) * z;
    let pure_adj = SimdTapeScope::gradient_from(pure_out);
    let (pure_ref_val, pure_ref_grads) = scalar_eval(&[x_arr, y_arr, z_arr], |v| {
        let (x, y, z) = (v[0], v[1], v[2]);
        (x * y + z.sqrt()).max_val(x.abs() - y) + x.min_val(y) * z
    });
    assert_lane_bit_exact("pure algebraic primal", pure_out.to_array(), pure_ref_val);
    assert_lane_bit_exact(
        "pure algebraic dx",
        pure_adj.gradient(x).to_array(),
        pure_ref_grads[0],
    );
    assert_lane_bit_exact(
        "pure algebraic dy",
        pure_adj.gradient(y).to_array(),
        pure_ref_grads[1],
    );
    assert_lane_bit_exact(
        "pure algebraic dz",
        pure_adj.gradient(z).to_array(),
        pure_ref_grads[2],
    );
}

#[test]
fn rejected_simd_addend_cannot_alias_the_product_slot() {
    let _guard = SimdTapeScope::guard_with_capacity(8);
    let x = SimdTapeScope::input_splat(1.5);
    SimdTapeScope::set_mark();
    let stale = x + 1.;
    SimdTapeScope::rewind_to_mark();
    assert!(std::panic::catch_unwind(|| x.mul_add(x, stale)).is_err());
    assert_eq!(SimdTapeScope::with_active(|t| t.len()), 1);
}

#[test]
fn saturated_tanh_preserves_small_lane_derivatives() {
    let _guard = SimdTapeScope::guard();
    let values = [-373., -20., -18., 0., 2., 19., 100., 360.];
    let input = SimdTapeScope::input_lanes(F64x8::from_array(values));
    let output = input.tanh();
    let slopes = SimdTapeScope::gradient_from(output)
        .gradient(input)
        .to_array();
    for (x, slope) in values.into_iter().zip(slopes) {
        let expected = x.cosh().recip().powi(2);
        assert!(slope > 0.0 && (slope - expected).abs() <= 5e-15 * expected + f64::from_bits(1));
    }
}

#[test]
fn nonlinear_transcendental_lane_parity_and_simd_real_trait() {
    // Span all approximation regimes of tanh (|x|<=0.6, mid, >20) and erfc (small, bridge, tail_a, tail_b).
    let x_arr = [-3.2, -1.5, -1.05, -0.35, 0.25, 1.15, 2.1, 4.5];
    let y_arr = [0.2, 0.65, 1.3, 2.1, 3.4, 5.2, 7.8, 12.5];

    let _guard = SimdTapeScope::guard();
    let x = SimdTapeScope::input_lanes(F64x8::from_array(x_arr));
    let y = SimdTapeScope::input_lanes(F64x8::from_array(y_arr));

    let out = (x * 0.4).exp()
        + y.ln()
        + y.sqrt()
        + x.sin() * y.cos()
        + x.tanh()
        + (x * 0.8).erfc()
        + x.norm_cdf()
        + x.norm_pdf()
        + (x * 0.5).powi(5)
        + y.powi(-3);
    let simd_adj = SimdTapeScope::gradient_from(out);

    let (ref_val, ref_grads) = scalar_eval(&[x_arr, y_arr], |v| {
        let (x, y) = (v[0], v[1]);
        (x * 0.4).exp()
            + y.ln()
            + y.sqrt()
            + x.sin() * y.cos()
            + x.tanh()
            + (x * 0.8).erfc()
            + x.norm_cdf()
            + x.norm_pdf()
            + (x * 0.5).powf(5.0)
            + y.powf(-3.0)
    });

    assert_lane_parity("transcendental primal", out.to_array(), ref_val, 1e-15);
    assert_lane_parity(
        "transcendental dx",
        simd_adj.gradient(x).to_array(),
        ref_grads[0],
        1e-15,
    );
    assert_lane_parity(
        "transcendental dy",
        simd_adj.gradient(y).to_array(),
        ref_grads[1],
        1e-15,
    );

    // Verify generic <S: SimdReal> dispatch works identically on TapeVar8 and F64x8.
    fn generic_simd_kernel<S: SimdReal + std::ops::Add<Output = S>>(a: S, b: S) -> S {
        a.select_ge_zero(b.ln().exp() + a.norm_cdf(), b.sqrt() + a.norm_pdf())
    }
    let simd_raw = generic_simd_kernel(F64x8::from_array(x_arr), F64x8::from_array(y_arr));
    let tape_out = generic_simd_kernel(x, y);
    assert_lane_bit_exact(
        "SimdReal generic vs raw F64x8",
        tape_out.to_array(),
        simd_raw.to_array(),
    );
    let (gen_ref, _) = scalar_eval(&[x_arr, y_arr], |v| {
        v[0].select_ge_zero(
            v[1].ln().exp() + v[0].norm_cdf(),
            v[1].sqrt() + v[0].norm_pdf(),
        )
    });
    assert_lane_parity(
        "SimdReal generic vs scalar",
        tape_out.to_array(),
        gen_ref,
        1e-15,
    );
}

#[test]
fn black_scholes_call_put_and_masked_singular_branches_zero_nan_bleed() {
    // Part 1: 8-lane Black-Scholes mixed call/put with select_ge_zero parity vs scalar TapeVar<f64>
    // and closed-form Greeks.
    let spots = [85.0, 95.0, 100.0, 105.0, 115.0, 90.0, 110.0, 125.0];
    let strikes = [100.0, 100.0, 100.0, 100.0, 100.0, 95.0, 105.0, 120.0];
    let rates = [0.03, 0.04, 0.05, 0.02, 0.06, 0.035, 0.045, 0.01];
    let vols = [0.18, 0.22, 0.25, 0.30, 0.15, 0.28, 0.20, 0.35];
    let expiries = [0.25, 0.5, 1.0, 1.5, 2.0, 0.75, 1.25, 0.5];
    let is_call = [1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0];

    let _guard = SimdTapeScope::guard();
    let s = SimdTapeScope::input_lanes(F64x8::from_array(spots));
    let k = SimdTapeScope::input_lanes(F64x8::from_array(strikes));
    let r = SimdTapeScope::input_lanes(F64x8::from_array(rates));
    let v = SimdTapeScope::input_lanes(F64x8::from_array(vols));
    let t = SimdTapeScope::input_lanes(F64x8::from_array(expiries));
    let cond_call = TapeVar8::from_array(is_call);

    let sqrt_t = t.sqrt();
    let sig_sqrt_t = v * sqrt_t;
    let d1 = ((s / k).ln() + (r + 0.5 * v * v) * t) / sig_sqrt_t;
    let d2 = d1 - sig_sqrt_t;
    let df = (-r * t).exp();
    let call = s * d1.norm_cdf() - k * df * d2.norm_cdf();
    let put = k * df * (-d2).norm_cdf() - s * (-d1).norm_cdf();
    let price = cond_call.select_ge_zero(call, put);

    let adj = SimdTapeScope::gradient_from(price);
    let (ref_price, ref_grads) = scalar_eval(&[spots, strikes, rates, vols, expiries], |vars| {
        let (s, k, r, v, t) = (vars[0], vars[1], vars[2], vars[3], vars[4]);
        let lane = spots.iter().position(|&x| x == s.val).unwrap();
        let sqrt_t = t.sqrt();
        let sig_sqrt_t = v * sqrt_t;
        let d1 = ((s / k).ln() + (r + 0.5 * v * v) * t) / sig_sqrt_t;
        let d2 = d1 - sig_sqrt_t;
        let df = (-r * t).exp();
        let call = s * d1.norm_cdf() - k * df * d2.norm_cdf();
        let put = k * df * (-d2).norm_cdf() - s * (-d1).norm_cdf();
        TapeVar::from_f64(is_call[lane]).select_ge_zero(call, put)
    });

    assert_lane_parity("BS price", price.to_array(), ref_price, 1e-15);
    assert_lane_parity("BS delta", adj.gradient(s).to_array(), ref_grads[0], 1e-15);
    assert_lane_parity("BS dK", adj.gradient(k).to_array(), ref_grads[1], 1e-15);
    assert_lane_parity("BS rho", adj.gradient(r).to_array(), ref_grads[2], 1e-15);
    assert_lane_parity("BS vega", adj.gradient(v).to_array(), ref_grads[3], 1e-15);
    assert_lane_parity("BS dT", adj.gradient(t).to_array(), ref_grads[4], 1e-15);

    // Part 2: Masked payoff with deliberately singular inactive branches (ln(x), 1/x, sqrt(x),
    // (ln(x)^2)/x, powi(-2)) where x <= 0 on inactive lanes and x is ALSO used in the active branch.
    let x_sing = [-2.5, 0.0, -0.75, 1.5, 2.25, -4.0, 3.0, 0.0];
    let y_sing = [1.2, 2.3, 3.4, 4.5, 5.6, 6.7, 7.8, 8.9];
    let x = SimdTapeScope::input_lanes(F64x8::from_array(x_sing));
    let y = SimdTapeScope::input_lanes(F64x8::from_array(y_sing));
    let cond = x - 0.5; // positive on lanes 3, 4, 6; negative on lanes 0, 1, 2, 5, 7 (where x <= 0)

    // pos_branch is singular (NaN / Inf primals AND NaN / Inf local partials) on lanes 0, 1, 2, 5, 7!
    let ln_x = x.ln();
    let pos_branch = ln_x + (1.0 / x) + x.sqrt() + (ln_x * ln_x) / x + x.powi(-2) + y * 0.5;
    // neg_branch is singular on lanes 3, 4, 6 (where 1.0 - x < 0, and x - 1.5 == 0 on lane 3)!
    let neg_sing_arg = 1.0 - x;
    let neg_branch =
        (neg_sing_arg - 0.5).select_ge_zero(x * 3.0 + y * y, neg_sing_arg.ln() + 1.0 / (x - 1.5));
    let masked_out = cond.select_ge_zero(pos_branch, neg_branch);
    assert!(masked_out.all_lanes_finite());

    let masked_adj = SimdTapeScope::gradient_from(masked_out);
    let (ref_mval, ref_mgrads) = scalar_eval(&[x_sing, y_sing], |vars| {
        let (x, y) = (vars[0], vars[1]);
        let cond = x - 0.5;
        if cond.val >= 0.0 {
            let ln_x = x.ln();
            ln_x + (1.0 / x) + x.sqrt() + (ln_x * ln_x) / x + x.powf(-2.0) + y * 0.5
        } else {
            x * 3.0 + y * y
        }
    });

    assert_lane_parity(
        "masked singular primal",
        masked_out.to_array(),
        ref_mval,
        1e-15,
    );
    assert_lane_parity(
        "masked singular dx (zero NaN bleed)",
        masked_adj.gradient(x).to_array(),
        ref_mgrads[0],
        1e-15,
    );
    assert_lane_parity(
        "masked singular dy (zero NaN bleed)",
        masked_adj.gradient(y).to_array(),
        ref_mgrads[1],
        1e-15,
    );

    // Part 3: Verify a genuinely ACTIVE singular lane propagates NaN on that lane ONLY,
    // without poisoning the other 7 finite lanes or an unselected branch.
    let active_x =
        SimdTapeScope::input_lanes(F64x8::from_array([-1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]));
    let active_y = SimdTapeScope::input_lanes(F64x8::splat(2.0));
    let active_cond = TapeVar8::from_array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]);
    let active_out = active_cond.select_ge_zero(active_x.sqrt(), active_y * 5.0);
    let active_adj = SimdTapeScope::gradient_from(active_out);
    let dx = active_adj.gradient(active_x).to_array();
    let dy = active_adj.gradient(active_y).to_array();
    assert!(dx[0].is_nan(), "active singular lane must remain NaN");
    for (lane, &val) in dx.iter().enumerate().skip(1) {
        assert!((val - 0.5 / (lane as f64 + 1.0).sqrt()).abs() < 1e-15);
    }
    // Inactive branch (active_y) must receive exact 0.0 on lane 0 too (no NaN * 0.0 bleed!).
    for (lane, &val) in dy.iter().enumerate() {
        assert_eq!(val, 0.0, "inactive branch lane {lane} bled {val}");
    }
}

#[test]
fn prefix_checkpointing_constant_memory_across_10000_batches_matches_scalar_aad() {
    const N_BATCHES: usize = 10_000;
    const S0: f64 = 100.0;
    const K: f64 = 102.0;
    const R: f64 = 0.045;
    const VOL: f64 = 0.22;
    const T: f64 = 1.25;

    // Deterministic Box-Muller-free bounded pseudo-normal generator via xorshift64 + trig.
    let batch_z = |batch: usize| -> [f64; 8] {
        let mut out = [0.0; 8];
        for (lane, slot) in out.iter_mut().enumerate() {
            let mut s = ((batch as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15))
                ^ ((lane as u64 + 1).wrapping_mul(0xbf58_476d_1ce4_e5b9));
            s ^= s >> 30;
            s = s.wrapping_mul(0xbf58_476d_1ce4_e5b9);
            s ^= s >> 27;
            s = s.wrapping_mul(0x94d0_49bb_1331_11eb);
            s ^= s >> 31;
            let u = ((s >> 11) as f64 + 0.5) * (1.0 / ((1u64 << 53) as f64));
            // Smooth inverse-CDF-like symmetric draw in ~[-3.2, 3.2].
            *slot = 2.0 * (u - 0.5) * (2.2 + 1.1 * (std::f64::consts::TAU * u).cos());
        }
        out
    };

    let _guard = SimdTapeScope::guard();
    let s0 = SimdTapeScope::input_splat(S0);
    let k = SimdTapeScope::input_splat(K);
    let r = SimdTapeScope::input_splat(R);
    let vol = SimdTapeScope::input_splat(VOL);
    let t = SimdTapeScope::input_splat(T);

    // Shared prefix computations evaluated once across all 80,000 paths.
    let df = (-r * t).exp();
    let drift = (r - 0.5 * vol * vol) * t;
    let vol_sqrt_t = vol * t.sqrt();

    SimdTapeScope::set_mark();
    let prefix_len = SimdTapeScope::with_active(|tape| tape.len());
    assert!(prefix_len > 5);

    let mut first_batch_len = None;
    let mut peak_len = 0usize;
    let mut cap_after_first = 0usize;
    let mut simd_pv_sum = 0.0;

    for batch in 0..N_BATCHES {
        let z = SimdTapeScope::input_lanes(F64x8::from_array(batch_z(batch)));
        let st = s0 * (drift + vol_sqrt_t * z).exp();
        let intrinsic = st - k;
        let payoff = intrinsic.select_ge_zero(intrinsic, TapeVar8::zero());
        let pv = df * payoff;
        simd_pv_sum += sum_simd_lanes(pv.val());

        let cur_len = SimdTapeScope::with_active(|tape| tape.len());
        let cur_cap = SimdTapeScope::with_active(|tape| tape.ops.capacity());
        if let Some(expected) = first_batch_len {
            assert_eq!(cur_len, expected, "batch {batch} changed tape length");
            assert_eq!(
                cur_cap, cap_after_first,
                "batch {batch} reallocated tape capacity"
            );
        } else {
            first_batch_len = Some(cur_len);
            cap_after_first = cur_cap;
        }
        peak_len = peak_len.max(cur_len);

        SimdTapeScope::propagate_to_mark(pv);
        SimdTapeScope::rewind_to_mark();
        assert_eq!(
            SimdTapeScope::with_active(|tape| tape.len()),
            prefix_len,
            "rewind_to_mark must restore exact prefix length"
        );
    }

    assert_eq!(peak_len, first_batch_len.unwrap());
    assert!(
        peak_len < prefix_len + 32,
        "peak tape len {peak_len} must stay O(prefix + batch), prefix={prefix_len}"
    );

    SimdTapeScope::propagate_mark_to_start();
    let simd_grads = [
        SimdTapeScope::reduce_lanes_to_f64(s0.idx),
        SimdTapeScope::reduce_lanes_to_f64(k.idx),
        SimdTapeScope::reduce_lanes_to_f64(r.idx),
        SimdTapeScope::reduce_lanes_to_f64(vol.idx),
        SimdTapeScope::reduce_lanes_to_f64(t.idx),
    ];

    // Scalar prefix-checkpointed reference over the exact same 80,000 paths.
    let _scalar_guard = TapeScope::guard();
    let sc_s0 = TapeScope::with_active(|tape| tape.input(S0));
    let sc_k = TapeScope::with_active(|tape| tape.input(K));
    let sc_r = TapeScope::with_active(|tape| tape.input(R));
    let sc_vol = TapeScope::with_active(|tape| tape.input(VOL));
    let sc_t = TapeScope::with_active(|tape| tape.input(T));
    let sc_df = (-sc_r * sc_t).exp();
    let sc_drift = (sc_r - TapeVar::from_f64(0.5) * sc_vol * sc_vol) * sc_t;
    let sc_vol_sqrt_t = sc_vol * sc_t.sqrt();
    TapeScope::set_mark();
    let sc_mark = TapeScope::with_active(|tape| tape.mark());
    let mut sc_adjoints = vec![0.0; sc_mark];
    let mut scalar_pv_sum = 0.0;

    for batch in 0..N_BATCHES {
        for z_val in batch_z(batch) {
            let st = sc_s0 * (sc_drift + sc_vol_sqrt_t * z_val).exp();
            let intrinsic = st - sc_k;
            let payoff = intrinsic.select_ge_zero(intrinsic, TapeVar::zero());
            let pv = sc_df * payoff;
            scalar_pv_sum += pv.val;
            TapeScope::with_active(|tape| {
                if pv.idx != CONST_IDX {
                    sc_adjoints.resize(tape.len(), 0.0);
                    sc_adjoints[pv.idx as usize] = 1.0;
                    tape.propagate_to_mark(&mut sc_adjoints);
                    sc_adjoints.truncate(sc_mark);
                }
                tape.rewind_to_mark();
            });
        }
    }
    TapeScope::with_active(|tape| tape.propagate_mark_to_start(&mut sc_adjoints));
    let scalar_grads = [
        sc_adjoints[sc_s0.idx as usize],
        sc_adjoints[sc_k.idx as usize],
        sc_adjoints[sc_r.idx as usize],
        sc_adjoints[sc_vol.idx as usize],
        sc_adjoints[sc_t.idx as usize],
    ];

    assert!(
        (simd_pv_sum - scalar_pv_sum).abs() <= 1e-11 * scalar_pv_sum.abs().max(1.0),
        "PV sum mismatch: simd={simd_pv_sum:.15e} scalar={scalar_pv_sum:.15e}"
    );
    for (name, sg, refg) in ["dS0", "dK", "dr", "dvol", "dT"]
        .into_iter()
        .zip(simd_grads)
        .zip(scalar_grads)
        .map(|((n, a), b)| (n, a, b))
    {
        let diff = (sg - refg).abs();
        let scale = refg.abs().max(1.0);
        assert!(
            diff <= 1e-11 * scale,
            "{name} mismatch over 80k paths: simd={sg:.15e} scalar={refg:.15e} diff={diff:.3e}"
        );
    }
}

#[test]
fn prefix_checkpointing_edge_cases_and_standalone_accumulator() {
    // Test standalone ArenaTape<F64x8> + SimdAdjointAccumulator with:
    // - prefix node returned directly as output (idx < mark)
    // - constant output (CONST_IDX)
    // - partial tail batch seed [1, 1, 1, 0, 0, 0, 0, 0] with singular padding lanes
    // - multiple outputs per batch
    let _guard = SimdTapeScope::guard();
    let x = SimdTapeScope::input_splat(2.0);
    let px = x * x; // prefix node: x^2 (d/dx = 2x = 4)
    SimdTapeScope::set_mark();

    // Batch 1: output IS prefix node px directly, plus constant output.
    SimdTapeScope::propagate_to_mark(px);
    SimdTapeScope::propagate_to_mark(TapeVar8::from_f64(42.0));
    SimdTapeScope::rewind_to_mark();

    // Batch 2: partial tail batch (only lanes 0..3 active; lanes 3..8 hit 1/0 and ln(-1)).
    let tail_z = SimdTapeScope::input_lanes(F64x8::from_array([
        1.0, 2.0, 3.0, 0.0, -1.0, -2.0, 0.0, -3.0,
    ]));
    let tail_out = px * tail_z.ln() + x / tail_z;
    let tail_seed = F64x8::from_array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
    SimdTapeScope::propagate_to_mark_with_seed(tail_out, tail_seed);
    SimdTapeScope::rewind_to_mark();

    SimdTapeScope::propagate_mark_to_start();
    let got_dx = SimdTapeScope::reduce_lanes_to_f64(x.idx);

    // Analytic:
    // Batch 1: 8 lanes * d(x^2)/dx = 8 * 4.0 = 32.0
    // Batch 2: lanes 0..3 with z in {1, 2, 3}: d(x^2 ln(z) + x/z)/dx = 2x ln(z) + 1/z
    let expected_dx = 32.0
        + [1.0_f64, 2.0, 3.0]
            .into_iter()
            .map(|z| 4.0 * z.ln() + 1.0 / z)
            .sum::<f64>();
    assert!(
        (got_dx - expected_dx).abs() < 1e-14,
        "got={got_dx:.16e} expected={expected_dx:.16e}"
    );

    // Standalone ArenaTape<F64x8> + SimdAdjointAccumulator without TLS scope.
    let mut tape = ArenaTape::<F64x8>::new();
    let a = tape.input_splat(3.0);
    let a2 = tape.record_binary(a.raw(), a.raw(), a.val() * a.val(), a.val(), a.val());
    tape.set_mark();
    let mut acc = SimdAdjointAccumulator::new();
    acc.reset_for_mark(&tape);
    for factor in [1.0, 2.0, 3.0] {
        let f = F64x8::splat(factor);
        let out = tape.record_unary(a2, a2.val * f, f);
        acc.propagate_to_mark(&tape, out);
        tape.rewind_to_mark();
    }
    acc.propagate_mark_to_start(&tape);
    // d/da sum_{f in {1,2,3}} f * a^2 = 6 * 2a = 36 per lane -> 288 across 8 lanes.
    assert_eq!(acc.reduce_lanes_to_f64(a.idx), 288.0);
    assert_eq!(acc.gradient_sum(a), 288.0);
    assert_eq!(acc.reduce_lanes_to_f64(CONST_IDX), 0.0);
}

#[test]
fn closing_a_suspended_simd_guard_preserves_the_active_tape() {
    let outer = SimdTapeScope::guard();
    let x = SimdTapeScope::input_splat(3.0);
    let middle = SimdTapeScope::guard();
    let inner = SimdTapeScope::guard();
    let y = SimdTapeScope::input_splat(2.0);
    SimdTapeScope::with_active(|_| drop(middle));
    assert_eq!(outer.stop().unwrap().tape_id, x.tape_id);
    let borrowed = SimdTapeScope::guard();
    SimdTapeScope::with_active(|_| drop(borrowed));
    assert_eq!(inner.stop().unwrap().tape_id, y.tape_id);
    assert!(SimdTapeScope::stop_recording().is_none());
}

#[test]
fn converting_a_simd_output_can_close_its_producing_scope() {
    struct Recorded(ql_ad::SimdTapeGuard, TapeVar8);
    impl From<Recorded> for TapeVar<F64x8> {
        fn from(Recorded(_guard, output): Recorded) -> Self {
            output.raw()
        }
    }

    let _outer = SimdTapeScope::guard();
    let x = SimdTapeScope::input_splat(1.);
    let inner = SimdTapeScope::guard();
    let y = SimdTapeScope::input_splat(2.);
    assert!(SimdTapeScope::try_gradient_from(Recorded(inner, y * y)).is_none());
    assert!(SimdTapeScope::try_gradient_from(x).is_some());
}

#[test]
fn failed_simd_callback_cannot_restore_a_discarded_mark() {
    let _guard = SimdTapeScope::guard();
    let old = SimdTapeScope::input_splat(1.0);
    SimdTapeScope::set_mark();
    let failed = SimdTapeScope::rollback_on_err(|| {
        SimdTapeScope::with_active(ArenaTape::clear);
        Err::<(), _>("cleared")
    });
    assert_eq!(failed, Err("cleared"));
    assert_eq!(SimdTapeScope::with_active(|t| (t.len(), t.mark())), (0, 0));
    SimdTapeScope::input_splat(2.0);
    assert!(SimdTapeScope::try_gradient_from(old).is_none());
}

#[test]
fn simd_tape_scope_rollback_on_err_nested_and_top_level_zero_leak() {
    // 1. Top-level rollback_on_err with no active SIMD tape does not panic.
    let no_tape: Result<(), &'static str> = SimdTapeScope::rollback_on_err(|| Err("no tape"));
    assert_eq!(no_tape, Err("no tape"));

    let guard = SimdTapeScope::guard();
    let x = SimdTapeScope::input_splat(2.0);
    let y = SimdTapeScope::input_splat(3.0);
    let base_len = SimdTapeScope::with_active(|t| t.len());
    assert_eq!(base_len, 2);

    // 2. Top-level Err restores exact tape.len() and mark().
    let res: Result<TapeVar8, &'static str> = SimdTapeScope::rollback_on_err(|| {
        let tmp = (x * y).exp() + x.ln();
        SimdTapeScope::set_mark();
        assert!(SimdTapeScope::with_active(|t| t.len()) > base_len);
        let _ = tmp.sin();
        Err("top-level failure")
    });
    assert!(res.is_err());
    assert_eq!(
        SimdTapeScope::with_active(|t| (t.len(), t.mark())),
        (base_len, 0)
    );

    // 3. Nested rollback_on_err: inner Err rolls back inner ops while preserving outer Ok ops.
    let outer_ok: Result<TapeVar8, &'static str> = SimdTapeScope::rollback_on_err(|| {
        let kept = x * y;
        let len_after_kept = SimdTapeScope::with_active(|t| t.len());
        assert_eq!(len_after_kept, base_len + 1);

        let inner_err: Result<TapeVar8, &'static str> = SimdTapeScope::rollback_on_err(|| {
            let _junk = kept.exp() + y.powi(4) + x.norm_cdf();
            assert!(SimdTapeScope::with_active(|t| t.len()) > len_after_kept);
            Err("inner failure")
        });
        assert!(inner_err.is_err());
        assert_eq!(
            SimdTapeScope::with_active(|t| t.len()),
            len_after_kept,
            "inner Err must restore exact pre-inner length"
        );
        Ok(kept + x)
    });
    let out = outer_ok.expect("outer should succeed");
    let len_after_outer_ok = SimdTapeScope::with_active(|t| t.len());
    assert_eq!(len_after_outer_ok, base_len + 2);
    let adj = SimdTapeScope::gradient_from(out);
    assert_lane_bit_exact("post-rollback dx", adj.gradient(x).to_array(), [4.0; 8]);
    assert_lane_bit_exact("post-rollback dy", adj.gradient(y).to_array(), [2.0; 8]);

    // 4. Nested rollback_on_err: inner Ok followed by outer Err rolls back BOTH inner and outer ops.
    let outer_err: Result<(), &'static str> = SimdTapeScope::rollback_on_err(|| {
        let a = x + y;
        let inner_ok: Result<TapeVar8, &'static str> =
            SimdTapeScope::rollback_on_err(|| Ok(a.exp() + a.tanh()));
        let _ = inner_ok?;
        assert!(SimdTapeScope::with_active(|t| t.len()) > len_after_outer_ok);
        Err("outer failure after inner ok")
    });
    assert!(outer_err.is_err());
    assert_eq!(
        SimdTapeScope::with_active(|t| t.len()),
        len_after_outer_ok,
        "outer Err must roll back both outer and inner recorded ops"
    );

    // 5. Prefix-checkpoint rollback preserves previously accumulated prefix adjoints.
    SimdTapeScope::set_mark();
    let mark_len = SimdTapeScope::with_active(|t| t.len());
    let b1 = x * 5.0;
    SimdTapeScope::propagate_to_mark(b1);
    SimdTapeScope::rewind_to_mark();
    let failed_batch: Result<(), &'static str> = SimdTapeScope::rollback_on_err(|| {
        let b2 = x * 100.0;
        SimdTapeScope::propagate_to_mark(b2);
        Err("abort batch 2")
    });
    assert!(failed_batch.is_err());
    let failed = std::panic::catch_unwind(|| {
        SimdTapeScope::rollback_on_err::<(), (), _>(|| {
            SimdTapeScope::propagate_to_mark(x * 100.0);
            SimdTapeScope::set_mark();
            panic!("batch failed");
        })
    });
    assert!(failed.is_err());
    assert_eq!(
        SimdTapeScope::with_active(|t| (t.len(), t.mark())),
        (mark_len, mark_len)
    );
    SimdTapeScope::propagate_mark_to_start();
    // Only batch 1 (5.0 * 8 lanes = 40.0) should remain accumulated.
    assert_eq!(SimdTapeScope::reduce_lanes_to_f64(x.idx), 40.0);

    // 6. Nested guard isolation and unwind restoration.
    let outer_id = SimdTapeScope::with_active(|t| t.tape_id);
    let panicked = std::panic::catch_unwind(|| {
        let _inner_guard = SimdTapeScope::guard();
        let inner_x = SimdTapeScope::input_splat(9.0);
        let _ = inner_x * inner_x;
        panic!("simulated panic inside nested guard");
    });
    assert!(panicked.is_err());
    assert_eq!(SimdTapeScope::with_active(|t| t.tape_id), outer_id);
    assert_eq!(SimdTapeScope::with_active(|t| t.len()), mark_len);

    let tape = guard.stop().expect("guard returns tape");
    assert_eq!(tape.len(), mark_len);
    assert!(SimdTapeScope::try_with_active(|t| t.len()).is_none());

    // 7. Default::default() on TapeVar and TapeVar8 must be constant (idx == CONST_IDX),
    //    never aliasing node 0 or panicking inside an active tape scope.
    let def_scalar = TapeVar::<f64>::default();
    assert_eq!(def_scalar.idx, CONST_IDX);
    assert_eq!(def_scalar.val, 0.0);
    let _sc_guard = TapeScope::guard();
    let x_sc = TapeScope::with_active(|t| t.input(3.0));
    let y_sc = def_scalar + x_sc * 2.0;
    let g_sc = TapeScope::gradient_from(y_sc);
    assert_eq!(g_sc.gradient(x_sc), 2.0);
    drop(_sc_guard);

    let def_simd = TapeVar8::default();
    assert_eq!(def_simd.idx, CONST_IDX);
    assert_eq!(def_simd.val.to_array(), [0.0; 8]);
    let _sm_guard = SimdTapeScope::guard();
    let x_sm = SimdTapeScope::input_splat(3.0);
    let y_sm = def_simd + x_sm * 2.0;
    let g_sm = SimdTapeScope::gradient_from(y_sm);
    assert_eq!(g_sm.reduce_lanes_to_f64(x_sm.idx), 16.0);
}

#[test]
fn simd_erfc_and_norm_cdf_bit_exact_parity_and_2ulp_bound_across_tails() {
    fn ulp_distance(a: f64, b: f64) -> u64 {
        if a == b {
            return 0;
        }
        assert!(
            a.is_finite() && b.is_finite() && a.is_sign_positive() == b.is_sign_positive(),
            "incomparable values: a={a:.17e}, b={b:.17e}"
        );
        a.to_bits().abs_diff(b.to_bits())
    }

    let mut samples = Vec::new();
    // Dense sweep across [-38.0, 38.0] covering all FDLIBM regimes and subnormal tails.
    for i in -760..=760 {
        samples.push(f64::from(i) * 0.05);
    }
    // Fine sweep across bridge [0.84, 1.26] and tail_a [1.25, 2.86].
    for i in 0..=400 {
        let v = 0.84 + f64::from(i) * 0.0051;
        samples.push(v);
        samples.push(-v);
    }
    // Dense sweep across subnormal tail |x| in [26.55, 27.29] and boundary transitions.
    for i in 0..=740 {
        let v = 26.55 + f64::from(i) * 0.001;
        samples.push(v);
        samples.push(-v);
    }
    samples.extend_from_slice(&[
        -0.0,
        0.0,
        1e-16,
        -1e-16,
        0.84375,
        -0.84375,
        1.25,
        -1.25,
        2.857,
        -2.857,
        26.54,
        26.55,
        26.87,
        27.2,
        27.29,
        28.0,
        -28.0,
        f64::NEG_INFINITY,
        f64::INFINITY,
        f64::NAN,
    ]);
    while samples.len() % 8 != 0 {
        samples.push(0.0);
    }

    let _guard = SimdTapeScope::guard();
    let mut max_erfc_ulp = 0_u64;
    let mut max_cdf_ulp = 0_u64;

    for &arr in samples.as_chunks::<8>().0 {
        let raw = F64x8::from_array(arr);
        let tv = SimdTapeScope::input_lanes(raw);

        let raw_erfc = <F64x8 as SimdReal>::erfc(raw);
        let tv_erfc = tv.erfc().val();
        let raw_cdf = <F64x8 as SimdReal>::norm_cdf(raw);
        let tv_cdf = tv.norm_cdf().val();

        for lane in 0..8 {
            let x = arr[lane];
            if x.is_nan() {
                assert!(raw_erfc[lane].is_nan() && tv_erfc[lane].is_nan());
                assert!(raw_cdf[lane].is_nan() && tv_cdf[lane].is_nan());
                continue;
            }
            assert_eq!(
                tv_erfc[lane].to_bits(),
                raw_erfc[lane].to_bits(),
                "TapeVar8 vs F64x8 erfc bit mismatch at x={x}"
            );
            assert_eq!(
                tv_cdf[lane].to_bits(),
                raw_cdf[lane].to_bits(),
                "TapeVar8 vs F64x8 norm_cdf bit mismatch at x={x}"
            );
            if x.is_finite() {
                let ref_erfc = libm::erfc(x);
                let ref_cdf = 0.5 * libm::erfc(-x * std::f64::consts::FRAC_1_SQRT_2);
                let u_erfc = ulp_distance(raw_erfc[lane], ref_erfc);
                let u_cdf = ulp_distance(raw_cdf[lane], ref_cdf);
                max_erfc_ulp = max_erfc_ulp.max(u_erfc);
                max_cdf_ulp = max_cdf_ulp.max(u_cdf);
                assert!(
                    u_erfc <= 2,
                    "erfc ULP={u_erfc} > 2 at x={x}: got={:.17e}, libm={ref_erfc:.17e}",
                    raw_erfc[lane]
                );
                assert!(
                    u_cdf <= 2,
                    "norm_cdf ULP={u_cdf} > 2 at x={x}: got={:.17e}, libm={ref_cdf:.17e}",
                    raw_cdf[lane]
                );
            } else {
                assert_eq!(raw_erfc[lane], libm::erfc(x));
                assert_eq!(
                    raw_cdf[lane],
                    0.5 * libm::erfc(-x * std::f64::consts::FRAC_1_SQRT_2)
                );
            }
        }
    }
    assert!(max_erfc_ulp <= 2 && max_cdf_ulp <= 2);
}

#[test]
fn simd_start_recording_inside_nested_guard_preserves_outer_guards_and_matches_scalar_scope() {
    let outer = SimdTapeScope::guard();
    let x = SimdTapeScope::input_splat(3.0);
    let x2 = x * x;
    SimdTapeScope::set_mark();
    SimdTapeScope::propagate_to_mark(x * 2.0);
    SimdTapeScope::rewind_to_mark();
    let outer_id = x.tape_id;
    let outer_len = SimdTapeScope::with_active(|t| t.len());

    // OOM guard creation leaves the active outer guard intact.
    assert!(std::panic::catch_unwind(|| SimdTapeScope::guard_with_capacity(usize::MAX)).is_err());
    assert_eq!(
        SimdTapeScope::with_active(|t| (t.tape_id, t.len(), t.mark())),
        (outer_id, outer_len, outer_len)
    );

    // Inner guard calling start_recording/rollback_on_err preserves outer suspended guard.
    {
        let inner = SimdTapeScope::guard();
        let _y = SimdTapeScope::input_splat(1.0);
        let failed = SimdTapeScope::rollback_on_err(|| {
            SimdTapeScope::start_recording_with_capacity(8);
            let _ = (
                SimdTapeScope::input_splat(2.0),
                SimdTapeScope::input_splat(3.0),
            );
            Err::<(), _>("replaced")
        });
        assert_eq!(failed, Err("replaced"));
        assert_eq!(SimdTapeScope::with_active(|t| (t.len(), t.mark())), (2, 0));
        let replaced = inner.stop().unwrap();
        assert_ne!(replaced.tape_id, outer_id);
        assert_eq!((replaced.len(), replaced.mark()), (2, 0));
    }

    // Outer tape, mark, and accumulated prefix adjoints are restored intact.
    assert_eq!(
        SimdTapeScope::with_active(|t| (t.tape_id, t.len(), t.mark())),
        (outer_id, outer_len, outer_len)
    );

    // Unwinding after inner start_recording still restores the outer guard.
    let unwound = std::panic::catch_unwind(|| {
        let _inner = SimdTapeScope::guard();
        SimdTapeScope::start_recording();
        let _ = SimdTapeScope::input_splat(7.0);
        panic!("inner failure after replacement");
    });
    assert!(unwound.is_err());
    assert_eq!(SimdTapeScope::with_active(|t| t.tape_id), outer_id);

    // Closing a suspended outer guard while an inner guard replaced its own tape returns the
    // outer tape without disturbing the inner replacement.
    {
        let inner = SimdTapeScope::guard();
        SimdTapeScope::start_recording();
        let w = SimdTapeScope::input_splat(5.0);
        let outer_tape = outer.stop().unwrap();
        assert_eq!(outer_tape.tape_id, outer_id);
        assert_eq!(outer_tape.gradient_from(x2).gradient_sum(x), 48.0);
        assert_eq!(SimdTapeScope::with_active(|t| t.tape_id), w.tape_id);
        drop(inner);
    }
    assert!(SimdTapeScope::stop_recording().is_none());

    // Reentrant start_recording / stop_recording inside with_active panics cleanly without
    // corrupting the active SIMD tape.
    let guard = SimdTapeScope::guard();
    let keep = SimdTapeScope::input_splat(4.0);
    let reentrant_start = std::panic::catch_unwind(|| {
        SimdTapeScope::with_active(|_| {
            SimdTapeScope::start_recording();
        });
    });
    assert!(reentrant_start.is_err());
    let reentrant_stop = std::panic::catch_unwind(|| {
        SimdTapeScope::with_active(|_| {
            let _ = SimdTapeScope::stop_recording();
        });
    });
    assert!(reentrant_stop.is_err());
    assert_eq!(
        SimdTapeScope::gradient_from(keep * keep).gradient_sum(keep),
        64.0
    );
    assert_eq!(guard.stop().unwrap().tape_id, keep.tape_id);
    assert!(SimdTapeScope::stop_recording().is_none());
}
