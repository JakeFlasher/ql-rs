use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

struct CountingAllocator;
thread_local! { static ALLOCATION_COUNT: Cell<Option<usize>> = const { Cell::new(None) }; }
#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOCATION_COUNT.with(|c| {
            if let Some(n) = c.get() {
                c.set(Some(n + 1));
            }
        });
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe {
            System.dealloc(ptr, layout);
        }
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        ALLOCATION_COUNT.with(|c| {
            if let Some(n) = c.get() {
                c.set(Some(n + 1));
            }
        });
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

use ql_xva::{Chebyshev3DEval, ChebyshevTensor3D};

fn bucket_model(
    convention: ql_xva::BucketedCurvatureConventionV14,
) -> ql_xva::CheckedBucketedVegaCurvatureImModel {
    ql_xva::CheckedBucketedVegaCurvatureImModel::new(ql_xva::BucketedVegaCurvatureImSpecV14 {
        parameter_version: "test".into(),
        factors: vec![ql_xva::BucketedVegaFactorV14 {
            id: "v".into(),
            risk_class: ql_xva::SimmRiskClass::Equity,
            bucket_id: "b".into(),
            underlying_id: "u".into(),
            expiry_days: 365.0,
            underlying_tenor_years: 1.0,
            unit: ql_xva::BucketedVolQuoteUnitV14::DecimalNormal,
            risk_weight: 1.0,
            concentration_group: 0,
        }],
        concentration_thresholds: vec![1.0],
        within_bucket_correlations: vec![vec![vec![1.0]]],
        between_bucket_correlations: vec![vec![1.0]],
        curvature_within_bucket_correlations: vec![vec![vec![1.0]]],
        curvature_between_bucket_correlations: vec![vec![1.0]],
        curvature_convention: convention,
    })
    .unwrap()
}

#[test]
fn w14_bucketed_registry_psd_kink_scope_and_conventions() {
    use ql_ad::{Dual, Dual2};
    use ql_xva::{
        BucketedCurvatureConventionV14 as C, BucketedCurvatureRepricingV14, BucketedVegaInputV14,
        MarginDerivativeScope,
    };
    let mut bad = bucket_model(C::VegaMappedProxy).spec().clone();
    bad.within_bucket_correlations[0][0][0] = 1.1;
    assert!(ql_xva::CheckedBucketedVegaCurvatureImModel::new(bad).is_err());
    let v = vec![BucketedVegaInputV14 {
        factor_id: "v".into(),
        volatility: 1.0,
        cash_vega_per_unit_vol: 1.0,
    }];
    let kink = bucket_model(C::VegaMappedProxy)
        .evaluate(0.0, &v, None, MarginDerivativeScope::FixedPrimitiveInputs)
        .unwrap();
    assert!(kink.non_differentiable);
    let dual_v = vec![BucketedVegaInputV14 {
        factor_id: "v".into(),
        volatility: Dual::<1>::variable(1.0, 0),
        cash_vega_per_unit_vol: Dual::<1>::from_value(1.0),
    }];
    assert!(
        bucket_model(C::VegaMappedProxy)
            .evaluate(
                Dual::<1>::from_value(0.0),
                &dual_v,
                None,
                MarginDerivativeScope::QuoteRedefinedMargin
            )
            .is_err()
    );
    let dual2_v = vec![BucketedVegaInputV14 {
        factor_id: "v".into(),
        volatility: Dual2::<1>::variable(1.0, 0),
        cash_vega_per_unit_vol: Dual2::<1>::from_value(1.0),
    }];
    assert!(
        bucket_model(C::VegaMappedProxy)
            .evaluate(
                Dual2::<1>::from_value(0.0),
                &dual2_v,
                None,
                MarginDerivativeScope::QuoteRedefinedMargin
            )
            .is_err()
    );
    let repricing = vec![BucketedCurvatureRepricingV14 {
        factor_id: "v".into(),
        base_value: 1.0,
        up_value: 2.0,
        down_value: 0.0,
    }];
    let mapped = bucket_model(C::VegaMappedProxy)
        .evaluate(0.0, &v, None, MarginDerivativeScope::FixedPrimitiveInputs)
        .unwrap();
    let symmetric = bucket_model(C::SymmetricRepricingProxy)
        .evaluate(
            0.0,
            &v,
            Some(&repricing),
            MarginDerivativeScope::FixedPrimitiveInputs,
        )
        .unwrap();
    assert_ne!(mapped.curvature_margin, symmetric.curvature_margin);
}

fn polynomial(x: f64, z: f64, y: f64) -> Chebyshev3DEval {
    Chebyshev3DEval {
        value: 2.0 + 3.0 * x - 4.0 * z + 5.0 * y + 2.0 * x * x + 0.7 * x.powi(3) + 1.2 * x * z
            - 0.8 * x * y
            + 0.5 * x * z * y
            + 0.3 * x * x * z * z
            + 0.4 * y * y * z,
        dv_dx: 3.0 + 4.0 * x + 2.1 * x * x + 1.2 * z - 0.8 * y + 0.5 * z * y + 0.6 * x * z * z,
        d2v_dx2: 4.0 + 4.2 * x + 0.6 * z * z,
        dv_dz: -4.0 + 1.2 * x + 0.5 * x * y + 0.6 * x * x * z + 0.4 * y * y,
        dv_dy: 5.0 - 0.8 * x + 0.5 * x * z + 0.8 * y * z,
        d2v_dxz: 1.2 + 0.5 * y + 1.2 * x * z,
        d2v_dxy: -0.8 + 0.5 * z,
    }
}

fn channels(e: Chebyshev3DEval) -> [f64; 7] {
    [
        e.value, e.dv_dx, e.d2v_dx2, e.dv_dz, e.dv_dy, e.d2v_dxz, e.d2v_dxy,
    ]
}

#[test]
fn anisotropic_polynomial_values_and_all_derivatives() {
    let bounds = [(-2.0, 3.0), (-0.3, 0.2), (-1.0, 2.0)];
    let nodes = ChebyshevTensor3D::nodes(3, 2, 2, bounds).unwrap();
    let mut values = Vec::new();
    for &x in &nodes[0] {
        for &z in &nodes[1] {
            for &y in &nodes[2] {
                values.push(polynomial(x, z, y).value);
            }
        }
    }
    let from = ChebyshevTensor3D::from_values(3, 2, 2, bounds, values).unwrap();
    let fit = ChebyshevTensor3D::fit(3, 2, 2, bounds, |x, z, y| polynomial(x, z, y).value).unwrap();
    assert_eq!(from, fit);
    assert_eq!(fit.degrees(), [3, 2, 2]);
    assert_eq!(fit.bounds(), bounds);
    assert_eq!(fit.coefficient_count(), 36);
    for x in [-2.0, -1.23, 0.0, 2.71, 3.0] {
        for z in [-0.3, -0.13, 0.0, 0.2] {
            for y in [-1.0, 0.27, 1.91, 2.0] {
                let actual = fit.eval_with_derivatives(x, z, y);
                assert_eq!(fit.eval(x, z, y), actual.value);
                for (a, b) in channels(actual)
                    .into_iter()
                    .zip(channels(polynomial(x, z, y)))
                {
                    assert!((a - b).abs() < 3e-11, "{x} {z} {y}: {a} != {b}");
                }
            }
        }
    }
}

#[test]
fn every_combination_of_collapsed_axes_is_constant_in_that_axis() {
    for mask in 0..8 {
        let degrees: [usize; 3] = std::array::from_fn(|d| if mask & (1 << d) != 0 { 0 } else { 2 });
        let bounds = std::array::from_fn(|d| {
            if degrees[d] == 0 {
                (0.25, 0.25)
            } else {
                (-1.0, 1.0)
            }
        });
        let [nx, nz, ny] = degrees;
        let fit = ChebyshevTensor3D::fit(nx, nz, ny, bounds, |x, z, y| {
            x * x + 2.0 * z + 3.0 * y + x * z + x * y
        })
        .unwrap();
        let c: [f64; 3] = std::array::from_fn(|d| if degrees[d] == 0 { 0.25 } else { 0.13 });
        let e = fit.eval_with_derivatives(c[0], c[1], c[2]);
        assert!(
            (e.value - (c[0] * c[0] + 2.0 * c[1] + 3.0 * c[2] + c[0] * c[1] + c[0] * c[2])).abs()
                < 1e-13
        );
        assert!(
            (e.dv_dx
                - if nx == 0 {
                    0.0
                } else {
                    2.0 * c[0] + c[1] + c[2]
                })
            .abs()
                < 1e-13
        );
        assert!((e.d2v_dx2 - if nx == 0 { 0.0 } else { 2.0 }).abs() < 1e-13);
        assert!((e.dv_dz - if nz == 0 { 0.0 } else { 2.0 + c[0] }).abs() < 1e-13);
        assert!((e.dv_dy - if ny == 0 { 0.0 } else { 3.0 + c[0] }).abs() < 1e-13);
        assert!((e.d2v_dxz - if nx * nz == 0 { 0.0 } else { 1.0 }).abs() < 1e-13);
        assert!((e.d2v_dxy - if nx * ny == 0 { 0.0 } else { 1.0 }).abs() < 1e-13);
        for d in 0..3 {
            if degrees[d] == 0 {
                let mut outside = c;
                outside[d] += 1e-8;
                assert!(fit.eval(outside[0], outside[1], outside[2]).is_nan());
            }
        }
    }
    // A chosen degree-zero approximation over a genuine interval is different
    // from a physically collapsed axis; its one node is the midpoint.
    let bounds = [(-1.0, 3.0), (-2.0, 4.0), (2.0, 6.0)];
    assert_eq!(
        ChebyshevTensor3D::nodes(0, 0, 0, bounds).unwrap(),
        [vec![1.0], vec![1.0], vec![4.0]]
    );
    let c = ChebyshevTensor3D::fit(0, 0, 0, bounds, |x, z, y| x + z + y).unwrap();
    assert_eq!(
        channels(c.eval_with_derivatives(3.0, -2.0, 2.0)),
        [6.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    );
}

#[test]
fn shape_data_and_query_validation_do_not_extrapolate_or_inflate_axes() {
    let bounds = [(0.0, 1.0); 3];
    for bad in [
        [(1.0, 0.0); 3],
        [(0.0, f64::INFINITY); 3],
        [(f64::NAN, 1.0); 3],
        [(0.0, 0.0); 3],
    ] {
        assert!(ChebyshevTensor3D::nodes(1, 1, 1, bad).is_err());
    }
    assert!(ChebyshevTensor3D::nodes(usize::MAX, 0, 0, bounds).is_err());
    assert!(ChebyshevTensor3D::nodes(256, 256, 256, bounds).is_err());
    assert!(ChebyshevTensor3D::from_values(1, 1, 1, bounds, vec![0.0; 7]).is_err());
    assert!(ChebyshevTensor3D::from_values(1, 1, 1, bounds, vec![f64::NAN; 8]).is_err());
    let fit = ChebyshevTensor3D::fit(1, 1, 1, bounds, |x, z, y| x + z + y).unwrap();
    for point in [
        [-1e-12, 0.0, 0.0],
        [0.0, 1.0 + 1e-12, 0.0],
        [0.0, 0.0, f64::NAN],
    ] {
        assert!(!fit.contains(point[0], point[1], point[2]));
        assert!(
            channels(fit.eval_with_derivatives(point[0], point[1], point[2]))
                .iter()
                .all(|v| v.is_nan())
        );
    }
}

#[test]
fn smooth_nonpolynomial_refines_in_three_dimensions() {
    let bounds = [(-1.0, 1.0), (-0.3, 0.3), (-0.5, 0.5)];
    let f = |x: f64, z: f64, y: f64| (0.3 * x + 0.8 * z - 0.5 * y).exp();
    let coarse = ChebyshevTensor3D::fit(2, 2, 2, bounds, f).unwrap();
    let fine = ChebyshevTensor3D::fit(8, 6, 7, bounds, f).unwrap();
    let p = (0.37, -0.11, 0.23);
    let e = fine.eval_with_derivatives(p.0, p.1, p.2);
    let v = f(p.0, p.1, p.2);
    assert!((e.value - v).abs() < (coarse.eval(p.0, p.1, p.2) - v).abs() * 1e-5);
    for (a, b) in
        channels(e)
            .into_iter()
            .zip([v, 0.3 * v, 0.09 * v, 0.8 * v, -0.5 * v, 0.24 * v, -0.15 * v])
    {
        assert!((a - b).abs() < 1e-8, "{a} != {b}");
    }
}

#[test]
fn value_only_clenshaw_matches_channels_and_rejects_unrepresentable_axes() {
    let bounds = [(-2.0, 3.0), (-0.3, 0.2), (-1.0, 2.0)];
    for degrees in [[3, 2, 2], [0, 2, 2], [3, 0, 2], [3, 2, 0], [0, 0, 0]] {
        let [a, b, c] = degrees;
        let tensor =
            ChebyshevTensor3D::fit(a, b, c, bounds, |x, z, y| polynomial(x, z, y).value).unwrap();
        for p in [[-2.0, -0.3, -1.0], [0.37, -0.1, 0.4], [3.0, 0.2, 2.0]] {
            assert!(
                (tensor.eval_value_clenshaw(p[0], p[1], p[2]) - tensor.eval(p[0], p[1], p[2]))
                    .abs()
                    < 1e-12
            );
        }
        assert!(tensor.eval_value_clenshaw(f64::NAN, 0.0, 0.0).is_nan());
        assert!(tensor.eval_value_clenshaw(4.0, 0.0, 0.0).is_nan());
    }
    let narrow = [(0.0, 1e-160), (0.0, 0.0), (0.0, 0.0)];
    // Active unrepresentable derivative scales are rejected even for constant data.
    assert!(ChebyshevTensor3D::fit(2, 0, 0, narrow, |_, _, _| 1.0).is_err());
    assert!(ChebyshevTensor3D::fit(2, 0, 0, narrow, |x, _, _| x / 1e-160).is_err());
    let constant = ChebyshevTensor3D::fit(0, 0, 0, narrow, |_, _, _| 1.0).unwrap();
    assert_eq!(
        channels(constant.eval_with_derivatives(0.0, 0.0, 0.0)),
        [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    );
    assert_eq!(constant.eval_value_clenshaw(0.0, 0.0, 0.0), 1.0);
}

#[test]
fn value_only_contraction_allocates_nothing() {
    let tensor =
        ChebyshevTensor3D::fit(7, 5, 6, [(-1.0, 1.0); 3], |x, z, y| (x + z + y).exp()).unwrap();
    ALLOCATION_COUNT.with(|c| c.set(Some(0)));
    for i in 0..100 {
        std::hint::black_box(tensor.eval_value_clenshaw(
            std::hint::black_box(i as f64 / 100.0),
            0.13,
            -0.27,
        ));
    }
    let allocations = ALLOCATION_COUNT.with(|c| c.replace(None).unwrap());
    assert_eq!(allocations, 0);
}

#[test]
fn fused_clenshaw_gradients_are_allocation_free_through_degree_256() {
    for degrees in [[3, 2, 2], [32, 2, 1], [256, 2, 1]] {
        let bounds = [(-2.0, 3.0), (-0.3, 0.2), (-1.0, 2.0)];
        let [nx, nz, ny] = degrees;
        let f = |x: f64, z: f64, y: f64| 2.0 + x * x + x * z + x * y + z * y + z * z;
        let tensor = ChebyshevTensor3D::fit(nx, nz, ny, bounds, f).unwrap();
        for x in [-2.0, -0.7, 3.0] {
            let [z, y] = [0.07, 0.37];
            ALLOCATION_COUNT.with(|c| c.set(Some(0)));
            let result = tensor.eval_clenshaw(std::hint::black_box([x, z, y]));
            let allocations = ALLOCATION_COUNT.with(|c| c.replace(None).unwrap());
            assert_eq!(allocations, 0);
            let expected = [2.0 * x + z + y, x + y + 2.0 * z, x + z];
            let old = tensor.eval_with_derivatives(x, z, y);
            assert!((result.value - f(x, z, y)).abs() < 1e-11);
            assert!((result.value - tensor.eval_value_clenshaw(x, z, y)).abs() < 1e-12);
            for ((a, b), c) in result
                .gradient
                .into_iter()
                .zip(expected)
                .zip([old.dv_dx, old.dv_dz, old.dv_dy])
            {
                // High-degree endpoint differentiation amplifies DCT rounding by n^2.
                let tolerance = 2e-12 * (nx as f64).powi(2).max(1.0);
                assert!((a - b).abs() < tolerance, "degree={nx}: {a} != {b}");
                assert!((a - c).abs() < tolerance);
            }
        }
    }
    let tensor = ChebyshevTensor3D::fit(
        2,
        0,
        0,
        [(0.0, 1e-50), (0.0, 0.0), (0.0, 0.0)],
        |x, _, _| (x / 1e-50).powi(2),
    )
    .unwrap();
    let v = tensor.eval_clenshaw([0.3e-50, 0.0, 0.0]);
    assert!((v.value - 0.09).abs() < 1e-15);
    assert!((v.gradient[0] * 1e-50 - 0.6).abs() < 1e-14);
    assert_eq!(&v.gradient[1..], &[0.0, 0.0]);
    assert!(
        tensor
            .eval_clenshaw([f64::NAN, 0.0, 0.0])
            .gradient
            .iter()
            .all(|x| x.is_nan())
    );
}

#[test]
fn collapsed_legacy_axes_are_constant_and_reject_nonconstant_coefficients() {
    use ql_xva::{ChebyshevInterpolant1D, ChebyshevTensor2D};
    let mut one = ChebyshevInterpolant1D::from_fn(1.0, 1.0, 5, |_| 7.0);
    assert_eq!(one.eval_clenshaw(1.0), 7.0);
    assert_eq!(one.eval_barycentric(1.0), 7.0);
    one.coeffs.push(0.1);
    assert!(one.eval_clenshaw(1.0).is_nan());
    assert!(one.eval_barycentric(1.0).is_nan());
    for collapse_x in [false, true] {
        let (ax, bx, ay, by) = if collapse_x {
            (1.0, 1.0, -2.0, 2.0)
        } else {
            (-2.0, 2.0, 1.0, 1.0)
        };
        let mut two = ChebyshevTensor2D::from_fn(ax, bx, ay, by, 4, |x, y| x * x + 2.0 * y * y);
        let (x, y) = if collapse_x { (1.0, 0.3) } else { (0.3, 1.0) };
        assert!((two.eval_clenshaw(x, y) - (x * x + 2.0 * y * y)).abs() < 1e-13);
        assert!((two.eval_barycentric(x, y) - (x * x + 2.0 * y * y)).abs() < 1e-13);
        if collapse_x {
            two.coeffs.push(vec![1.0; two.coeffs[0].len()]);
        } else {
            two.coeffs[0].push(1.0);
        }
        assert!(two.eval_clenshaw(x, y).is_nan());
        assert!(two.eval_barycentric(x, y).is_nan());
    }
}

#[test]
fn malformed_legacy_chebyshev_storage_is_rejected_without_panics() {
    let constant = ql_xva::ChebyshevTensor2D::from_fn(0.0, 1e-100, 0.0, 1e-100, 0, |_, _| 7.0);
    assert_eq!(constant.eval_clenshaw(f64::MAX, f64::MAX), 7.0);
    let one = ql_xva::ChebyshevInterpolant1D::from_fn(1.0, 1.0, 0, |_| 7.0);
    assert!(one.eval_clenshaw(f64::NAN).is_nan());
    let large = ql_xva::ChebyshevInterpolant1D::from_fn(1e308, 1e308, 0, |x| x);
    assert_eq!(large.eval_clenshaw(1e308), 1e308);
    for field in 0..4 {
        let mut bad = one.clone();
        match field {
            0 => bad.coeffs.clear(),
            1 => bad.nodes.clear(),
            2 => bad.weights.clear(),
            _ => bad.values.clear(),
        }
        assert!(bad.eval_clenshaw(1.0).is_nan());
        assert!(bad.eval_barycentric(1.0).is_nan());
    }
    let two = ql_xva::ChebyshevTensor2D::from_fn(0.0, 1.0, 0.0, 1.0, 2, |x, y| x * y);
    for field in 0..4 {
        let mut bad = two.clone();
        match field {
            0 => bad.coeffs.clear(),
            1 => bad.coeffs[0].clear(),
            2 => bad.values.clear(),
            _ => bad.y.nodes.clear(),
        }
        assert!(bad.eval_clenshaw(0.5, 0.5).is_nan());
        assert!(bad.eval_barycentric(0.5, 0.5).is_nan());
    }
}

#[test]
fn w8_barycentric_node_hits_are_scale_invariant() {
    use ql_xva::{ChebyshevInterpolant1D, ChebyshevTensor2D};
    for (a, width) in [(0.0, 1e-16), (0.0, 1e-310), (1.0, 1e-12), (-2e12, 1e6)] {
        let b = a + width;
        let width = b - a;
        let p = ChebyshevInterpolant1D::from_fn(a, b, 2, |x| (x - a) / width);
        for x in [a, b, a + 0.5 * width, a.next_up(), b.next_down()] {
            let exact = (x - a) / width;
            assert!(
                (p.eval_barycentric(x) - exact).abs() < 2e-14,
                "a={a} b={b} x={x}"
            );
        }
        for (&x, &v) in p.nodes.iter().zip(&p.values) {
            assert_eq!(p.eval_barycentric(x), v);
        }
    }
    let t = ChebyshevTensor2D::from_fn(0.0, 1e-16, -1e-16, 1e-16, 2, |x, y| {
        (x / 1e-16) * (y / 1e-16)
    });
    assert!((t.eval_barycentric(0.5e-16, 0.3e-16) - 0.15).abs() < 1e-14);
}

#[test]
fn w8_full_jet_polynomial_and_all_high_mode_axis_permutations() {
    let bounds = [(-2.0, 3.0), (-0.3, 0.2), (-1.0, 2.0)];
    let t = ChebyshevTensor3D::fit(3, 2, 2, bounds, |x, z, y| polynomial(x, z, y).value).unwrap();
    for [x, z, y] in [[-2.0, -0.3, -1.0], [3.0, 0.2, 2.0], [0.13, -0.07, 0.2]] {
        let e = polynomial(x, z, y);
        ALLOCATION_COUNT.with(|c| c.set(Some(0)));
        let j = t.eval_jet_clenshaw([x, z, y]);
        assert_eq!(ALLOCATION_COUNT.with(|c| c.take().unwrap()), 0);
        let expected = [
            e.d2v_dx2,
            e.d2v_dxz,
            e.d2v_dxy,
            0.6 * x * x,
            0.5 * x + 0.8 * y,
            0.8 * z,
        ];
        for (a, b) in j.hessian_upper.into_iter().zip(expected) {
            assert!((a - b).abs() < 1e-10, "{a} != {b}");
        }
        for (a, b) in j.gradient.into_iter().zip([e.dv_dx, e.dv_dz, e.dv_dy]) {
            assert!((a - b).abs() < 1e-11);
        }
    }
    fn mode(n: usize, u: f64) -> [f64; 3] {
        let mut a = [1.0, 0.0, 0.0];
        let mut b = [u, 1.0, 0.0];
        for _ in 2..=n {
            let c = [
                2.0 * u * b[0] - a[0],
                2.0 * b[0] + 2.0 * u * b[1] - a[1],
                4.0 * b[1] + 2.0 * u * b[2] - a[2],
            ];
            a = b;
            b = c;
        }
        b
    }
    for n in [32, 256] {
        for axis in 0..3 {
            let mut degrees = [1; 3];
            degrees[axis] = n;
            let t = ChebyshevTensor3D::fit(
                degrees[0],
                degrees[1],
                degrees[2],
                [(-1.0, 1.0); 3],
                |x, z, y| {
                    let q = [x, z, y];
                    mode(n, q[axis])[0] * (1.0 + q[(axis + 1) % 3]) * (1.0 + q[(axis + 2) % 3])
                },
            )
            .unwrap();
            for u in [-1.0, -0.013, 0.4, 1.0] {
                let mut q = [0.17, 0.23, -0.29];
                q[axis] = u;
                let m = mode(n, u);
                let a = (axis + 1) % 3;
                let b = (axis + 2) % 3;
                let v = t.eval_jet_clenshaw(q);
                for (k, (i, j)) in [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)]
                    .into_iter()
                    .enumerate()
                {
                    let exact = if i == axis && j == axis {
                        m[2] * (1.0 + q[a]) * (1.0 + q[b])
                    } else if i == j {
                        0.0
                    } else if i == axis || j == axis {
                        m[1] * (1.0 + q[3 - i - j])
                    } else {
                        m[0]
                    };
                    // DCT coefficient rounding is amplified by n^4 at endpoints for pure second derivatives.
                    let tolerance = if i == axis && j == axis {
                        3e-12 * (n as f64).powi(4)
                    } else {
                        3e-12 * (n as f64).powi(2)
                    };
                    assert!(
                        (v.hessian_upper[k] - exact).abs() < tolerance,
                        "n={n} axis={axis} u={u}: {} vs {exact}",
                        v.hessian_upper[k]
                    );
                }
            }
        }
    }
    let t = ChebyshevTensor3D::fit(0, 2, 0, [(0.0, 0.0), (-1.0, 1.0), (1.0, 1.0)], |_, z, _| {
        z * z
    })
    .unwrap();
    assert_eq!(
        t.eval_jet_clenshaw([0.0, 0.25, 1.0]).hessian_upper,
        [0.0, 0.0, 0.0, 2.0, 0.0, 0.0]
    );
    assert!(
        t.eval_jet_clenshaw([1.0, 0.25, 1.0])
            .hessian_upper
            .iter()
            .all(|x| x.is_nan())
    );
}

#[test]
fn w10_third_jet_monomials_endpoints_domains_and_zero_allocations() {
    const MULTI: [[usize; 3]; 20] = [
        [0, 0, 0],
        [1, 0, 0],
        [0, 1, 0],
        [0, 0, 1],
        [2, 0, 0],
        [1, 1, 0],
        [1, 0, 1],
        [0, 2, 0],
        [0, 1, 1],
        [0, 0, 2],
        [3, 0, 0],
        [2, 1, 0],
        [2, 0, 1],
        [1, 2, 0],
        [1, 1, 1],
        [1, 0, 2],
        [0, 3, 0],
        [0, 2, 1],
        [0, 1, 2],
        [0, 0, 3],
    ];
    let flatten = |j: ql_xva::ChebyshevJet3DOrder3| {
        let mut v = vec![j.value];
        v.extend(j.gradient);
        v.extend(j.hessian_upper);
        v.extend(j.third_upper);
        v
    };
    let bounds = [(-0.7, 1.3), (-0.2, 0.8), (-1.6, 0.6)];
    let q = [0.31, 0.17, -0.43];
    for a in 0..=4usize {
        for b in 0..=4usize {
            for c in 0..=4usize {
                let powers = [a, b, c];
                let t = ChebyshevTensor3D::fit(a, b, c, bounds, |x, z, y| {
                    x.powi(a as i32) * z.powi(b as i32) * y.powi(c as i32)
                })
                .unwrap();
                let jet = t.eval_jet3_clenshaw(q);
                for (actual, m) in flatten(jet).into_iter().zip(MULTI) {
                    let exact = (0..3)
                        .map(|d| {
                            if m[d] > powers[d] {
                                0.0
                            } else {
                                (0..m[d]).fold(1.0, |v, i| v * (powers[d] - i) as f64)
                                    * q[d].powi((powers[d] - m[d]) as i32)
                            }
                        })
                        .product::<f64>();
                    assert!(
                        (actual - exact).abs() <= 5e-11 * (1.0 + exact.abs()),
                        "{powers:?} {m:?}: {actual} vs {exact}"
                    );
                }
                let old = t.eval_jet_clenshaw(q);
                assert!((old.value - jet.value).abs() < 1e-12);
                for (a, b) in old
                    .gradient
                    .iter()
                    .chain(&old.hessian_upper)
                    .zip(jet.gradient.iter().chain(&jet.hessian_upper))
                {
                    assert!((a - b).abs() < 1e-10);
                }
            }
        }
    }
    for axis in 0..3 {
        let mut degrees = [0; 3];
        degrees[axis] = 256;
        let t = ChebyshevTensor3D::fit(
            degrees[0],
            degrees[1],
            degrees[2],
            [(-1.0, 1.0); 3],
            |x, z, y| (256.0 * [x, z, y][axis].acos()).cos(),
        )
        .unwrap();
        for sign in [-1.0, 1.0] {
            let mut q = [0.0; 3];
            q[axis] = sign;
            let j = t.eval_jet3_clenshaw(q);
            let exact = 65536.0 * 65535.0 * 65532.0 / 15.0;
            assert!((j.third_upper[[0, 6, 9][axis]] / exact - sign).abs() < 5e-10);
        }
        ALLOCATION_COUNT.with(|c| c.set(Some(0)));
        for _ in 0..16 {
            std::hint::black_box(t.eval_jet3_clenshaw([0.1, 0.2, 0.3]));
        }
        assert_eq!(ALLOCATION_COUNT.with(|c| c.replace(None)), Some(0));
    }
    for mask in 0..8 {
        let bounds = std::array::from_fn(|i| {
            if mask & (1 << i) != 0 {
                (0.2, 0.2)
            } else {
                (-1.0, 1.0)
            }
        });
        let t = ChebyshevTensor3D::fit(0, 0, 0, bounds, |_, _, _| 7.0).unwrap();
        let j = t.eval_jet3_clenshaw([0.2; 3]);
        assert_eq!(j.third_upper, [0.0; 10]);
        assert!(
            flatten(t.eval_jet3_clenshaw([2.0; 3]))
                .iter()
                .all(|v| v.is_nan())
        );
    }
    let tiny = ChebyshevTensor3D::fit(
        3,
        0,
        0,
        [(0.0, 1e-110), (0.0, 0.0), (0.0, 0.0)],
        |x, _, _| (x / 1e-110).powi(3),
    )
    .unwrap();
    assert!(tiny.eval_jet_clenshaw([0.5e-110, 0.0, 0.0]).hessian_upper[0].is_finite());
    assert!(!tiny.eval_jet3_clenshaw([0.5e-110, 0.0, 0.0]).third_upper[0].is_finite());
}

#[test]
fn w16_constant_chebyshev_rejects_nonfinite_stored_lanes() {
    use ql_ad::{Dual, Dual2};
    use ql_xva::ChebyshevInterpolant1D;
    for (a, b) in [(0.0, 1.0), (1.0, 1.0)] {
        let p = ChebyshevInterpolant1D::from_fn(a, b, 0, |_| 7.0);
        assert!(
            p.eval_clenshaw(Dual::<1> {
                val: a,
                d: [f64::NAN]
            })
            .val
            .is_nan()
        );
        assert!(
            p.eval_clenshaw(Dual2::<1> {
                val: a,
                d1: [0.0],
                d2: [[f64::NAN]]
            })
            .val
            .is_nan()
        );
    }
}

#[test]
fn w16_bucketed_zero_activity_and_repricing_error_classification() {
    use ql_ad::{Dual, Dual2};
    use ql_xva::*;
    let model = bucket_model(BucketedCurvatureConventionV14::VegaMappedProxy);
    let values = [BucketedVegaInputV14 {
        factor_id: "v".into(),
        volatility: Dual::<1>::from_value(1.0),
        cash_vega_per_unit_vol: Dual::variable(0.0, 0),
    }];
    let r = model
        .evaluate(
            Dual::from_value(0.0),
            &values,
            None,
            MarginDerivativeScope::FixedPrimitiveInputs,
        )
        .unwrap();
    assert!(r.non_differentiable);
    assert_eq!(r.vega_margin.val, 0.0);
    let values = [BucketedVegaInputV14 {
        factor_id: "v".into(),
        volatility: Dual2::<1>::from_value(1.0),
        cash_vega_per_unit_vol: Dual2 {
            val: 0.0,
            d1: [0.0],
            d2: [[1.0]],
        },
    }];
    assert!(
        model
            .evaluate(
                Dual2::from_value(0.0),
                &values,
                None,
                MarginDerivativeScope::FixedPrimitiveInputs
            )
            .unwrap()
            .non_differentiable
    );
    let model = bucket_model(BucketedCurvatureConventionV14::SymmetricRepricingProxy);
    let v = [BucketedVegaInputV14 {
        factor_id: "v".into(),
        volatility: 1.0,
        cash_vega_per_unit_vol: 1.0,
    }];
    let mut repricing = [BucketedCurvatureRepricingV14 {
        factor_id: "v".into(),
        base_value: f64::NAN,
        up_value: 0.0,
        down_value: 0.0,
    }];
    assert_eq!(
        model
            .evaluate(
                0.0,
                &v,
                Some(&repricing),
                MarginDerivativeScope::FixedPrimitiveInputs
            )
            .unwrap_err(),
        BucketedVegaCurvatureImErrorV14::NonFinite
    );
    repricing[0].factor_id = "other".into();
    assert_eq!(
        model
            .evaluate(
                0.0,
                &v,
                Some(&repricing),
                MarginDerivativeScope::FixedPrimitiveInputs
            )
            .unwrap_err(),
        BucketedVegaCurvatureImErrorV14::MissingFactor
    );
}

#[test]
fn w16_balance_sheet_zero_im_finite_selected_jet() {
    use ql_ad::{Dual2, Real};
    use ql_xva::*;
    let z = Dual2::<1>::variable(0.0, 0);
    let c = Dual2::from_value;
    let s = AlbaneseCrepeyZeronBalanceSheetXvaSpec {
        maturity: c(1.0),
        num_time_steps: 2,
        risk_free_rate: c(0.02),
        cpty_hazard_rate: c(0.01),
        cpty_recovery: c(0.4),
        bank_hazard_rate: c(0.01),
        bank_recovery: c(0.4),
        bank_liquidity_basis: c(0.01),
        im_funding_spread: c(0.01),
        shareholder_hurdle_rate: c(0.1),
        base_unmargined_epe: z,
        base_ene: z,
        simm_delta_weight: c(1.0),
        simm_vega_weight: c(1.0),
        simm_delta_vega_corr: c(0.4),
        regulatory_capital_ratio: c(0.08),
    };
    let r = try_evaluate_albanese_crepey_zeron_balance_sheet_xva(&s).unwrap();
    assert!(r.non_differentiable);
    assert_eq!(r.report.chebyshev_expected_initial_margin_t0.val, 0.0);
    assert!(r.report.mva_chebyshev_simm.all_lanes_finite());
}

#[test]
fn lobatto_grids_reject_coincident_nodes_and_preserve_constant_and_linear_data() {
    use ql_xva::{ChebyshevInterpolant1D, ChebyshevTensor2D};
    let narrow = [(1., 1.0_f64.next_up()), (0., 0.), (0., 0.)];
    assert!(ChebyshevTensor3D::nodes(2, 0, 0, narrow).is_err());
    assert!(ChebyshevTensor3D::from_values(2, 0, 0, narrow, vec![1.; 3]).is_err());
    assert!(ChebyshevTensor3D::nodes(1, 0, 0, narrow).is_ok());

    for scale in [1e-310, 1., 1e100, 1e308] {
        let c = ChebyshevTensor3D::fit(6, 5, 4, [(-1., 1.); 3], |_, _, _| scale).unwrap();
        let jet = c.eval_jet3_clenshaw([0.25, 0.17, 0.4]);
        assert_eq!(jet.value, scale);
        assert_eq!(jet.gradient, [0.; 3]);
        assert_eq!(jet.hessian_upper, [0.; 6]);
        assert_eq!(jet.third_upper, [0.; 10]);
        let a = ChebyshevInterpolant1D::from_fn(-1., 1., 6, |x| x * scale);
        let b = ChebyshevTensor2D::from_fn(-1., 1., -1., 1., 6, |x, _| x * scale);
        for value in [
            a.eval_barycentric(0.25),
            a.eval_clenshaw(0.25),
            b.eval_barycentric(0.25, 0.17),
            b.eval_clenshaw(0.25, 0.17),
        ] {
            assert!((value / scale - 0.25).abs() < 1e-13);
        }
    }
}

#[test]
fn short_tenor_hull_white_dim_keeps_the_antithetic_shock() {
    use ql_curves::FlatForwardCurve;
    use ql_models::HullWhite1F;
    use ql_time::Date;
    use ql_xva::{NettingSetSwap, compute_bruteforce_dim_and_mva, compute_chebyshev_dim_and_mva};
    let model = HullWhite1F {
        a: 1e-10,
        sigma: 0.1,
    };
    let curve = FlatForwardCurve::new(Date::EPOCH, 0.01);
    let swap = NettingSetSwap {
        notional: 1e6,
        fixed_rate: 0.,
        payment_times: vec![1.],
        accruals: vec![1.],
        is_payer: true,
    };
    let t = 1e-8_f64;
    let seed = 9;
    // At a*dt = 1e-18 the rate standard deviation rounds to sigma*sqrt(dt).
    // For a zero-coupon payer swap dV/dr = N B P, largest at the lower rate.
    let z = ql_mc::PhiloxRng::new(seed).normal4(0, 0)[0].abs();
    let r = 0.01 + 0.5 * (model.sigma * t).powi(2) - model.sigma * t.sqrt() * z;
    let expected = 5000. * model.b_factor(t, 1.) * model.zcb_price(&curve, t, 1., r);
    for calculate in [
        compute_bruteforce_dim_and_mva,
        compute_chebyshev_dim_and_mva,
    ] {
        let report = calculate(
            &model,
            &curve,
            std::slice::from_ref(&swap),
            &[t],
            2,
            5,
            0.01,
            seed,
        );
        assert!((report.pfe_im_95[0] / expected - 1.).abs() < 1e-14);
        assert!(report.pfe_im_95[0] > report.eim_profile[0]);
    }
}

#[test]
fn balance_sheet_keeps_small_maturity_risk_and_hedged_initial_margin() {
    use ql_ad::Dual2;
    use ql_xva::{
        AlbaneseCrepeyZeronBalanceSheetXvaSpec,
        try_evaluate_albanese_crepey_zeron_balance_sheet_xva as price,
    };
    let c = Dual2::<1>::from_value;
    let mut spec = AlbaneseCrepeyZeronBalanceSheetXvaSpec {
        maturity: Dual2::variable(1e-20, 0),
        num_time_steps: 1,
        risk_free_rate: c(0.),
        cpty_hazard_rate: c(0.),
        cpty_recovery: c(0.4),
        bank_hazard_rate: c(0.),
        bank_recovery: c(0.4),
        bank_liquidity_basis: c(0.),
        im_funding_spread: c(0.01),
        shareholder_hurdle_rate: c(0.),
        base_unmargined_epe: c(1.),
        base_ene: c(0.),
        simm_delta_weight: c(1.),
        simm_vega_weight: c(1.),
        simm_delta_vega_corr: c(0.),
        regulatory_capital_ratio: c(0.),
    };
    let mva = price(&spec).unwrap().report.mva_chebyshev_simm;
    let slope = 0.01 * 0.5_f64.hypot(0.35);
    assert!((mva.val / 1e-20 - slope).abs() < 1e-17);
    assert!((mva.d1[0] - slope).abs() < 1e-17);
    spec.maturity = c(1.);
    for scale in [1e-200, 1e160] {
        spec.base_unmargined_epe = c(scale);
        let im = price(&spec)
            .unwrap()
            .report
            .chebyshev_expected_initial_margin_t0;
        assert!((im.val / scale - 2.0_f64.sqrt()).abs() < 1e-15);
    }
    spec.base_unmargined_epe = c(1.);
    spec.simm_delta_vega_corr = c(-1.);
    spec.simm_vega_weight = c(1. + 1e-10);
    let im = price(&spec)
        .unwrap()
        .report
        .chebyshev_expected_initial_margin_t0;
    assert_eq!(im.val, spec.simm_vega_weight.val - 1.);
}

#[test]
fn balance_sheet_funds_net_exposure_and_segregated_initial_margin_separately() {
    use ql_ad::Dual2;
    use ql_xva::{
        AlbaneseCrepeyZeronBalanceSheetXvaSpec,
        try_evaluate_albanese_crepey_zeron_balance_sheet_xva as price,
    };
    let c = Dual2::<1>::from_value;
    let mut s = AlbaneseCrepeyZeronBalanceSheetXvaSpec {
        maturity: c(2.),
        num_time_steps: 1,
        risk_free_rate: c(-0.02),
        cpty_hazard_rate: c(0.),
        cpty_recovery: c(0.4),
        bank_hazard_rate: c(0.04),
        bank_recovery: c(0.5),
        bank_liquidity_basis: c(0.),
        im_funding_spread: c(0.012),
        shareholder_hurdle_rate: c(0.1),
        base_unmargined_epe: c(100.),
        base_ene: c(0.),
        simm_delta_weight: c(1.),
        simm_vega_weight: c(0.),
        simm_delta_vega_corr: c(0.),
        regulatory_capital_ratio: Dual2::variable(0.25, 0),
    };
    let close = |x: f64, y: f64| assert!((x - y).abs() <= 3e-14 * y.abs().max(1.), "{x} vs {y}");
    // One right endpoint has EPE=IM=50 and capital=25. Only 25 is borrowed.
    for (h, basis) in [(0.04, 0.), (0., 0.008), (0.04, 0.008)] {
        s.bank_hazard_rate = c(h);
        s.bank_liquidity_basis = c(basis);
        let v = price(&s).unwrap().report;
        let w = 2. * (2. * (0.02 - h)).exp();
        let f = h * 0.5 + basis;
        close(v.naive_fva.val, w * 50. * f);
        close(v.shareholder_fva_capital_deducted.val, w * 25. * f);
        close(v.shareholder_fva_capital_deducted.d1[0], -w * 100. * f);
        close(
            v.balance_sheet_wealth_transfer_to_creditors.val,
            w * 25. * 0.5 * h,
        );
        close(
            v.balance_sheet_wealth_transfer_to_creditors.d1[0],
            -w * 100. * 0.5 * h,
        );
        close(v.double_counting_overlap_eliminated.val, w * 25. * f);
        close(v.mva_chebyshev_simm.val, w * 50. * 0.012);
        close(
            v.shareholder_funds_transfer_price_ava.val,
            w * (25. * (f + 0.1) + 50. * 0.012),
        );
    }
    // Net borrowing can be much smaller than the rounded capital charge.
    let rate = 2. * (-0.04_f64).exp() * 0.028;
    for ratio in [0.5_f64.next_down(), 0.5, 0.5_f64.next_up()] {
        s.regulatory_capital_ratio = Dual2::variable(ratio, 0);
        let x = price(&s).unwrap().report.shareholder_fva_capital_deducted;
        let expected = rate * 100. * (0.5 - ratio).max(0.);
        assert!(
            (x.val - expected).abs() <= 3e-14 * expected,
            "{x:?} vs {expected}"
        );
        close(x.d1[0], if ratio <= 0.5 { -rate * 100. } else { 0. });
    }
    s.regulatory_capital_ratio = Dual2::variable(0.75, 0);
    let v = price(&s).unwrap().report;
    for x in [
        v.shareholder_fva_capital_deducted,
        v.balance_sheet_wealth_transfer_to_creditors,
    ] {
        assert_eq!((x.val, x.d1, x.d2), (0., [0.], [[0.]]));
    }
    assert!(v.mva_chebyshev_simm.val > 0.);
    s.simm_delta_weight = c(0.);
    let u = price(&s).unwrap().report;
    assert_eq!(u.mva_chebyshev_simm.val, 0.);
    close(u.naive_fva.val, v.naive_fva.val);
    assert!(u.shareholder_fva_capital_deducted.val > 0.);
}
