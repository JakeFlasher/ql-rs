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
