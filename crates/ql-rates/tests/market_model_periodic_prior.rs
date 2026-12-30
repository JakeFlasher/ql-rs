mod common;
use common::near;
use ql_math::quadrature::gauss_legendre;
use ql_rates::{MarketModelError as E, PeriodicSwaptionPrior as Prior};
use ql_vol::AbcdFunction as Abcd;

const TIMES: [f64; 7] = [0.15, 0.88, 1.10, 1.64, 1.90, 2.25, 2.53];
const I: [usize; 3] = [1, 3, 6];
const TAU: [f64; 2] = [0.77, 0.86];
const TARGET: [f64; 2] = [0.19, 0.25];

fn shapes() -> [Abcd; 2] {
    [
        Abcd::new(-0.03, 0.10, 0.70, 0.12).unwrap(),
        Abcd::new(0.02, 0.04, 0.95, 0.08).unwrap(),
    ]
}
fn directions() -> Vec<Vec<f64>> {
    (0..6)
        .map(|h| {
            (0..6)
                .flat_map(|i| {
                    [
                        1.13 + i as f64 - h as f64 * 0.4,
                        -1. - h as f64 - 0.18 * i as f64,
                    ]
                })
                .collect()
        })
        .collect()
}
fn integrated(f: &Abcd, start: f64, end: f64, expiry: f64) -> f64 {
    let gl = gauss_legendre(16);
    let half = (end - start) * 0.5;
    let mid = start + half;
    gl.nodes()
        .iter()
        .zip(gl.weights())
        .map(|(&x, &w)| {
            let t = expiry - (mid + half * x);
            let vol = (f.a + f.b * t) * (-f.c * t).exp() + f.d;
            half * w * vol * vol
        })
        .sum::<f64>()
        .sqrt()
}

#[test]
fn irregular_offset_uses_each_own_reset_true_knots_and_terminal_caplet() {
    let abc = shapes();
    let dirs = directions();
    let terminal = 0.16;
    let scales = [1.12, 0.91];
    let cv = Prior::new(&TIMES, &I, &TAU, &abc, &TARGET, 2, &dirs).unwrap();
    let roots = cv.roots(&scales, terminal).unwrap();
    let gain: [_; 2] = std::array::from_fn(|j| {
        TARGET[j] * scales[j] * TIMES[I[j]].sqrt()
            / integrated(&abc[j], 0., TIMES[I[j]], TIMES[I[j]])
    });
    for (i, &reset) in cv.reset_times().iter().enumerate() {
        let w = ((reset - TIMES[1]) / (TIMES[3] - TIMES[1])).clamp(0., 1.);
        let (p, q) = if i == 5 {
            (
                0.,
                terminal * reset.sqrt() / integrated(&abc[1], 0., reset, reset),
            )
        } else {
            ((1. - w) * gain[0], w * gain[1])
        };
        let shape = Abcd {
            a: p * abc[0].a + q * abc[1].a,
            b: p * abc[0].b + q * abc[1].b,
            c: abc[0].c * (1. - w) + abc[1].c * w,
            d: p * abc[0].d + q * abc[1].d,
        };
        let mut total = 0.;
        for (h, m) in roots.iter().enumerate() {
            let row = &m[2 * i..2 * i + 2];
            if h > i {
                assert_eq!(row, [0., 0.]);
                continue;
            }
            let sd = integrated(
                &shape,
                if h == 0 { 0. } else { TIMES[h - 1] },
                TIMES[h],
                reset,
            );
            let d = &dirs[h][2 * i..2 * i + 2];
            let norm = d[0].hypot(d[1]);
            for k in 0..2 {
                near(row[k], sd * d[k] / norm, 6e-14);
            }
            total += row[0].hypot(row[1]).powi(2);
            if h == i {
                assert!(sd > 0. && row[1] < 0.);
            }
        }
        let rms = (total / reset).sqrt();
        if i == 1 || i == 3 {
            let j = usize::from(i == 3);
            near(rms, TARGET[j] * scales[j], 5e-14);
        }
        if i == 5 {
            near(rms, terminal, 5e-14);
        }
    }
}

#[test]
fn a_common_rotation_rotates_every_fine_root_but_not_its_magnitude() {
    let dirs = directions();
    let rotated: Vec<Vec<_>> = dirs
        .iter()
        .map(|m| {
            m.as_chunks::<2>()
                .0
                .iter()
                .flat_map(|[x, y]| [0.6 * x + 0.8 * y, -0.8 * x + 0.6 * y])
                .collect()
        })
        .collect();
    let build = |d: &[Vec<f64>]| {
        Prior::new(&TIMES, &I, &TAU, &shapes(), &TARGET, 2, d)
            .unwrap()
            .roots(&[1., 0.8], 0.13)
            .unwrap()
    };
    for (l, r) in build(&dirs).iter().zip(build(&rotated)) {
        for ([x, y], [xx, yy]) in l.as_chunks::<2>().0.iter().zip(r.as_chunks::<2>().0.iter()) {
            near(0.6 * x + 0.8 * y, *xx, 2e-15);
            near(-0.8 * x + 0.6 * y, *yy, 2e-15);
        }
    }
}

#[test]
fn subnormal_integrated_variance_keeps_the_quoted_annual_rms_and_direction() {
    let shape = Abcd::new(1e-120, 1., 1., 0.).unwrap();
    for t in [1e-107, 1e-108, 1e-120] {
        let prior = Prior::new(
            &[t, 1., 2.],
            &[0, 1, 2],
            &[0.5; 2],
            &[shape; 2],
            &[0.2; 2],
            1,
            &[vec![-1., 1.], vec![0., 1.]],
        )
        .unwrap();
        let roots = prior.roots(&[1., 1.], 0.3).unwrap();
        near(roots[0][0] / t.sqrt(), -0.2, 1e-15);
        near(roots[0][1].hypot(roots[1][1]), 0.3, 1e-15);
    }
}

#[test]
fn zero_pillar_amplitudes_do_not_erase_a_distinct_terminal_cap_shape() {
    let mut dirs = directions();
    for m in &mut dirs {
        for d in m[..10].iter_mut() {
            *d = 0.;
        }
    }
    let cv = Prior::new(&TIMES, &I, &TAU, &shapes(), &[0., 0.], 2, &dirs).unwrap();
    let x = cv.roots(&[1., 4.], 3e-251).unwrap();
    let mut total = 0.0_f64;
    for m in x {
        assert!(m[..10].iter().all(|&x| x == 0.));
        total = total.hypot(m[10].hypot(m[11]));
    }
    near(total / (3e-251 * TIMES[5].sqrt()), 1., 3e-14);
    let x = cv.roots(&[1., 0.7], 0.).unwrap();
    assert!(x.iter().flatten().all(|&x| x == 0.));
    assert_eq!(cv.roots(&[1., 0.], 0.), Err(E::Domain));
    let bad = Prior::new(&TIMES, &I, &TAU, &shapes(), &TARGET, 2, &dirs).unwrap();
    assert_eq!(bad.roots(&[1., 1.], 0.1), Err(E::Domain));
    assert_eq!(
        Prior::new(&TIMES, &[1, 3, 5], &TAU, &shapes(), &TARGET, 2, &dirs).unwrap_err(),
        E::Index
    );
    assert_eq!(
        Prior::new(&TIMES, &I, &TAU, &shapes(), &[-0.1, 0.2], 2, &dirs).unwrap_err(),
        E::Domain
    );
}
