use nalgebra::{DMatrix, DVector};
use ql_math::philox::PhiloxRng;
use ql_rates::{
    ForwardDynamics, ForwardScheme, ForwardStep, MarketExerciseKind, MarketExerciseRight,
    MarketExerciseSwap, MarketExerciseTerms, MarketModelDriver, MarketModelPath,
    MarketStoppingPolicy, TenorEvolutionGrid,
};

#[derive(Clone, Copy)]
struct Quote {
    x: f64,
    bond: f64,
    unit: f64,
    signed: f64,
    future: f64,
}

// Independent deleted design. At the middle notice only the last forward X
// moves. The terminal bond price B is proportional to 1/(1+τ X); hence X*B
// is affine in B. For physical entry the signed mark in notice currency is
// also affine in B. With the unique ITM cash outlier deleted it is constant.
fn deleted_prediction(rows: &[Quote], p: usize) -> f64 {
    let sample: Vec<_> = rows
        .iter()
        .enumerate()
        .filter(|(i, _)| *i != p)
        .map(|(_, x)| *x)
        .collect();
    let n = sample.len();
    let features = |q: Quote| [q.x, q.bond, q.x * q.x, q.bond * q.bond];
    let mean = sample.iter().map(|q| q.future / q.unit).sum::<f64>() / n as f64;
    if n <= 2 || sample.iter().all(|q| q.x == sample[0].x) {
        return mean;
    }
    let c: [_; 4] =
        std::array::from_fn(|j| sample.iter().map(|&q| features(q)[j]).sum::<f64>() / n as f64);
    let mut mat = DMatrix::from_fn(n, 4, |r, j| features(sample[r])[j] - c[j]);
    let scale: [_; 4] = std::array::from_fn(|j| mat.column(j).norm());
    for j in 0..4 {
        for r in 0..n {
            mat[(r, j)] /= scale[j];
        }
    }
    let y = DVector::from_iterator(n, sample.iter().map(|q| q.future / q.unit - mean));
    let fit = mat.svd(true, true).solve(&y, 1e-12).unwrap();
    mean + (0..4)
        .map(|j| (features(rows[p])[j] - c[j]) * fit[j] / scale[j])
        .sum::<f64>()
}

// First notice is at time zero with a constant continuation. This directly
// exposes the mean of the independently reconstructed middle-date elections.
fn check(n: usize, seed: u64, constant: bool, outlier: bool) -> (usize, f64) {
    let t = [0., 0.4, 0.95, 1.55];
    let tau = [0.35, 0.55, 0.5];
    let f = [-0.02, 0.045, 0.13];
    let grid = TenorEvolutionGrid::new(&t, &t[1..3]).unwrap();
    let v = if constant { 0. } else { 0.32 };
    let z1 = 0.27;
    let scheme = ForwardScheme::Euler;
    let evolution = grid
        .bind(vec![
            ForwardStep::new(&tau, ForwardDynamics::Normal, 1, &[0., 0., v], 1, 3).unwrap(),
            ForwardStep::new(&tau, ForwardDynamics::Normal, 1, &[0., 0., z1], 2, 2).unwrap(),
        ])
        .unwrap();
    let rng = PhiloxRng::new(seed);
    let strike = if outlier {
        let mut pay: Vec<_> = (0..n)
            .map(|i| f[2] + v * rng.normal4(i as u64, 0)[0])
            .collect();
        pay.sort_by(f64::total_cmp);
        0.5 * (pay[n - 2] + pay[n - 1])
    } else {
        0.10
    };
    let kind = if outlier {
        MarketExerciseKind::EnterCash
    } else {
        MarketExerciseKind::EnterPhysical
    };
    let initial = MarketModelPath::new(&t, &tau, &f, 1.).unwrap();
    let build = |fee| {
        MarketExerciseSwap::new(
            MarketExerciseTerms {
                kind,
                pay_fixed: true,
                notional: 3.,
                strike,
                first_reset: 2,
            },
            &[0.5],
            &[0.5],
            &[
                MarketExerciseRight {
                    notice: 0,
                    effective: 2,
                    fee: 10.,
                },
                MarketExerciseRight {
                    notice: 1,
                    effective: 2,
                    fee,
                },
                MarketExerciseRight {
                    notice: 2,
                    effective: 2,
                    fee: 0.03,
                },
            ],
        )
        .unwrap()
    };
    let gather = |c: &MarketExerciseSwap<f64>| {
        let mut rows = Vec::new();
        for i in 0..n {
            let mut path = initial.clone();
            path.advance(
                t[1],
                &evolution.steps()[0],
                &[rng.normal4(i as u64, 0)[0]],
                scheme,
            )
            .unwrap();
            let x = path.forwards()[2];
            let signed = c.exercise_pv(&path, 1).unwrap();
            let unit = path.cashflow_pv(1, 1.).unwrap();
            let bond = path.cashflow_pv(3, 1.).unwrap() / unit;
            path.advance(
                t[2],
                &evolution.steps()[1],
                &[rng.normal4(i as u64, 1)[0]],
                scheme,
            )
            .unwrap();
            rows.push(Quote {
                x,
                bond,
                unit,
                signed,
                future: c.reward(&path, 2).unwrap(),
            });
        }
        rows
    };
    let fee = if constant {
        let r = gather(&build(0.));
        let m = r.iter().map(|z| z.future / z.unit).sum::<f64>() / n as f64;
        let y = r.iter().map(|z| z.future / z.unit).fold(0., f64::max);
        // Keep the first two induction dates distinct and put the decision
        // strictly between full-mean and highest-outcome-deleted mean.
        r[0].signed / r[0].unit - (m - (y - m) / (2. * (n - 1) as f64))
    } else {
        0.
    };
    let c = build(fee);
    let rows = gather(&c);
    let mut expected = 0.;
    let mut exercised = 0;
    for (i, q) in rows.iter().enumerate() {
        let take = q.signed > 0. && q.signed >= deleted_prediction(&rows, i).max(0.) * q.unit;
        expected += if take { q.signed } else { q.future };
        exercised += usize::from(take);
    }
    expected /= n as f64;
    let d = MarketModelDriver::Forward(&evolution, scheme);
    assert!(MarketStoppingPolicy::train_leave_one_out(&initial, d, &c, 1, seed).is_err());
    let co = MarketStoppingPolicy::train_leave_one_out(&initial, d, &c, n, seed).unwrap();
    let value = co.continuation_pv(&initial, 0).unwrap();
    assert!(
        (value - expected).abs() < 2e-13,
        "{kind:?} n={n}: value {value} vs {expected}"
    );
    let ordinary = MarketStoppingPolicy::train_driver(&initial, d, &c, n, seed).unwrap();
    let old = MarketStoppingPolicy::train(&initial, &evolution, &c, scheme, n, seed).unwrap();
    assert_eq!(
        old.continuation_pv(&initial, 0),
        ordinary.continuation_pv(&initial, 0)
    );
    assert!(co.price(2, seed).is_err());
    let held = co.price(64, seed + 1).unwrap();
    assert_eq!(co.dual(64, 3, seed + 1, seed + 2).unwrap().policy, held);
    (
        exercised,
        (value - ordinary.continuation_pv(&initial, 0).unwrap()).abs(),
    )
}

#[test]
fn deleted_rows_in_real_notice_currency_drive_earlier_continuation() {
    let (exercised, change) = check(64, 230, false, false);
    assert!(exercised > 0 && exercised < 64);
    assert!(change > 1e-6);
}

#[test]
fn a_unique_cash_exercise_outlier_and_an_intercept_only_sample_reprice() {
    for (n, seed, want) in [(3, 1232, 1), (32, 1230, 0)] {
        let (exercised, change) = check(n, seed, false, true);
        assert_eq!(exercised, want); // Unique ITM observation may flip either way.
        assert!(change > 1e-4);
    }
    for n in [2, 17] {
        let (exercised, change) = check(n, 8101, true, false);
        assert!(exercised > 0 && change > 1e-8);
    }
}
