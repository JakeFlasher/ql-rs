use ql_ad::{Dual2, Real};
use ql_rates::{
    ForwardDynamics::{DisplacedLognormal, Normal},
    ForwardStep, MarketModelError, OptionletModel, TenorCurve,
};

#[test]
fn one_forward_put_call_prices_and_loading_curvature_are_analytic() {
    type J = Dual2<1>;
    let tau = [0.45];
    let (f, k, shift, df0) = (-0.006, -0.003, 0.035, 0.987);
    let curve = TenorCurve::from_forwards(&tau, &[J::from_value(f)]).unwrap();
    let annuity = df0 * tau[0] / (1.0 + f * tau[0]);
    for log in [false, true] {
        let scale = if log { 0.32 } else { 0.01 };
        let q = if log {
            OptionletModel::ShiftedLognormal {
                shift: J::from_value(shift),
            }
        } else {
            OptionletModel::Normal
        };
        let units = if log {
            DisplacedLognormal(vec![J::from_value(shift)])
        } else {
            Normal
        };
        let x = J::variable(scale, 0);
        let steps =
            [0.6, 0.8].map(|w| ForwardStep::new(&tau, units.clone(), 1, &[x * w], 0, 1).unwrap());
        for payer in [true, false] {
            let got = curve
                .frozen_swaption(0..1, &steps, q, J::from_value(k), payer, J::from_value(df0))
                .unwrap();
            let want = q
                .unit_price(J::from_value(f), J::from_value(k), 1., x, payer)
                .unwrap()
                * annuity;
            assert!((got.annuity_pv.val - annuity).abs() < 2e-16);
            assert!((got.std_dev.val - scale).abs() < 1e-16);
            assert!((got.npv.val - want.val).abs() < 1e-16);
            assert!((got.npv.d1[0] - want.d1[0]).abs() < 4e-15);
            assert!((got.npv.d2[0][0] - want.d2[0][0]).abs() < 1e-12);
        }
    }
}

#[test]
fn two_rate_exposure_at_zero_curve_and_tiny_or_degenerate_volatility() {
    let curve = TenorCurve::from_forwards(&[0.25, 0.75], &[0., 0.]).unwrap();
    // Absolute swap-rate gradient at zero is accrual-weighted, not 50/50.
    let z = 1e-200;
    let step = ForwardStep::new(&[0.25, 0.75], Normal, 2, &[2. * z, z, -z, 3. * z], 0, 2).unwrap();
    let result = curve
        .frozen_swaption(0..2, &[step], OptionletModel::Normal, 0., true, 1.)
        .unwrap();
    let want = z * f64::hypot(0.25 * 2. - 0.75, 0.25 + 3. * 0.75);
    assert!((result.std_dev / want - 1.).abs() < 3e-15);
    assert!((result.npv / (want * 0_f64.norm_pdf()) - 1.).abs() < 3e-15);
    let fixed = curve
        .frozen_swaption(0..2, &[], OptionletModel::Normal, -0.01, true, 1.)
        .unwrap();
    assert_eq!(fixed.npv, 0.01);
    let step = ForwardStep::new(&[0.25, 0.75], Normal, 1, &[0., 0.], 1, 2).unwrap();
    assert_eq!(
        curve
            .frozen_swaption(0..2, &[step], OptionletModel::Normal, 0., true, 1.)
            .unwrap_err(),
        MarketModelError::Index
    );

    type J = Dual2<1>;
    let curve = TenorCurve::from_forwards(&[0.5], &[J::zero()]).unwrap();
    let step = ForwardStep::new(&[0.5], Normal, 1, &[J::variable(0., 0)], 0, 1).unwrap();
    assert_eq!(
        curve
            .frozen_swaption(
                0..1,
                &[step],
                OptionletModel::Normal,
                J::zero(),
                true,
                J::one()
            )
            .unwrap_err(),
        MarketModelError::UndefinedRisk
    );
}

#[test]
fn zero_variance_one_period_swaption_distinguishes_a_shared_strike_from_a_live_tie() {
    use ql_ad::{TapeScope, TapeVar};
    let guard = TapeScope::guard();
    let [f, k] = TapeScope::with_active(|t| [t.input(0.01), t.input(0.01)]);
    let curve = TenorCurve::from_forwards(&[0.5], &[f]).unwrap();
    let price = |strike| {
        curve.frozen_swaption(
            0..1,
            &[],
            OptionletModel::Normal,
            strike,
            true,
            TapeVar::one(),
        )
    };
    let before = TapeScope::with_active(|t| t.len());
    assert_eq!(price(k).unwrap_err(), MarketModelError::UndefinedRisk);
    assert_eq!(before, TapeScope::with_active(|t| t.len()));
    let pv = price(f).unwrap().npv;
    assert_eq!(pv.val(), 0.);
    assert_eq!(guard.stop().unwrap().gradient_from(pv).gradient(f), 0.);
}

#[test]
fn abcd_quotes_to_reduced_rank_frozen_swaption() {
    use ql_rates::TenorCovariance;
    use ql_vol::AbcdFunction;
    let times = [0.25, 0.75, 1., 1.75, 2.];
    let tau = [0.5, 0.25, 0.75, 0.25];
    let f = [-0.0075, 0.021, 0.039, -0.00225];
    let ends = [0.1, 0.25, 0.42, 0.60, 0.75, 0.91, 1., 1.27, 1.75];
    let mut corr = Vec::new();
    for b in 0..ends.len() {
        let sign = [[1., -1., 1., 1.], [1., 1., -1., 1.], [1., -1., -1., 1.]][b % 3];
        let r = 0.28 + 0.07 * (b % 4) as f64;
        for i in 0..4_usize {
            for j in 0..4_usize {
                corr.push(sign[i] * sign[j] * r.powi(i.abs_diff(j) as i32));
            }
        }
    }
    let surface = TenorCovariance::abcd(
        &times[..4],
        AbcdFunction::new(-0.035, 0.13, 0.8, 0.21).unwrap(),
        &[0.67, 1.13, 0.91, 1.27],
        &ends,
        &corr,
    )
    .unwrap();
    let mut lo = 0.0;
    let mut steps = Vec::new();
    for (s, &hi) in times[..2].iter().enumerate() {
        let root = surface.factor_root(lo, hi, 2).unwrap();
        steps.push(
            ForwardStep::new(&tau, DisplacedLognormal(vec![0.05; 4]), 2, &root, s, 4).unwrap(),
        );
        lo = hi;
    }
    let curve = TenorCurve::from_forwards(&tau, &f).unwrap();
    let q = OptionletModel::ShiftedLognormal { shift: 0.05 };

    let price = |side| {
        curve
            .frozen_swaption(1..4, &steps, q, 0.015, side, 0.99)
            .unwrap()
    };
    let call = price(true);
    let put = price(false);
    // QuantLib AbcdVol + SwapForwardMappings::swaptionImpliedVolatility, two factors.
    assert!((call.std_dev / times[1].sqrt() - 0.09775712657771628).abs() < 2e-14);
    assert!((call.npv - put.npv - call.annuity_pv * (call.swap_rate - 0.015)).abs() < 1e-15);
}

#[test]
fn tiny_nonzero_factor_norm_retains_radial_vega_and_perpendicular_curvature() {
    type J = Dual2<2>;
    let tau = [0.5, 0.5];
    let curve = TenorCurve::from_forwards(&tau, &[J::zero(); 2]).unwrap();
    // At x=(r,0) the norm gradient is (1,0) and H_yy=1/r.
    let r = 1e-160_f64;
    let root = [
        J::variable(r, 0),
        J::variable(0., 1) * r.sqrt(),
        J::zero(),
        J::zero(),
    ];
    let step = ForwardStep::new(&tau, Normal, 2, &root, 0, 1).unwrap();
    let opt = curve
        .frozen_swaption(
            0..1,
            &[step],
            OptionletModel::Normal,
            J::zero(),
            true,
            J::one(),
        )
        .unwrap();
    assert_eq!(opt.std_dev.d1, [1., 0.]);
    assert_eq!(opt.std_dev.d2[0], [0., 0.]);
    assert!((opt.std_dev.d2[1][1] - 1.).abs() < 1e-15);
    assert!((opt.npv.d1[0] - 0.5 * 0_f64.norm_pdf()).abs() < 2e-15);
}
