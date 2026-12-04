mod common;
use common::near;
use ql_ad::Dual2;
use ql_rates::{MarketModelError, TenorCurve};

const T: [f64; 5] = [0.27, 0.51, 0.46, 0.56, 0.30];
const F: [f64; 5] = [-0.013, 0.051, 0.003, 0.026, -0.008];

#[test]
fn span_states_reprice_the_fixed_leg_on_each_actual_interval() {
    let c = TenorCurve::from_forwards(&T, &F).unwrap();
    let mut df = [1.0; 6];
    for i in 0..5 {
        df[i + 1] = df[i] / (1. + F[i] * T[i]);
    }
    for span in [1, 2, 3, 4, 5, usize::MAX] {
        let q = c.constant_maturity_swap_rates(0, span).unwrap();
        let recovered = TenorCurve::from_constant_maturity(&T, &q, span).unwrap();
        for i in 0..5_usize {
            let end = i.saturating_add(span).min(5);
            let payoff0 = df[i] - df[end];
            let annuity = (i..end).map(|k| T[k] * df[k + 1]).sum::<f64>();
            near(q[i] * annuity, payoff0, 5e-16);
            near(recovered.forwards()[i], F[i], 5e-16);
            assert_eq!(c.constant_maturity_swap_rates(i, span).unwrap(), q[i..]);
        }
    }
    // Compiled QL b6efb790 CMSwapCurveState, 3-period strip ending
    // strictly before the terminal bond.
    near(
        c.constant_maturity_swap_rates(0, 3).unwrap()[0],
        0.019084577464962685,
        3e-16,
    );
    assert_eq!(
        c.constant_maturity_swap_rates(0, usize::MAX).unwrap(),
        c.coterminal_swap_rates(0).unwrap()
    );
    assert_eq!(
        TenorCurve::from_constant_maturity(&T, &F, 1)
            .unwrap()
            .forwards(),
        &F
    );
}

#[test]
fn tiny_swaps_reconstruct_nonzero_forwards_and_all_quote_jets() {
    let tiny = [2.5e-24, -1.7e-23, 0.8e-23, 1.3e-22, -0.9e-23];
    let c = TenorCurve::from_forwards(&T, &tiny).unwrap();
    assert_eq!(c.discount_ratio(0, 5).unwrap(), 1.);
    for span in [2, 3, 4] {
        let quotes = c.constant_maturity_swap_rates(0, span).unwrap();
        let seeded: [_; 5] = std::array::from_fn(|i| Dual2::<5>::variable(quotes[i], i));
        let boot = TenorCurve::from_constant_maturity(&T, &seeded, span).unwrap();
        let par = boot.constant_maturity_swap_rates(0, span).unwrap();
        for i in 0..5 {
            near(boot.forwards()[i].val, tiny[i], 3e-37);
            near(par[i].val, quotes[i], 3e-37);
            for j in 0..5 {
                near(par[i].d1[j], f64::from(i == j), 2e-15);
                for h in par[i].d2[j] {
                    near(h, 0., 4e-15);
                }
            }
        }
    }
    let flat = [-3e-20; 5];
    assert_eq!(
        TenorCurve::from_constant_maturity(&T, &flat, 2)
            .unwrap()
            .forwards(),
        &flat
    );
}

#[test]
fn empty_spans_and_impossible_reconstructed_bonds_are_reported() {
    let c = TenorCurve::from_forwards(&T, &F).unwrap();
    assert_eq!(
        c.constant_maturity_swap_rates(0, 0),
        Err(MarketModelError::Index)
    );
    assert_eq!(
        c.constant_maturity_swap_rates(5, 2),
        Err(MarketModelError::Index)
    );
    assert_eq!(
        TenorCurve::from_constant_maturity(&T, &F, 0).unwrap_err(),
        MarketModelError::Index
    );
    assert_eq!(
        TenorCurve::from_constant_maturity(&[1.; 3], &[-0.7, 0.3, 0.05], 2).unwrap_err(),
        MarketModelError::Domain
    );
}
