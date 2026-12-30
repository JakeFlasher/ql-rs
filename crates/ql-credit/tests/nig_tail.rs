use ql_ad::Dual2;
use ql_credit::{
    KalemanovaSchmidWernerNigCdoConfig as Nig,
    evaluate_kalemanova_schmid_werner_nig_copula_cdo_tranche as nig,
    try_gaussian_lhp_expected_tranche_loss_fraction as gaussian,
};
fn near(a: f64, b: f64, e: f64) {
    assert!(
        (a - b).abs() <= e,
        "{a:e} differs from {b:e} by more than {e:e}"
    );
}

#[test]
fn thin_equity_still_identifies_the_uniform_law() {
    // At median PD and rho=1/2, M and Z are iid symmetric and F_Z(-M)
    // is uniform. Both loss models have unconsumed fraction D/(2 LGD).
    for d in [1e-80, 1e-30, 1e-10, 1e-6, 0.01, 0.1, 0.2] {
        let q = nig(&Nig {
            nig_tail_heaviness_alpha: 1.,
            nig_skewness_beta: 0.,
            factor_correlation_rho: 0.5,
            portfolio_default_probability: 0.5,
            tranche_detachment_point: d,
        });
        near(q.base_correlation_skew_wedge, 0.5, 2e-11);
        near(q.equity_tranche_expected_loss, 1. - d / 1.2, 2e-14);
        assert!(q.equity_tranche_expected_loss <= 1.);
        near(q.nig_tail_loss_amplification, 1., 2e-13);
        near(
            q.equity_tranche_expected_loss,
            gaussian(0.5, 0.4, q.base_correlation_skew_wedge, 0., d).unwrap(),
            1e-12,
        );
    }
}
#[test]
fn remaining_equity_fit_has_the_same_moving_strike_greeks_as_the_uniform_law() {
    let c = Dual2::<1>::from_value;
    for d in [1e-30, 1e-10, 0.04, 0.15] {
        let s = Dual2::<1>::variable(1., 0) * d;
        let q = nig(&Nig {
            nig_tail_heaviness_alpha: c(1.),
            nig_skewness_beta: c(0.),
            factor_correlation_rho: c(0.5),
            portfolio_default_probability: c(0.5),
            tranche_detachment_point: s,
        });
        let (eq, rho) = (
            q.equity_tranche_expected_loss,
            q.base_correlation_skew_wedge,
        );
        near(eq.d1[0] / d, -1. / 1.2, 2e-10);
        near(eq.d2[0][0] / d, 0., 1e-8);
        near(rho.d1[0], 0., 2e-10);
        near(rho.d2[0][0], 0., 1e-8);
    }
}

#[test]
fn the_unpaid_equity_fit_is_smooth_across_the_radial_cut() {
    // Independent integration on the two original NIG axes. The threshold
    // moves through market coordinate z=1 at the quoted D. Differentiating
    // the cap gives P(loss>D) and its negative density.
    let c = Dual2::<1>::from_value;
    let run = |d| {
        nig(&Nig {
            nig_tail_heaviness_alpha: c(1.65),
            nig_skewness_beta: c(-0.45),
            factor_correlation_rho: c(0.32),
            portfolio_default_probability: c(0.35),
            tranche_detachment_point: Dual2::variable(d, 0),
        })
    };
    let d = 0.082_030_173_008_080_76;
    let x = run(d);
    let loss = x.equity_tranche_expected_loss;
    let rho = x.base_correlation_skew_wedge;
    near(loss.val, 0.951_167_986_123_542_9, 2e-14);
    near(loss.d1[0], -1.168_873_114_599_212_6, 2e-12);
    near(loss.d2[0][0], -11.656_300_850_618_697, 2e-10);
    near(rho.val, 0.258_880_015_289_994_6, 2e-13);
    let h = 2e-6;
    let a = run(d - h).base_correlation_skew_wedge;
    let b = run(d + h).base_correlation_skew_wedge;
    near(rho.d1[0], (b.val - a.val) / (2. * h), 3e-8);
    near(rho.d2[0][0], (b.d1[0] - a.d1[0]) / (2. * h), 3e-7);
    // The full expected loss rounds to one, yet the remaining fraction
    // is 3.605634040388699e-18 and identifies a unique correlation.
    let x = run(1e-10);
    near(x.equity_tranche_expected_loss.val, 1., 0.);
    near(
        x.equity_tranche_expected_loss.d1[0],
        -6.264_473_398_508_778e-8,
        2e-19,
    );
    near(
        x.base_correlation_skew_wedge.val,
        0.319_522_133_654_103_15,
        2e-13,
    );
}
