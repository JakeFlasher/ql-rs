use ql_ad::{Dual2, Real, TapeScope};
use ql_instruments::OptionType;
use ql_levy::{
    KouJumpDiffusion, LevyComponent, lewis_levy_price_strip, try_carr_madan_fft_levy_price_strip,
    try_cos_levy_price_strip,
};

fn strips<T: Real>(m: KouJumpDiffusion<T>, spot: T, k: &[T], side: OptionType) -> [Vec<T>; 3] {
    let (z, o) = (T::zero(), T::one());
    [
        try_cos_levy_price_strip(&m, spot, k, z, z, o, side, 256).unwrap(),
        lewis_levy_price_strip(&m, spot, k, z, z, o, side, 256),
        try_carr_madan_fft_levy_price_strip(
            &LevyComponent::Kou(m),
            spot,
            k,
            z,
            z,
            o,
            side,
            10,
            1.5,
        )
        .unwrap(),
    ]
}
fn model<T: Real>(sigma: T, lambda_j: T, p_up: T) -> KouJumpDiffusion<T> {
    KouJumpDiffusion {
        sigma,
        lambda_j,
        p_up,
        eta1: T::from_f64(5.),
        eta2: T::from_f64(4.),
    }
}
fn close(x: f64, want: f64) {
    assert!(
        (x - want).abs() < 2e-12 * (1. + want.abs()),
        "{x} vs {want}"
    );
}

#[test]
fn pure_downward_jumps_cannot_clear_the_no_jump_forward() {
    // All jumps decrease spot. Its upper bound is 100 exp(0.2/(4+1)).
    let m = model(0., 0.2, 0.);
    for strip in strips(m, 100., &[105., 110., 125.], OptionType::Call) {
        assert_eq!(strip, [0.; 3]);
    }
}

#[test]
fn two_sided_calls_and_puts_match_quadrature_across_cash_scales() {
    // Independent Poisson splitting by sign, conditional gamma differences
    // and integration against a standard normal split at the strike.
    let k = [100., 105., 125.];
    for (s, want) in [
        (
            0.,
            [2.4124785263719133, 1.4211455268696263, 0.7287374385830185],
        ),
        (
            0.001,
            [2.412499989647813, 1.4211586647592096, 0.7287441806281212],
        ),
        (
            0.01,
            [2.504965962733408, 1.422465209160407, 0.7294119513043911],
        ),
    ] {
        let m = model(s, 0.2, 0.35);
        for scale in [1e-150, 1., 1e150] {
            let strikes = k.map(|x| x * scale);
            for side in [OptionType::Call, OptionType::Put] {
                for prices in strips(m, 100. * scale, &strikes, side) {
                    for j in 0..3 {
                        close(
                            prices[j] / scale,
                            want[j] + if side.is_call() { 0. } else { k[j] - 100. },
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn zero_intensity_includes_the_first_two_jump_counts_and_compensator() {
    // Only positive jumps can pay. Given one jump of each sign, a positive
    // residual has probability b/(a+b) and is again exponential with rate a.
    type D = Dual2<1>;
    let (a, b, p, k) = (5., 4., 0.35, 125.);
    let ratio = 100_f64 / k;
    let c1 = k * ratio.powf(a) / (a - 1.);
    let c2 = c1 * (a / (a - 1.) + 1. - a * ratio.ln());
    let kappa = p / (a - 1.) - (1. - p) / (b + 1.);
    let d1 = p * c1;
    let d2 = p * p * c2 + 2. * d1 * ((1. - p) * b / (a + b) - 1. - a * kappa);
    let m = model(D::zero(), D::variable(0., 0), D::from_value(p));
    for v in strips(
        m,
        D::from_value(100.),
        &[D::from_value(k)],
        OptionType::Call,
    ) {
        close(v[0].val, 0.);
        close(v[0].d1[0], d1);
        close(v[0].d2[0][0], d2);
    }
    let _scope = TapeScope::guard();
    let lambda = TapeScope::with_active(|t| t.input(0.));
    let m = model(ql_ad::TapeVar::zero(), lambda, ql_ad::TapeVar::from_f64(p));
    let c = ql_ad::TapeVar::from_f64;
    let pv = try_cos_levy_price_strip(
        &m,
        c(100.),
        &[c(k)],
        c(0.),
        c(0.),
        c(1.),
        OptionType::Call,
        256,
    )
    .unwrap();
    close(TapeScope::gradient_from(pv[0]).gradient(lambda), d1);
}

#[test]
fn zero_diffusion_right_vega_is_the_atm_atom_probability_times_black_vega() {
    type D = Dual2<1>;
    let mut m = model(D::variable(0., 0), D::from_value(0.4), D::from_value(0.5));
    // Both exponential compensators are ±1/4, so the no-jump atom is at spot.
    m.eta2 = D::from_value(3.);
    let atm = D::from_value(100.);
    for pv in strips(m, atm, &[atm], OptionType::Call) {
        close(
            pv[0].d1[0],
            100. * (-0.4_f64).exp() / std::f64::consts::TAU.sqrt(),
        );
    }
}

#[test]
fn an_unused_jump_rate_cannot_change_resolution_or_support() {
    for s in [0.001, 0.01] {
        let mut m = model(s, 0.2, 0.);
        let base = strips(m, 100., &[100., 102.], OptionType::Call);
        m.eta1 = 1e8;
        let alt = strips(m, 100., &[100., 102.], OptionType::Call);
        for (u, v) in base.into_iter().zip(alt) {
            for (p, q) in u.into_iter().zip(v) {
                close(p, q);
            }
        }
    }
}

#[test]
fn smooth_kou_parameter_greeks_match_independent_jump_count_quadrature() {
    type D = Dual2<5>;
    let m = KouJumpDiffusion {
        sigma: D::variable(0.032, 0),
        lambda_j: D::variable(0.8, 1),
        p_up: D::variable(0.42, 2),
        eta1: D::variable(4.5, 3),
        eta2: D::variable(3.8, 4),
    };
    // Two fourth-order stencils of the separately integrated mixed gamma law.
    let grad = [8.35390826, 7.48805687, 9.16318649, -1.72289305, -0.38935906];
    let hess = [495.26057, -2.545495, 11.559906, 1.1370193, 0.2863322];
    let x = strips(
        m,
        D::from_value(100.),
        &[D::from_value(105.)],
        OptionType::Call,
    );
    for prices in x {
        let v = prices[0];
        close(v.val, 7.044962491310653);
        for j in 0..5 {
            assert!((v.d1[j] - grad[j]).abs() < 2e-8, "{j}: {v:?}");
            assert!(
                (v.d2[j][j] - hess[j]).abs() < 1e-6 * (1. + hess[j].abs()),
                "{j}: {v:?}"
            );
        }
    }
}

#[test]
fn aggregate_kou_moments_survive_extreme_jump_counts() {
    use ql_levy::{LevyModel, try_cos_levy_certified_price_strip};

    // Symmetric Laplace jumps with eta=5 sqrt(lambda) have variance .08
    // and fourth cumulant .0384/lambda. At these counts the normal limit
    // gives the ATM call to well beyond machine precision.
    let black = ql_vol::black_scholes_price(100., 100., 0.08_f64.sqrt(), 1., 0., 0., true);
    for lambda_j in [1e175_f64, 1e307, 1e308] {
        let eta1 = lambda_j.sqrt() * 5.;
        let law = KouJumpDiffusion {
            eta1,
            eta2: eta1,
            ..model(0., lambda_j, 0.5)
        };
        let (c1, c2, c4) = law.cumulants(0., 0., 1.);
        close(c1, -0.04);
        close(c2, 0.08);
        close(c4 * lambda_j, 0.0384);
        for u in [1., 2., 100.] {
            let (re, im) = law.char_exponent(u);
            close(re, -0.04 * u * u);
            close(im, 0.);
            close(law.tilted_real_exponent(u, 1.).unwrap(), re);
        }
        let call = OptionType::Call;
        close(
            try_cos_levy_price_strip(&law, 100., &[100.], 0., 0., 1., call, 512).unwrap()[0],
            black,
        );
        let report = try_cos_levy_certified_price_strip(
            &law,
            100.,
            &[100.],
            0.,
            0.,
            1.,
            call,
            &Default::default(),
        )
        .unwrap();
        close(report.prices[0], black);
    }
}
