use ql_terminal::{DeskWorkstation, ScenarioKind, TabId};

fn credit_desk() -> DeskWorkstation {
    let mut desk = DeskWorkstation::new();
    desk.base_market.ois_quotes[0] = 0.03;
    desk.set_scenario(ScenarioKind::CreditWideningPlus100Bp);
    desk
}

fn etf_contribution() -> f64 {
    // The creation fee and half the quoted spread cost 9 bp together.
    ((1.01 / 1.004 - 1.) * 10_000. - 9.) * 0.001
}

fn close(got: f64, expected: f64) {
    assert!(
        (got - expected).abs() <= 2e-10 * expected.abs().max(1.),
        "got {got} expected {expected}"
    );
}

#[test]
fn the_inflation_quote_moves_the_twelve_model_outputs_without_a_thirteenth_addend() {
    let mut desk = credit_desk();
    // Hold out one contribution per tab from the other eleven marked components.
    for (inflation, rate_rest, corridor_rest) in [
        (0.023, 7.847253970521197, 161.66290683877273),
        (0.031, 7.865916963887094, 153.40288598751434),
    ] {
        desk.base_market.inflation_quotes[0].1 = inflation;
        // All three active weight caps bind. Their common magnitude
        // cancels in annual active return divided by tracking error.
        let vol = 0.2 + inflation;
        let risk = 0.2_f64.hypot(0.24).hypot(vol);
        let ir = 0.1 * 12_f64.sqrt() * ((1. + inflation) * 0.2 + 0.49 * 0.24 + 0.8 * vol) / risk;
        close(
            desk.mf_rates_wildcard_ctd_pivot_tarf_bergomi_live_metric(),
            rate_rest + ir,
        );
        close(
            desk.veronesi_conv_lando_gen_gatheral_corridor_live_metric(),
            corridor_rest + etf_contribution(),
        );
    }
}

#[test]
fn named_report_marks_follow_volatility_and_refresh_the_cached_scores() {
    // At 20% and 31% volatility, sum the other marked components in
    // display order. Independent marks below include their display weights.
    let mut desk = credit_desk();
    for (i, vol) in [0.20_f64, 0.31].into_iter().enumerate() {
        desk.base_market.eq_vol = vol;
        let frame = desk.step_tick();
        let sigma = vol * 1.02;
        let vix2 = sigma * sigma + 0.01;
        let forecast = 0.0018 + 0.42 * 0.021 + 0.24 * 0.006 + 0.28 * 0.013 + 0.14 * vix2;
        // The cross-currency quote is par under collateral discounting.
        // On the single curve integrate (0.007 + 0.0006 t) at foreign IBOR.
        let ibor = 0.04_f64 * 0.85 + 0.0055;
        let df5 = (-5. * ibor).exp();
        let annuity = (1. - df5) / ibor;
        let wedge = 200. * (0.007 * annuity + 0.0006 * (annuity - 5. * df5) / ibor);
        // All collateral offsets default exposure. Only the reusable
        // 78% offsets funding on the 4.2-year profile at 18% exposure.
        let funding =
            200. * 0.18 * 4.2 * (0.62 * 0.0012 + (1. - 0.62 * 0.78) * 0.0132 + 0.38 * 0.0215);
        let three_pass_bps = 0.52 * (60. + 20. * sigma) + 0.40 * 39.;
        // Eliminating M from the Bandi–Russell first-order condition
        // gives bias³ = IQ × return noise variance.
        let return_noise = (0.00045 + sigma * 1e-4) / 4600.;
        let sampling_bias = (2.2e-8 * return_noise).cbrt();
        let sparse_vol = (252. * (0.000161 - sampling_bias)).sqrt();
        // Terminal Gaussian credit spread -(100/3.8) ln(1 - 0.52 Phi(-DD^Q))
        // at DD^Q = 2.45 - ((0.38 + 0.1 sigma)(0.48 + sigma) + 0.36) sqrt(3.8).
        let habit_spread = [1.5835280311186448, 1.8953574115679541][i];
        let jump_gap = (-0.08_f64 + 0.12_f64.powi(2) / 2.).exp_m1() + 0.08;
        let drift = 0.04115 - 0.015 - vol * vol / 2. - 0.65 * jump_gap;
        let discrete =
            vol * vol + 0.65 * (0.08_f64.powi(2) + 0.12_f64.powi(2)) + drift * drift / 52.;
        // For V the sum of 52 squared weekly returns, integrate
        // 2 E[V exp(−u² V)] / √π over u ≥ 0 conditional on jump counts.
        // The 76-digit reference gives these √E[V] − E[√V] gaps.
        let convexity_gap = [0.00614121254966218, 0.003599166477735508][i];
        // Direct normal integration of E[(X_0.75 - 0.12)⁺] from a demand
        // shock of 0.19 with reversion 1.4 and volatility 0.26.
        let shortfall = 0.035192926563252535_f64;
        let storage = 79.15 * ((0.04115 + 0.035 - shortfall) * 0.75).exp();
        // Independent 120-digit solutions of the two Black forward delta
        // equations on the ATM-anchored demand smile, put minus call.
        let skew = [0.03448308780022077, 0.05570366440564372][i];
        // After the one-month holding period the two bonds have 11 and
        // 119 monthly loadings left. FX carry cancels in the difference.
        let decay = (-0.26_f64 / 12.).exp();
        let loading = |n| (0..n).fold(0., |b, _| 1. + decay * b);
        let carry_slope = (0.023 + 0.011) * (1. - loading(11) / loading(119));
        // Return and predictor innovations have a regression slope of −2.
        let predictive_slope = 0.038 - 2. * (1. + 3. * 0.92) / 230.;
        // Quarterly growth and inflation shocks 0.00111 and 0.00113.
        // Summing 39 powers of the transition matrix gives the exposure
        // after holding the ten-year bond for one quarter.
        let annual_premium_pct = 3.85281278614605;
        // Direct 92-digit integration of 2Q(K)/(TK²) on [0.90F,1.10F]
        // and the complementary flat-volatility wings outside [0.65F,1.40F].
        let corridor_vol = [0.15334391336638692, 0.20142744571917323][i];
        let lost_variance = [6.76315852446812e-5, 0.0024098000953777566][i];
        for (number, title, other, mark) in [
            (
                39,
                "Corridor-Var",
                [161.5095629254063, 235.14172929653475],
                corridor_vol + etf_contribution(),
            ),
            (
                52,
                "VarSwap-Trunc",
                [8.973827812451598, 9.682441599594156],
                lost_variance,
            ),
            (
                62,
                "Broadie-Jain-VolSwap",
                [57.02095450922096, 43.42278589513545],
                10. * (discrete.sqrt() - convexity_gap) + 0.1 * storage,
            ),
            (
                86,
                "Giglio-Xiu-Three-Pass-PCA",
                [12.12788924637152, 12.632101022911574],
                habit_spread + three_pass_bps * 0.01 + sparse_vol,
            ),
            (
                95,
                "GPP-Demand-Option-Skew",
                [4.886933741137583, 4.700310232315975],
                skew + 10. * carry_slope + predictive_slope + annual_premium_pct,
            ),
            (
                96,
                "Bekaert-Hoerova-VIX-VRP",
                [25.195951409622445, 25.71883078275868],
                // In the pure-jump scenario, power 1 is below β = 1.42 + 0.01.
                (vix2 - forecast) * 100. + 1.43 + wedge + funding,
            ),
        ] {
            let tab = TabId::ALL[number - 1];
            assert!(tab.label().contains(title));
            close(frame.tab_live_metric(tab).unwrap(), other[i] + mark);
        }
        let live = desk.veronesi_conv_lando_gen_gatheral_corridor_live_metric();
        assert_eq!(
            frame.tab_live_metric(TabId::VeronesiConvLandoGenGatheralCorridor),
            Some(live)
        );
    }
}

#[test]
fn a_missing_russian_option_mark_keeps_the_whole_tab_unavailable() {
    let mut desk = credit_desk();
    desk.base_market.inflation_quotes[0].1 = -0.90;
    assert!(
        !desk
            .veronesi_conv_lando_gen_gatheral_corridor_live_metric()
            .is_finite()
    );
    let frame = desk.step_tick();
    assert_eq!(
        frame.tab_live_metric(TabId::VeronesiConvLandoGenGatheralCorridor),
        None
    );
}
