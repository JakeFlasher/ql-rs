use ql_terminal::{DeskWorkstation, ScenarioKind, TabId};

#[test]
fn rkhs_tab_prices_the_annual_par_ois_on_its_actual_clock() {
    let mut desk = DeskWorkstation::new();
    desk.set_scenario(ScenarioKind::CreditWideningPlus100Bp);
    let rate = 0.045;
    desk.base_market.ois_quotes = [rate, 0.049, 0.050];
    let mut score = |year| {
        desk.base_market.ref_date = ql_time::Date::from_ymd(year, 1, 2).unwrap();
        let frame = desk.step_tick();
        let value = frame
            .tab_live_metric(TabId::RkhsFmmVvLsvJltCtdQrhParisianAidNco)
            .unwrap();
        assert_eq!(
            value,
            desk.rkhs_fmm_vv_lsv_jlt_ctd_qrh_parisian_aid_nco_live_metric()
        );
        value
    };
    // At fixed quotes the extra day affects only the OIS contribution.
    // The par identity D(T) (1 + qT) = 1 gives the zero-rate change up
    // to the small ridge penalty.
    let zero = |t: f64| (rate * t).ln_1p() / t;
    let delta = score(2024) - score(2025);
    let expected = zero(366. / 365.) - zero(1.);
    assert!((delta - expected).abs() < 1e-9, "{delta} vs {expected}");
}

#[test]
fn reserve_corridor_uses_its_quoted_fallback_before_adding_the_spread() {
    let metric = DeskWorkstation::poole_whitesell_corridor_reserve_demand_green_shoven_interest_rate_lock_in_mortgage_duration_chapovsky_rennie_tavares_stochastic_intensity_cdo_ren_madan_qian_calibrated_local_stochastic_vol_live_metric_from_market;
    let mut m = DeskWorkstation::new().base_market;
    for bump in [0., 0.01] {
        m.ois_quotes[0] = 0.0425;
        let expected = metric(&m, bump);
        assert!(expected.is_finite());
        for missing in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            m.ois_quotes[0] = missing;
            assert_eq!(metric(&m, bump), expected);
        }
        m.ois_quotes[0] = 0.;
        assert_ne!(metric(&m, bump), expected);
    }
}

#[test]
fn rate_scores_apply_one_credit_shock_and_keep_basis_points_in_display_units() {
    let mut desk = DeskWorkstation::new();
    desk.set_scenario(ScenarioKind::CreditWideningPlus100Bp);
    for (i, (ois, vol, cpi)) in [(0.03_f64, 0.2, 0.023), (0.034, 0.31, 0.031)]
        .into_iter()
        .enumerate()
    {
        desk.base_market.ois_quotes[0] = ois;
        desk.base_market.eq_vol = vol;
        desk.base_market.inflation_quotes[0].1 = cpi;
        let frame = desk.step_tick();

        // Discount a quarter of 150 bp specialness over 7.5 years' duration.
        let rate = ois + 0.01 + 0.05 * cpi;
        let repo = 0.15 - 0.05 * (-0.25 * (rate + 0.01)).exp();
        // Integrate discounted survival until either name defaults.
        // The profiles give the positive and negative exposures in each interval.
        let bank = 0.015 + 0.1 * cpi;
        let decay = rate + bank + 0.03;
        let interval = |a: f64, b: f64, epe, ene| {
            let weight = ((-a * decay).exp() - (-b * decay).exp()) / decay;
            weight * ((0.026 + 0.3 * bank) * epe - (0.008 + 0.6 * bank) * ene)
        };
        let xva =
            interval(0., 0.5, 10., 6.) + interval(0.5, 1., 12., 7.) + interval(1., 2., 8., 5.);
        // Evaluate pre- and post-trade utilities separately from the positive
        // root of a² + (4 + 1/19)a = 4. Only the gain arrives next period.
        let (gain, cost) = [
            (0.019900367196623393, 0.00300259101617183),
            (0.020172157604224746, 0.0030431634412323937),
        ][i];
        // Covariance of the 0–3.25y and 3–3.25y integrated OU rates.
        // Independent quadrature of the product of their Brownian loadings.
        let convexity = [8.078820993790448, 8.0876063359979][i];
        let p = 0.2524925375469229; // Gaussian deficiency probability Φ(−17 / 25.5)
        let corridor = 0.05 * ((ois + 0.01) * 10_000.0 + 50. * p + 6.2 * 4. * p * (1. - p));
        let income_sensitivity = 0.48 + 2. * 0.01;
        // Hedge the spanned part of income in units of financial wealth.
        let income_hedge = (0.45 / 0.55) * (0.35 + 0.01) * (0.24 + 0.02) / (vol * 1.02);
        // Independent integration of the digital loss probability over
        // [3%, 7%] at 20 quarter ends, with jump size 2.10 × 2.8%.
        let spread = 10_000. * 0.8899191964200334 / 2.931634812273222;

        // Excess inventory of 0.04 against the 0.20 threshold.
        let yield_rate = 0.16 * (-0.04_f64 / 0.20).exp();
        let storage = (78. + cpi * 100.) * ((rate + 0.025 - yield_rate) * 0.5).exp();
        // Sum the remaining displayed contributions separately at each quote.
        for (number, label, others, mark) in [
            (
                44,
                "Tuckman-Repo",
                [3.652188382509969, 3.6400208900602795],
                repo + xva + 0.95 * gain - cost,
            ),
            (
                55,
                "SOFR",
                [619.208539661844, 624.0831118276699],
                convexity + 0.1 * storage,
            ),
            (
                135,
                "Poole-Whitesell",
                [129.95896206422276, 130.68933917979786],
                corridor + income_sensitivity + 12. * income_hedge + 0.04 * spread,
            ),
        ] {
            let tab = TabId::ALL[number - 1];
            assert!(tab.label().contains(label), "{}", tab.label());
            let got = frame.tab_live_metric(tab).unwrap();
            assert!(
                (got - (others[i] + mark)).abs() < 2e-9,
                "tab {number}: {got}"
            );
        }
        assert_eq!(
            frame.tab_live_metric(TabId::ALL[54]),
            Some(desk.andersen_sofr_fut_hayre_mbs_pedersen_cdx_dupire_lv_live_metric())
        );
    }

    let warm = desk.step_tick();
    let mut fresh = DeskWorkstation::new();
    fresh.base_market = desk.base_market.clone();
    fresh.set_scenario(desk.scenario);
    let cold = fresh.step_tick();
    for number in [
        31, 44, 55, 58, 77, 100, 106, 113, 123, 125, 127, 129, 131, 133, 135, 141, 145, 147, 148,
        149, 150, 151,
    ] {
        let tab = TabId::ALL[number - 1];
        let expected = cold.tab_live_metric(tab).unwrap();
        assert_eq!(warm.tab_live_metric(tab), Some(expected), "{}", tab.label());
    }
}

#[test]
fn deflation_is_a_basis_shock_and_cannot_turn_volatility_negative() {
    let metric = DeskWorkstation::bauer_rudebusch_qe_signaling_boyarchenko_fuster_lucca_mbs_oas_azizpour_giesecke_schwenkler_default_clustering_bollerslev_todorov_jump_fear_live_metric_from_market;
    let mut m = DeskWorkstation::new().base_market;
    for credit in [0., 0.01] {
        let quote = |m: &mut ql_portfolio::MarketSnapshot, inflation: f64| {
            m.inflation_quotes[0].1 = inflation;
            metric(m, credit)
        };
        let down = quote(&mut m, -0.03);
        let up = quote(&mut m, 0.02);
        // Only the nearby basis changes, with loading 1.35 and display weight 10.
        assert!(
            ((up - down) - 0.05 * 1.35 * 10.).abs() < 1e-10,
            "{up} vs {down}"
        );
    }
}
