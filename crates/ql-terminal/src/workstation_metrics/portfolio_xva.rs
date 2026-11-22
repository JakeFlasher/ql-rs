//! Portfolio allocation, execution, XVA/collateral telemetry, tick evaluation, and dashboard rendering.

use super::helpers::*;
use crate::canvas::{BrailleCanvas, pad_visible};
use crate::live_metrics::{
    ang_piazzesi_bergomi_gordy_pykhtin_kunitomo_gibson_bauer_bekaert_kalkbrener_obizhaeva_bns_merton_live_metric,
    monotone_convex_clark_saccr_rvol_cartea_live_metric, range2, range3,
};
use crate::prelude::*;
use crate::workstation::{CONVERTIBLE_TRADE_ID, ChartCacheEntry, ScenarioFrameCacheEntry};
use crate::{
    ChartMode, DeskWorkstation, MarketSnapshot, ScenarioKind, TabId, WorkstationFrameData,
    render_sparkline,
};
use std::fmt::Write;
use std::sync::Arc;
use std::time::Instant;

impl DeskWorkstation {
    pub(super) fn krd_lpi_coco_bergomi2f_cgmy_gueant_meucci_live_metric(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let r = m.ois_quotes[0] + credit_bump;
        let bg = ql_models::evaluate_bergomi_forward_start_and_var_strip(
            &ql_models::BergomiForwardStartAndVarStripSpec {
                params: ql_models::Bergomi2FParams {
                    xi0: m.eq_vol * m.eq_vol,
                    omega: 1.0,
                    theta: 0.5,
                    k1: 1.2,
                    k2: 2.4,
                    rho12: 0.2,
                    rho_s1: -0.5,
                    rho_s2: -0.3,
                },
                xi_long_run: m.eq_vol * m.eq_vol,
                xi_curve_decay: 1.0,
                forward_start_t1: 0.0,
                expiry_t2: 1.0,
                log_moneyness_k: 0.0,
            },
        )
        .forward_start_implied_vol
        .val();
        let levy = cos_levy_price(
            &VarianceGamma {
                sigma: m.eq_vol.max(1e-4),
                nu: 0.2,
                theta: -0.1,
            },
            m.eq_spot,
            m.eq_spot,
            r,
            0.01,
            1.0,
            ql_instruments::OptionType::Call,
            128,
        )
        .val();
        let cg = evaluate_cgmy_fractional_fft_and_pide(&ql_levy::CgmyFractionalFftAndPideSpec {
            spot: m.eq_spot,
            strikes: vec![m.eq_spot],
            risk_free_rate: r,
            dividend_yield: 0.01,
            expiry: 1.0,
            process: CgmyProcess {
                sigma: m.eq_vol.max(1e-4),
                c: 0.5,
                g: 5.0,
                m: 5.0,
                y: 0.7,
            },
            damping_alpha: 1.0,
            fourier_step_eta: 0.1,
            log_strike_step_lambda: 0.1,
            small_jump_cutoff_eps: 1e-4,
        })
        .frft_call_prices
        .first()
        .copied()
        .unwrap_or(0.0)
        .val();
        let mm = ql_portfolio::solve_gueant_lehalle_bounded_market_making(
            &ql_portfolio::GueantLehalleMarketMakingSpec {
                max_inventory_q: 2,
                current_inventory_q: 0,
                horizon: 1.0,
                num_time_steps: 4,
                volatility: m.eq_vol.max(1e-4),
                risk_aversion_gamma: 0.5,
                intensity_decay_k: 1.5,
                base_intensity_a: 2.0,
                terminal_inventory_penalty: 0.1,
                adverse_selection_zeta: 0.0,
            },
        )
        .current_optimal_bid_offset
        .val();
        let bl = ql_portfolio::solve_meucci_idzorek_black_litterman_and_plausibility(
            &ql_portfolio::MeucciIdzorekBlackLittermanSpec {
                covariance: vec![vec![0.04, 0.01], vec![0.01, 0.09]],
                market_weights: vec![0.6, 0.4],
                risk_aversion_lambda: 2.5,
                tau: 0.05,
                view_matrix_p: vec![vec![1.0, -1.0]],
                view_returns_q: vec![0.03],
                view_confidences: vec![0.65],
            },
        )
        .mahalanobis_plausibility_squared
        .val();
        let coco =
            price_despiegeleer_coco_and_mandatory_convertible(&DeSpiegeleerCoCoMandatoryConvSpec {
                notional: 100.0,
                spot: m.eq_spot,
                risk_free_rate: r,
                dividend_yield: 0.01,
                credit_spread: 0.02,
                maturity: 2.0,
                coupon_rate: 0.05,
                coupon_freq: 2,
                decs_lower_strike: 90.0,
                decs_upper_strike: 110.0,
                vol_lower_strike: m.eq_vol,
                vol_upper_strike: m.eq_vol,
                coco_cet1_trigger_spot: 70.0,
                coco_ponv_trigger_spot: 50.0,
                coco_conversion_floor_price: 60.0,
                coco_equity_vol: m.eq_vol,
            })
            .dual_trigger_coco_value
            .val();
        // Four remaining cross-domain pillars are evaluated on the same
        // live market snapshot (and credit bump) as the existing telemetry.
        let krd = analyze_tuckman_key_rate_durations_and_pca_hedge(&TuckmanKeyRateDurationSpec {
            nss_curve: NelsonSiegelSvensson {
                reference_date: m.ref_date,
                beta0: r + 0.01,
                beta1: -0.01,
                beta2: 0.02,
                beta3: -0.005,
                tau1: 1.5,
                tau2: 4.0,
            },
            cashflow_times: vec![1.0, 2.0, 3.0, 5.0],
            cashflow_amounts: vec![2.0, 2.0, 2.0, 102.0],
            key_rate_tenors: vec![1.0, 2.0, 5.0, 10.0],
            pca_decay_lambda: 0.25,
            benchmark_hedge_tenors: [2.0, 5.0, 10.0],
        })
        .dirty_price
        .val();
        let lpi =
            price_brigo_mercurio_yoy_and_lpi_market_model(&BrigoMercurioInflationMarketModelSpec {
                notional: 1_000_000.0,
                base_cpi: 100.0,
                payment_times: vec![1.0, 2.0, 3.0],
                forward_cpis: vec![102.0, 104.0, 106.0],
                nominal_forward_rates: vec![r; 3],
                nominal_discount_factors: vec![(-r).exp(), (-2.0 * r).exp(), (-3.0 * r).exp()],
                forward_cpi_vols: vec![m.eq_vol; 3],
                nominal_forward_vols: vec![m.eq_vol * 0.5; 3],
                inter_maturity_cpi_corr: 0.5,
                nominal_cpi_corr: 0.2,
                lpi_floor: -0.02,
                lpi_cap: 0.03,
                fixed_swap_rate: 0.02 + credit_bump,
            })
            .fimm_convexity_adjusted_lpi_swap_npv
            .val();
        let cdo =
            price_okane_bespoke_tranche_and_student_t_basket(&OKaneBespokeBaseCorrelationSpec {
                index_detachments: vec![0.03, 0.07, 0.10, 0.15],
                index_base_correlations: vec![0.35, 0.40, 0.45, 0.50],
                index_expected_loss: 0.04 + credit_bump,
                bespoke_hazard_rates: vec![0.02 + credit_bump; 5],
                bespoke_recovery_rate: 0.4,
                bespoke_attachment: 0.03,
                bespoke_detachment: 0.10,
                strike_mapping_exponent_gamma: 1.0,
                student_t_dof_nu: 6.0 + 10.0 * credit_bump,
                maturity: 5.0,
                risk_free_rate: r,
            })
            .student_t_copula_senior_tranche_loss
            .val();
        let fx = evaluate_wystup_fx_accumulator_and_dcd(&WystupFxStructuredProductSpec {
            spot: m.eq_spot,
            accumulator_strike: m.eq_spot * 0.95,
            knockout_barrier: m.eq_spot * 1.10,
            downside_gearing: 2.0,
            domestic_rate: r,
            foreign_rate: 0.01,
            volatility: m.eq_vol.max(1e-4),
            fixing_times: vec![0.25, 0.5, 0.75, 1.0],
            guaranteed_fixings: 1,
            dcd_conversion_strike: m.eq_spot,
            dcd_tenor: 1.0,
        })
        .total_accumulator_npv
        .val();
        let pde = ql_pde::solve_rannacher_crank_nicolson_sinh_pde(&ql_pde::RannacherSinhPdeSpec {
            spot: m.eq_spot,
            strike: m.eq_spot,
            volatility: m.eq_vol.max(1e-4),
            risk_free_rate: r,
            dividend_yield: 0.01,
            expiry: 1.0,
            is_call: true,
            n_space: 31,
            n_time: 8,
            rannacher_steps: 2,
            sinh_concentration: 0.15,
        })
        .pde_price
        .val();
        let mot =
            ql_ad::solve_mot_super_replication_bounds_and_ift(&ql_ad::MotSuperReplicationIftSpec {
                support_grid: vec![0.8, 1.0, 1.2],
                marginal_t1_probs: vec![0.2, 0.5, 0.3],
                marginal_t2_probs: vec![0.25, 0.5, 0.25],
                forward_start_strike: 0.95 + 0.001 * credit_bump,
                entropic_regularization_eps: 0.02,
            })
            .entropic_mot_price
            .val();
        let exotic = ql_dml::evaluate_ift_calibrated_exotic_quote_hedge(
            &ql_dml::IftCalibratedExoticHedgeSpec {
                spot: m.eq_spot,
                risk_free_rate: r,
                expiry: 1.0,
                calibration_strikes: [0.9 * m.eq_spot, m.eq_spot, 1.1 * m.eq_spot],
                market_implied_vols: [m.eq_vol * 1.1, m.eq_vol, m.eq_vol * 1.05],
                exotic_strike: 1.05 * m.eq_spot,
                exotic_power_p: 1.2,
            },
        )
        .exotic_option_price
        .val();
        let revolve = ql_ad::execute_savine_revolve_checkpointed_adjoint(
            &ql_ad::SavineRevolveCheckpointSpec {
                num_time_steps: 8,
                num_checkpoints: 2,
                initial_spot: m.eq_spot,
                drift_rate: r,
                volatility: m.eq_vol.max(1e-4),
                mean_reversion_kappa: 0.5,
                dt: 0.125,
                strike: m.eq_spot,
            },
        )
        .terminal_option_payoff_value
        .val();
        monotone_convex_clark_saccr_rvol_cartea_live_metric(m, credit_bump)
            + bg
            + levy
            + cg
            + mm
            + bl
            + coco
            + krd * 1e-4
            + lpi * 1e-6
            + cdo
            + fx
            + pde
            + mot
            + exotic
            + revolve
    }

    pub fn mbs_io_po_rmv_mo_xva_dilution_sig_garch_pot_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let inf = first_inflation_or(m, 0.023);
        let ie_growth = (0.02 + 0.25 * (inf - 0.023)).clamp(0.005, 0.045);
        let mbs_cpr = (0.06 + 0.5 * (inf - 0.023)).clamp(0.02, 0.20);
        let mbs = ql_fixed_income::analyze_davidson_levin_mbs_io_po_strips(
            &ql_fixed_income::DavidsonLevinIoPoStripMbsSpec {
                notional: 100.0,
                wac_annual: 0.065,
                pass_through_coupon_annual: 0.06,
                current_mortgage_rate: m.ois_quotes[0] + credit_bump,
                discount_rate_annual: m.ois_quotes[0],
                remaining_months: 24,
                loan_age_months: 12,
                turnover_base_cpr: mbs_cpr,
                max_refi_cpr: 0.4,
                refi_slope: 80.0,
                refi_threshold_spread: 0.005,
                burnout_exponent: 1.0,
                rate_bump_bps: 1.0,
            },
        );
        let bond = ql_credit::analyze_duffie_singleton_rmv_rfv_and_cds_basis(
            &ql_credit::DuffieSingletonRecoveryAndCdsBasisSpec {
                face_value: 100.0,
                coupon_rate_annual: 0.05,
                payment_freq_per_year: 2,
                maturity_years: 3.0,
                risk_free_rate: m.ois_quotes[0],
                hazard_rate: 0.02 + credit_bump,
                recovery_rate: 0.4,
                market_bond_price: 98.0,
                repo_funding_spread: 0.005,
            },
        );
        let mo = ql_xva::compute_crepey_bielecki_marshall_olkin_bilateral_xva(
            &ql_xva::CrepeyBieleckiMarshallOlkinBilateralXvaSpec {
                times: vec![0.5, 1.0],
                expected_positive_exposure: vec![1.0, 1.0],
                expected_negative_exposure: vec![0.5, 0.5],
                risk_free_rate: m.ois_quotes[0],
                lambda_institution_idio: 0.01,
                lambda_counterparty_idio: 0.02,
                lambda_common_shock_12: 0.01 + credit_bump,
                recovery_institution: 0.4,
                recovery_counterparty: 0.4,
                recovery_counterparty_simultaneous: 0.3,
                gap_exposure_multiplier: 0.2,
                funding_borrowing_spread: 0.01,
                funding_lending_spread: 0.005,
            },
        );
        let cb = ql_fixed_income::price_sirbu_shreve_dilution_and_makewhole_convertible(
            &ql_fixed_income::SirbuShreveDilutionMakeWholeConvertibleSpec {
                spot: m.eq_spot,
                volatility: m.eq_vol,
                risk_free_rate: m.ois_quotes[0],
                dividend_yield: 0.0,
                credit_spread: 0.02 + credit_bump,
                maturity_years: 2.0,
                par_value: 100.0,
                coupon_rate_annual: 0.03,
                conversion_ratio: 0.8,
                existing_shares_millions: 100.0,
                convertible_issue_count_millions: 10.0,
                debt_relief_retention_fraction: 0.0,
                call_price: 105.0,
                soft_call_trigger_spot: 110.0,
                make_whole_max_bonus_shares: 0.2,
                make_whole_time_decay: 0.2,
                make_whole_moneyness_decay: 0.3,
                tree_steps: 8,
            },
        );
        let sig = ql_models::evaluate_bayer_oberhauser_signature_option_pricing(
            &ql_models::BayerHorvathOberhauserPathSignatureSpec {
                time_grid: vec![0.0, 0.5, 1.0],
                sample_paths: vec![vec![m.eq_spot, m.eq_spot * 1.01, m.eq_spot]],
                strike: m.eq_spot,
                discount_factor: (-m.ois_quotes[0]).exp(),
                ridge_lambda: 1e-6,
            },
        );
        let hn = ql_vol::evaluate_heston_nandi_and_tsay_dcc_garch(
            &ql_vol::HestonNandiTsayDccGarchSpec {
                spot: m.eq_spot,
                strike: m.eq_spot,
                daily_risk_free_rate: m.ois_quotes[0] / 252.0,
                days_to_maturity: 30,
                initial_daily_variance: m.eq_vol * m.eq_vol / 252.0,
                omega: 1e-5,
                alpha: 0.05,
                beta: 0.9,
                gamma_asymmetry: 0.2,
                asset1_returns: vec![0.01],
                asset2_returns: vec![0.008],
                dcc_a: 0.02,
                dcc_b: 0.95,
            },
        );
        let pot = ql_portfolio::evaluate_mcneil_embrechts_pot_gpd_and_christoffersen_backtest(
            &ql_portfolio::McNeilEmbrechtsPotGpdBacktestSpec {
                historical_losses: vec![1.0, 2.0, 3.0, 4.0, 5.0],
                threshold_u: 1.0,
                confidence_alpha: 0.95,
                spectral_risk_aversion_k: 2.0,
                backtest_var_threshold: 3.0,
            },
        );
        let rie = ql_portfolio::solve_potters_bouchaud_rie_nonlinear_shrinkage(
            &ql_portfolio::PottersBouchaudRieCovarianceSpec {
                sample_covariance: vec![vec![0.04 + credit_bump, 0.01], vec![0.01, 0.09]],
                num_observations_t: 100,
            },
        );
        let pin = ql_portfolio::evaluate_ohara_ekop_kyle_microstructure_and_etf_band(
            &ql_portfolio::OharaEkopKyleMicrostructureSpec {
                fundamental_value_std: 1.0,
                noise_trader_volume_std: 2.0,
                alpha_info_event_prob: 0.2,
                delta_bad_news_prob: 0.4,
                mu_informed_arrival_rate: 1.0,
                epsilon_uninformed_buy_rate: 2.0,
                epsilon_uninformed_sell_rate: 2.0,
                fundamental_low: 95.0,
                fundamental_high: 105.0,
                position_value: 100.0,
                return_vol_daily: 0.02,
                z_score_alpha: 2.0,
                mean_relative_spread: 0.01,
                std_relative_spread: 0.002,
                etf_price: m.eq_spot,
                etf_inav: 100.0,
                ap_creation_fee_bps: 5.0,
                basket_spread_bps: 2.0,
                etf_spread_bps: 3.0,
            },
        );
        let gp = ql_portfolio::solve_garleanu_pedersen_dynamic_aim_portfolio(
            &ql_portfolio::GarleanuPedersenDynamicAimPortfolioSpec {
                covariance: vec![vec![0.04, 0.01], vec![0.01, 0.09]],
                current_weights: vec![0.5, 0.5],
                slow_alpha_vector: vec![0.03, 0.02],
                fast_alpha_vector: vec![0.01, 0.02],
                slow_mean_reversion_phi: 0.1,
                fast_mean_reversion_phi: 0.5,
                risk_aversion_gamma: 2.0,
                transaction_cost_kappa: 0.1,
                discount_rate_r: m.ois_quotes[0],
            },
        );
        let br = ql_portfolio::evaluate_bacon_carino_brinson_and_karnosky_singer_attribution(
            &ql_portfolio::BaconCarinoMultiPeriodBrinsonSpec {
                portfolio_weights_by_period: vec![vec![0.5, 0.5]],
                benchmark_weights_by_period: vec![vec![0.5, 0.5]],
                portfolio_returns_by_period: vec![vec![0.1, 0.02]],
                benchmark_returns_by_period: vec![vec![0.08, 0.01]],
                fx_spot_returns_by_sector: vec![0.01],
                foreign_cash_rates_by_sector: vec![0.02],
                domestic_cash_rate: m.ois_quotes[0],
            },
        );
        let ie = ql_ad::solve_penman_damodaran_riv_aeg_and_implied_erp_ift(
            &ql_ad::PenmanDamodaranResidualIncomeIerpSpec {
                initial_book_value: 100.0,
                forecast_roe_schedule: vec![0.12, 0.11],
                payout_ratio_schedule: vec![0.4, 0.4],
                terminal_roe: 0.1,
                terminal_growth_rate: ie_growth,
                risk_free_rate: m.ois_quotes[0],
                equity_beta: 1.1,
                observed_market_price: 110.0,
            },
        );
        mbs.io_strip_price
            + bond.raw_cds_bond_basis
            + mo.total_bilateral_xva
            + cb.make_whole_enhanced_price
            + sig.signature_linear_functional_price
            + hn.heston_nandi_call_price
            + pot.pot_gpd_expected_shortfall
            + rie.rie_portfolio_variance
            + pin.ekop_pin
            + gp.next_period_optimal_weights[0]
            + br.carino_linked_selection_total
            + ie.implied_erp
    }

    pub fn mbs_io_po_rmv_mo_xva_dilution_sig_garch_pot_live_metric(&self) -> f64 {
        self.eval_live_metric(
            Self::mbs_io_po_rmv_mo_xva_dilution_sig_garch_pot_live_metric_from_market,
        )
    }

    pub(super) fn rkhs_fmm_vv_lsv_jlt_ctd_qrh_parisian_aid_nco_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let rk = ql_curves::calibrate_filipovic_rkhs_smooth_yield_curve(
            &ql_curves::FilipovicRkhsYieldCurveSpec {
                cashflow_times: vec![1.0, 2.0],
                instrument_cashflow_matrix: vec![vec![1.0, 0.0], vec![0.0, 1.0]],
                instrument_dirty_prices: vec![m.ois_quotes[0], m.ois_quotes[1]],
                decay_alpha: 1.0,
                ridge_penalty_lambda: 1e-8,
                query_times: vec![1.0, 2.0],
            },
        );
        let fmm = ql_rates::price_lyashenko_mercurio_fmm_caplet_and_swaption(
            &ql_rates::LyashenkoMercurioFmmSpec {
                notional: 1.0,
                exercise_time_t0: 1.0,
                period_accruals: vec![0.5, 0.5],
                forward_rates: vec![m.ois_quotes[1], m.ois_quotes[1]],
                discount_factors: vec![0.98, 0.96],
                fmm_volatilities: vec![m.eq_vol, m.eq_vol],
                displacement_shift: 0.0,
                inter_period_correlation_decay: 1.0,
                strike: m.ois_quotes[1],
                is_payer_or_caplet: true,
            },
        );
        let vv = ql_fx::evaluate_castagna_full_vanna_volga_hedge_and_barrier(
            &ql_fx::CastagnaFullVannaVolgaHedgeSpec {
                spot: m.eq_spot,
                r_dom: m.ois_quotes[0],
                r_for: 0.01,
                expiry: 1.0,
                atm_vol: m.eq_vol,
                rr_25d: 0.0,
                bf_25d: 0.0,
                target_strike: m.eq_spot,
                knockout_barrier: m.eq_spot * 1.2,
                unwind_attenuation_factor: 0.5,
                is_up_and_out: true,
                is_call: true,
            },
        );
        let lsv = ql_vol::evaluate_guyon_markovian_projection_lsv_smile(
            &ql_vol::GuyonMarkovianProjectionLsvSpec {
                forward: 100.0,
                strike: 100.0,
                expiry: 1.0,
                forward_start_t1: 0.25,
                atm_vol: m.eq_vol,
                market_atm_skew: -0.1,
                market_atm_curvature: 0.1,
                sv_v0: m.eq_vol * m.eq_vol,
                sv_kappa: 1.0,
                sv_eta: 0.3,
                sv_rho: -0.5,
                sv_mixing_weight_eta: 0.5,
            },
        );
        let jlt = ql_credit::evaluate_jlt_rating_migration_and_crcva(
            &ql_credit::JarrowLandoTurnbullRatingMigrationSpec {
                initial_rating_index: 0,
                physical_generator_4x4: [
                    [-0.1, 0.08, 0.01, 0.01],
                    [0.02, -0.08, 0.04, 0.02],
                    [0.0, 0.02, -0.05, 0.03],
                    [0.0, 0.0, 0.0, 0.0],
                ],
                risk_premium_multipliers: [1.0, 1.1, 1.2],
                recovery_rate: 0.4,
                risk_free_rate: m.ois_quotes[0],
                maturity: 5.0,
                base_coupon_rate: 0.03,
                hy_downgrade_stepup_spread: 0.01,
                counterparty_epe_notional: 1.0,
            },
        );
        let ctd = ql_xva::compute_brigo_pallavicini_ctd_collateral_and_closeout_xva(
            &ql_xva::BrigoPallaviciniCtdCollateralXvaSpec {
                notional_mtm: 1.0,
                maturity: 1.0,
                num_steps: 8,
                base_ois_rate: m.ois_quotes[0],
                csa_spread_ccy1: 0.001,
                csa_spread_ccy2: 0.002,
                csa_spread_ccy3: 0.003,
                csa_mean_reversion: 1.0,
                csa_vol_ccy1: 0.01,
                csa_vol_ccy2: 0.01,
                csa_vol_ccy3: 0.01,
                csa_correlation: 0.2,
                cpty_hazard_rate: 0.02,
                cpty_lgd: 0.6,
                own_hazard_rate: 0.01,
                own_lgd: 0.6,
                exposure_volatility: 0.1,
            },
        );
        let qrh = ql_models::evaluate_gatheral_rosenbaum_joint_spx_vix_qrh(
            &ql_models::GatheralRosenbaumJointSpxVixQrhSpec {
                params: ql_models::QuadraticRoughHestonParams {
                    hurst: 0.1,
                    nu: 0.3,
                    lambda: 1.0,
                    a: 1.0,
                    b: 0.0,
                    c: 0.04,
                    z0: 0.0,
                },
                spot: 100.0,
                spx_strike: 100.0,
                vix_strike: 0.2,
                expiry: 1.0,
                rate: m.ois_quotes[0],
            },
        );
        let par = ql_exotics::price_chesney_yor_cumulative_parisian_and_rainbow(
            &ql_exotics::ChesneyYorCumulativeParisianRainbowSpec {
                spot_1: 100.0,
                spot_2: 102.0,
                strike: 100.0,
                par_barrier: 120.0,
                excursion_window_d: 0.1,
                vol_1: m.eq_vol,
                vol_2: m.eq_vol,
                div_1: 0.0,
                div_2: 0.0,
                correlation: 0.5,
                risk_free_rate: m.ois_quotes[0],
                expiry: 1.0,
                is_up_and_out: true,
            },
        );
        let aid = ql_commodities::price_aid_carmona_structural_electricity_stack(
            &ql_commodities::AidCarmonaStructuralElectricityStackSpec {
                gas_forward: m.fwd_quotes[0] * 1000.0,
                gas_vol: 0.3,
                base_heat_rate: 2.0,
                total_capacity_mw: 100.0,
                baseline_capacity_anchor_mw: 50.0,
                expected_load_mw: 80.0,
                expected_renewable_gen_mw: 20.0,
                residual_load_vol_mw: 10.0,
                stack_convexity_alpha: 1.0,
                negative_price_floor_depth: 5.0,
                curtailment_beta: 1.0,
                load_gas_correlation: 0.2,
                power_option_strike: 50.0,
                spike_threshold_price: 100.0,
                risk_free_rate: m.ois_quotes[0],
                expiry: 1.0,
            },
        );
        let imp = ql_portfolio::solve_bouchaud_webster_square_root_and_propagator_execution(
            &ql_portfolio::BouchaudWebsterPropagatorImpactSpec {
                metaorder_size_q: 1.0,
                daily_volume_vd: 10.0,
                daily_volatility_sigma: 0.2,
                y_prefactor: 1.0,
                propagator_exponent_beta: 0.5,
                propagator_scale_g0: 1.0,
                regularization_tau0: 0.01,
                temporary_impact_eta: 0.1,
                risk_aversion_lambda: 0.1,
                horizon: 1.0,
                num_slices: 8,
            },
        );
        let nco = ql_portfolio::solve_lopez_de_prado_denoised_nco_allocation(
            &ql_portfolio::LopezDePradoNcoDenoisedSpec {
                covariance: vec![
                    vec![0.04 + credit_bump, 0.01],
                    vec![0.01, 0.09 + credit_bump],
                ],
                expected_returns: vec![0.05, 0.06],
                sample_ratio_q: 2.0,
                denoising_alpha: 0.5,
                num_clusters: 2,
            },
        );
        let dml = ql_dml::evaluate_glasserman_savine_hybrid_pw_lrm_and_dml(
            &ql_dml::GlassermanSavineHybridPwLrmSpec {
                spot: 100.0,
                strike: 100.0,
                rate: m.ois_quotes[0],
                div_yield: 0.0,
                volatility: m.eq_vol,
                expiry: 1.0,
                digital_smoothing_eps: 0.5,
                dml_differential_weight_gamma: 1.0,
            },
        );
        rk.query_zero_rates[0].val()
            + fmm.backward_looking_rfr_caplet_npv.val()
            + vv.exact_vv_vanilla_price.val()
            + lsv.lsv_reconstructed_implied_vol.val()
            + jlt.rating_migration_adjusted_crcva.val()
            + ctd.ctd_collateral_switch_option_value.val()
            + qrh.vix_futures_fair_value.val()
            + par.rainbow_call_on_max.val()
            + aid.structural_power_forward.val()
            + imp.optimal_propagator_cost.val()
            + nco.nco_portfolio_volatility.val()
            + dml.hybrid_pw_lrm_digital_delta.val()
            + credit_bump
            + Self::krd_lpi_coco_bergomi2f_cgmy_gueant_meucci_live_metric(m, credit_bump) * 1e-3
    }

    pub fn rkhs_fmm_vv_lsv_jlt_ctd_qrh_parisian_aid_nco_live_metric(&self) -> f64 {
        self.eval_live_metric(
            Self::rkhs_fmm_vv_lsv_jlt_ctd_qrh_parisian_aid_nco_live_metric_from_market,
        )
    }

    pub fn romer_taylor_damodaran_crp_christoffersen_var_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        Self::romer_taylor_damodaran_crp_christoffersen_var_live_metric_from_market_with_bump(
            m,
            credit_bump,
        )
    }

    pub fn romer_taylor_damodaran_crp_christoffersen_var_live_metric_from_market_with_bump(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let r = m.ois_quotes.first().copied().unwrap_or(0.03);
        let spot = m.eq_spot.max(1e-6);
        let vol = m.eq_vol.max(1e-4);
        let inf = m.inflation_quotes.first().map(|(_, x)| *x).unwrap_or(0.023);
        let taylor = ql_curves::evaluate_romer_veronesi_taylor_rule_macro_yield_curve(
            &ql_curves::RomerVeronesiTaylorRuleMacroCurveSpec {
                natural_real_rate_r_star: r - inf,
                inflation_target_pi_star: 0.02,
                current_inflation: inf,
                current_output_gap: 0.01,
                taylor_inflation_weight_phi_pi: 1.5,
                taylor_output_weight_phi_y: 0.5,
                inflation_mean_reversion: 0.4,
                output_gap_mean_reversion: 0.3,
                inflation_vol: vol,
                output_gap_vol: vol * 0.5,
                market_price_of_inflation_risk: 0.2,
                zlb_floor_rate: 0.0,
                maturities: vec![1.0, 5.0, 10.0],
            },
        );
        let dam = ql_credit::evaluate_damodaran_rsm_country_risk_and_debt_modification(
            &ql_credit::DamodaranRsmCountryRiskAndDebtModSpec {
                mature_market_erp: 0.05,
                sovereign_cds_spread: 0.012 + credit_bump,
                sovereign_default_drag_bps: 20.0,
                emerging_equity_vol: vol * 1.4,
                emerging_govt_bond_vol: vol.max(0.01),
                firm_domestic_revenue_share: 0.6,
                ebit_operating_income: 12.0,
                annual_interest_expense: 3.0,
                original_debt_carrying_value: 100.0,
                original_effective_interest_rate: r,
                modified_cashflows: vec![4.0, 4.0, 104.0],
                modified_payment_times: vec![1.0, 2.0, 3.0],
                modification_fees_paid: 1.0,
            },
        );
        let var = ql_portfolio::evaluate_christoffersen_bouchaud_var_backtest_and_cumulant_es(
            &ql_portfolio::ChristoffersenBouchaudVarBacktestAndCumulantSpec {
                total_days_t: 250,
                count_n00: 220.0,
                count_n01: 8.0,
                count_n10: 8.0,
                count_n11: 14.0,
                var_tail_probability_p: 0.05,
                portfolio_mean_loss: 0.0,
                portfolio_std_loss: 1.0 + vol,
                loss_skewness_gamma1: 0.2,
                loss_excess_kurtosis_gamma2: 0.4,
            },
        );
        let lvar = ql_portfolio::evaluate_foucault_vandermerwe_lob_schedule_and_lvar(
            &ql_portfolio::FoucaultVanDerMerweLobLiquidityLvarSpec {
                mid_price: spot,
                fundamental_volatility: vol,
                informed_trader_share_pi: 0.25,
                exponential_order_size_rate_lambda: 0.8,
                order_processing_fee_c: 0.0002,
                position_notional: 1_000_000.0,
                mean_relative_bid_ask_spread: 0.001,
                std_relative_bid_ask_spread: 0.0004,
                spread_tail_scaling_a: 1.5,
                confidence_z_alpha: 2.33,
                liquidation_horizon_days: 5.0,
                market_adv_notional: 10_000_000.0,
                permanent_impact_gamma: 0.02,
            },
        );
        let pt = ql_portfolio::evaluate_barberis_jin_wang_prospect_overhang_and_skew_anomaly(
            &ql_portfolio::BarberisJinWangProspectAnomalySpec {
                current_price: spot,
                reference_purchase_price: 95.0,
                return_volatility: vol,
                return_skewness: 0.8,
                prospect_loss_aversion_lambda: 2.25,
                prospect_diminishing_sensitivity_alpha: 0.88,
                prelec_probability_weighting_gamma: 0.7,
                mental_accounting_integration_b0: 0.4,
                capm_beta: 1.1,
                equity_risk_premium: 0.05,
            },
        );
        let regret = ql_portfolio::evaluate_hart_mascolell_regret_matching_allocation(
            &ql_portfolio::HartMasColellRegretMatchingPortfolioSpec {
                strategy_payoff_history: vec![
                    [0.02, 0.01, 0.03],
                    [0.01, 0.02, 0.0],
                    [0.03, 0.01, 0.02],
                ],
                realized_action_weights_history: vec![
                    [0.4, 0.3, 0.3],
                    [0.3, 0.4, 0.3],
                    [0.3, 0.3, 0.4],
                ],
                regret_inertia_mu: 1.0,
                exploration_epsilon: 0.01,
            },
        );
        let forensic = ql_ad::evaluate_beneish_wahlen_forensic_mscore_and_hkas32_bifurcation(
            &ql_ad::BeneishWahlenHkas32ForensicBifurcationSpec {
                dsri: 1.1,
                gmi: 1.05,
                aqi: 1.2,
                sgi: 1.15,
                depi: 1.03,
                sgai: 1.02,
                lvgi: 1.1,
                tata: 0.03,
                net_income: 10.0,
                operating_cash_flow: 8.0,
                average_total_assets: 200.0,
                convertible_issue_proceeds: 100.0,
                convertible_face_value: 100.0,
                contractual_coupon_rate: 0.03,
                comparable_straight_debt_yield: r + credit_bump,
                direct_issuance_transaction_costs: 1.0,
                maturity_years: 5,
            },
        );
        let camp = ql_portfolio::evaluate_colin_bacon_campisi_fixed_income_attribution(
            &ql_portfolio::ColinBaconCampisiFixedIncomeAttributionSpec {
                portfolio_total_return: 0.042 + credit_bump,
                benchmark_total_return: 0.035,
                portfolio_coupon_yield: 0.04,
                benchmark_coupon_yield: 0.035,
                portfolio_eff_duration: 5.2,
                benchmark_eff_duration: 5.0,
                portfolio_spread_duration: 4.0,
                benchmark_spread_duration: 4.2,
                parallel_treasury_shift: 0.005,
                portfolio_key_rate_twist_shift: 0.001,
                benchmark_key_rate_twist_shift: 0.001,
                portfolio_credit_spread_change: 0.002,
                benchmark_credit_spread_change: 0.002,
                fx_spot_return: 0.01,
                domestic_cash_rate: r,
                foreign_cash_rate: 0.032,
            },
        );
        let heck = ql_dml::evaluate_greene_wooldridge_heckman_survivorship_and_gmm(
            &ql_dml::GreeneWooldridgeHeckmanSelectionGmmSpec {
                selection_z_scores: vec![-0.5, 0.0, 0.5, 1.0],
                factor_exposures_x: vec![0.5, 1.0, 1.5, 2.0],
                observed_returns_y: vec![0.02, 0.04, 0.06, 0.09],
                gmm_moment_conditions_bar_g: [0.01, -0.02, 0.015],
                gmm_weighting_matrix_diag: [2.0, 1.5, 1.0],
                sample_size_n: 100.0,
            },
        );
        let en = ql_dml::solve_hastie_tibshirani_elastic_net_and_gcv(
            &ql_dml::HastieTibshiraniElasticNetGcvSpec {
                design_matrix_x: vec![
                    [1.0, 0.2, 0.1],
                    [1.0, 0.4, 0.5],
                    [1.0, 0.6, 0.2],
                    [1.0, 0.8, 0.9],
                ],
                response_y: vec![0.1, 0.2, 0.3, 0.4],
                l1_penalty_lambda1: 0.05 + credit_bump,
                l2_penalty_lambda2: 0.1,
                smoothing_eps: 1e-4,
            },
        );
        let cb = ql_fixed_income::evaluate_an_daoquan_clifford_chance_resettable_convertible(
            &ql_fixed_income::AnDaoquanCliffordChanceResettableCbSpec {
                spot_price: spot,
                initial_conversion_price: 100.0,
                book_value_per_share_bps: 80.0,
                avg_20day_price: spot * 0.95,
                face_value: 100.0,
                coupon_rate: 0.02,
                redemption_maturity_price: 105.0,
                put_back_trigger_ratio: 0.7,
                put_back_price: 103.0,
                soft_call_trigger_ratio: 1.3,
                soft_call_price: 105.0,
                stock_volatility: vol,
                risk_free_rate: r,
                credit_spread: 0.01 + credit_bump,
                maturity: 3.0,
            },
        );
        let bail = ql_credit::evaluate_fsb_finma_gsib_resolution_bail_in_waterfall(
            &ql_credit::FsbFinmaGsibResolutionBailInWaterfallSpec {
                total_rwa: 1000.0,
                pre_resolution_cet1: 120.0,
                at1_principal: 50.0,
                tier2_principal: 60.0,
                senior_tlac_principal: 100.0,
                valuation_loss_shock: 0.08 + credit_bump,
                target_post_resolution_cet1_ratio: 0.1,
                liquidation_insolvency_haircut: 0.4,
                existing_share_count: 100.0,
                bail_in_conversion_discount: 0.2 + credit_bump * 0.01,
            },
        );
        taylor.macro_affine_zero_yields.iter().copied().sum::<f64>()
            + dam.country_risk_premium_crp
            + var.cornish_fisher_var
            + lvar.total_liquidity_adjusted_var_lvar * 1e-6
            + pt.bjw_equilibrium_expected_excess_return
            + regret.hannan_external_regret_per_period
            + forensic.beneish_8var_m_score
            + camp.total_active_local_return
            + heck.heckman_corrected_alpha
            + en.generalized_cross_validation_gcv
            + cb.three_line_duplex_fair_value * 1e-3
            + bail.post_bail_in_creditor_ownership_share
            + bail.ncwo_compensation_shortfall * 1e-3
            + dam.total_cost_of_equity_ke
            + dam.extinguishment_gain_or_loss * 1e-3
            + forensic.manipulation_probit_probability
            + forensic.year1_effective_interest_expense * 1e-2
            + camp.active_security_selection_residual
            + camp.karnosky_singer_unhedged_currency_surprise
    }

    pub fn romer_taylor_damodaran_crp_christoffersen_var_live_metric(&self) -> f64 {
        self.eval_live_metric(
            Self::romer_taylor_damodaran_crp_christoffersen_var_live_metric_from_market,
        )
    }

    pub fn hagan_west_ctd_switch_afv_cb_kth_default_sa_cva_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let (inflation, r) = inflation_adjusted_ois_rate(m, credit_bump);
        let spot = clamped_spot(m, 50.0);
        let vol = m.eq_vol.max(0.15);
        let hw = ql_curves::evaluate_hagan_west_monotone_convex_forward_curve(
            &ql_curves::HaganWestMonotoneConvexCurveSpec {
                knot_tenors: [0.0, 1.0, 2.0, 3.0],
                discrete_forwards: [r, r + 0.008, r + 0.012],
                eval_tenor: 1.4,
            },
        );
        let ctd = ql_fixed_income::evaluate_fabozzi_treasury_futures_ctd_and_switch_option(
            &ql_fixed_income::FabozziTreasuryFuturesCtdSwitchSpec {
                bond_coupons: [0.06, 0.045],
                bond_maturities: [7.0, 9.5],
                bond_clean_prices: [101.0 - r * 20.0, 94.5 - r * 25.0],
                bond_modified_durations: [5.8, 7.6],
                futures_price: 100.2 - r * 15.0,
                delivery_horizon_years: 0.25,
                repo_rate: r,
                yield_volatility: 0.01,
            },
        );
        let afv = ql_fixed_income::evaluate_ayache_forsyth_vetzal_default_coupled_cb(
            &ql_fixed_income::AyacheForsythVetzalConvertibleSpec {
                spot_price: spot,
                bond_par: 100.0,
                coupon_rate: 0.04,
                conversion_ratio: 1.0,
                maturity_years: 3.0,
                risk_free_rate: r,
                dividend_yield: 0.015,
                equity_volatility: vol,
                hazard_rate: 0.025 + credit_bump,
                bond_recovery_rate: 0.4,
                equity_default_jump_loss_eta: 0.7,
            },
        );
        let kth = ql_credit::evaluate_lando_schonbucher_kth_to_default_basket(
            &ql_credit::LandoSchonbucherBasketDefaultSpec {
                obligor_hazard_rates: [
                    0.015 + credit_bump,
                    0.02 + credit_bump,
                    0.025 + credit_bump,
                    0.03 + credit_bump,
                ],
                factor_loading_beta: 0.5,
                recovery_rate: 0.4,
                risk_free_rate: r,
                maturity_years: 5.0,
            },
        );
        let sacva = ql_xva::evaluate_gregory_sa_cva_and_euler_netting_allocation(
            &ql_xva::GregorySaCvaEulerNettingSpec {
                cva_delta_sensitivities: [10.0 + r * 10.0, 8.0],
                cva_hedge_sensitivities: [6.0, 5.0],
                delta_risk_weights: [0.05, 0.06],
                intra_bucket_corr_rho: 0.5,
                cva_vega_sensitivity: 4.0 + vol * 5.0,
                vega_risk_weight: 0.1,
                subportfolio_exposures: [20.0, 15.0, 10.0],
                exposure_corr_3x3: [[1.0, 0.3, 0.1], [0.3, 1.0, 0.2], [0.1, 0.2, 1.0]],
                cpty_hazard_rate: 0.02 + credit_bump,
                cpty_lgd: 0.6,
                horizon_years: 3.0,
            },
        );
        let kirk = ql_commodities::evaluate_eydeland_gibson_schwartz_and_kirk_spread(
            &ql_commodities::EydelandGibsonSchwartzKirkSpreadSpec {
                spot_price: 55.0 + inflation * 50.0,
                initial_convenience_yield: 0.06,
                mean_reversion_kappa: 1.2,
                long_run_convenience_yield: 0.05,
                spot_volatility: 0.32,
                convenience_yield_vol: 0.20,
                spot_cy_correlation: 0.4,
                risk_free_rate: r,
                maturity_years: 1.0,
                fuel_futures_price: 6.0,
                heat_rate_multiplier: 7.5,
                fixed_strike_cost: 5.0,
                fuel_volatility: 0.28,
                power_fuel_correlation: 0.6,
            },
        );
        let fx = ql_fx::evaluate_clark_wystup_fx_vanna_volga_smile(
            &ql_fx::ClarkWystupFxVannaVolgaSmileSpec {
                spot_fx: 1.10 + r * 0.1,
                domestic_rate: r,
                foreign_rate: 0.015,
                expiry_years: 1.0,
                atm_vol: 0.10 + vol * 0.1,
                risk_reversal_25d: 0.012,
                butterfly_25d: 0.004,
                target_strike: 1.14,
            },
        );
        let nap = ql_exotics::evaluate_bouzoubaa_napoleon_and_reverse_cliquet(
            &ql_exotics::BouzoubaaNapoleonReverseCliquetSpec {
                period_returns: vec![0.03, -0.04 - credit_bump, 0.02, -0.025],
                napoleon_fixed_coupon: 0.08,
                global_floor: 0.0,
                local_cap: 0.04,
                local_floor: -0.04,
                forward_volatility: vol,
                forward_skew: -0.15,
                risk_free_rate: r,
                maturity_years: 2.0,
            },
        );
        let tc = ql_portfolio::evaluate_grinold_qian_transfer_coefficient_and_flam(
            &ql_portfolio::GrinoldQianTransferCoefficientFlAmSpec {
                information_coefficient_ic: 0.06,
                breadth_br: 100.0,
                target_active_risk: 0.04 + r * 0.1,
                residual_volatilities: [0.15, 0.20, 0.18],
                alpha_forecasts: [0.03, 0.02, -0.025],
                constrained_active_weights: [0.12, 0.05, -0.08],
            },
        );
        let ep = ql_portfolio::evaluate_meucci_relative_entropy_view_pooling(
            &ql_portfolio::MeucciEntropyPoolingViewSpec {
                prior_probabilities: [0.25, 0.25, 0.25, 0.25],
                scenario_returns: [-0.04, 0.01, 0.03, 0.08 + r * 0.1],
                target_view_return: 0.035,
                view_confidence: 0.75,
            },
        );
        let krr = ql_dml::evaluate_hastie_kernel_ridge_and_exact_loocv(
            &ql_dml::HastieKernelRidgeLoocvSpec {
                feature_x: [-1.0, -0.3, 0.4, 1.1],
                target_y: [0.8 + r, 0.2, 0.5, 1.3],
                rbf_bandwidth_ell: 0.8,
                ridge_penalty_lambda: 0.15,
            },
        );
        let eva = ql_models::evaluate_koller_mckinsey_kvd_dcf_and_eva_valuation(
            &ql_models::KollerMckinseyKvdEvaValuationSpec {
                invested_capital_0: 500.0,
                noplat_1: 75.0 + spot * 0.05,
                ronic: 0.16,
                wacc: 0.09 + r * 0.2,
                perpetual_growth_g: 0.04,
                net_debt: 150.0,
                diluted_shares: 50.0,
            },
        );
        hw.eval_discount_factor
            + ctd.switch_adjusted_theoretical_futures * 0.01
            + afv.afv_convertible_fair_value * 0.01
            + kth.first_to_default_spread_bps * 0.001
            + sacva.total_sa_cva_capital
            + kirk.kirk_spark_spread_call_pv * 0.1
            + fx.vanna_volga_call_price * 10.0
            + nap.napoleon_capital_protected_note_pv
            + tc.expected_constrained_alpha * 10.0
            + ep.posterior_expected_return * 10.0
            + krr.loocv_shortcut_mse
            + eva.intrinsic_share_price * 0.1
    }

    pub fn hagan_west_ctd_switch_afv_cb_kth_default_sa_cva_live_metric(&self) -> f64 {
        self.eval_live_metric(
            Self::hagan_west_ctd_switch_afv_cb_kth_default_sa_cva_live_metric_from_market,
        )
    }

    pub fn brigo_csa_ctd_callable_oas_jlt_corridor_lsm_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let (inflation, r) = inflation_adjusted_ois_rate(m, credit_bump);
        let spot = clamped_spot(m, 50.0);
        let vol = m.eq_vol.max(0.15);

        let csa = ql_curves::evaluate_brigo_gregory_multicurrency_csa_ctd(
            &ql_curves::BrigoGregoryMultiCurrencyCsaCtdSpec {
                domestic_ois_rate: r,
                foreign_ois_rate: r - 0.012,
                xccy_basis_spread: -0.0025 - credit_bump * 0.2,
                csa_spread_volatility: 0.0065 + vol * 0.01,
                spot_fx: 1.085,
                maturity_years: 5.0,
                promised_cashflow: 100.0,
            },
        );
        let oas = ql_fixed_income::evaluate_fabozzi_callable_putable_oas_and_convexity(
            &ql_fixed_income::FabozziCallablePutableOasSpec {
                initial_short_rate: r,
                rate_drift_per_year: 0.002,
                short_rate_vol: 0.18 + vol * 0.1,
                oas_spread: 0.006 + credit_bump,
                coupon_rate: 0.055,
                call_strike_price: 100.5,
                put_strike_price: 99.5,
                maturity_years: 3.0,
                yield_shift_dy: 0.0025,
            },
        );
        let jlt = ql_credit::evaluate_lando_jlt_markov_rating_migration(
            &ql_credit::LandoJltMarkovMigrationSpec {
                ig_to_hy_rate: 0.045 + credit_bump * 2.0,
                ig_to_default_rate: 0.002 + credit_bump * 0.5,
                hy_to_ig_rate: 0.030,
                hy_to_ccc_rate: 0.080 + credit_bump * 2.0,
                hy_to_default_rate: 0.025 + credit_bump,
                ccc_to_hy_rate: 0.040,
                ccc_to_default_rate: 0.140 + credit_bump * 3.0,
                risk_premium_multiplier_pi: 1.45,
                recovery_rate: 0.40,
                risk_free_rate: r,
                horizon_years: 3.0,
            },
        );
        let corr_vs = ql_vol::evaluate_gatheral_bergomi_variance_swap_and_corridor(
            &ql_vol::GatheralBergomiVarianceSwapCorridorSpec {
                forward_price: spot,
                risk_free_rate: r,
                maturity_years: 1.0,
                atm_vol: vol,
                skew_slope_beta: -0.15,
                smile_curvature_gamma: 0.08,
                strike_grid: vec![spot * 0.80, spot * 0.90, spot, spot * 1.10, spot * 1.20],
                corridor_lower_barrier: spot * 0.85,
                corridor_upper_barrier: spot * 1.15,
            },
        );
        let lsm = ql_pde::evaluate_glasserman_lsm_and_rogers_dual_bound(
            &ql_pde::GlassermanLsmDualUpperBoundSpec {
                spot_price: spot,
                strike_price: 100.0,
                risk_free_rate: r,
                volatility: vol,
                maturity_years: 1.0,
                shock_paths_t1: [-1.35, -0.75, -0.25, 0.25, 0.75, 1.35],
                shock_paths_t2: [-0.95, 0.85, -0.45, 0.45, -0.85, 0.95],
            },
        );
        let lob = ql_portfolio::evaluate_cartea_jaimungal_lob_market_making(
            &ql_portfolio::CarteaJaimungalLobMarketMakingSpec {
                mid_price: spot,
                current_inventory_q: 3.0,
                running_inventory_penalty_phi: 0.02,
                terminal_inventory_penalty_alpha: 0.05,
                risk_aversion_gamma: 0.10,
                asset_volatility: vol,
                order_arrival_baseline_a: 12.0,
                lob_depth_decay_kappa: 1.5,
                remaining_horizon_tau: 0.5,
            },
        );
        let clm = ql_portfolio::evaluate_campbell_lo_mackinlay_vr_and_campbell_shiller(
            &ql_portfolio::CampbellLoMackinlayVrPresentValueSpec {
                returns: vec![
                    0.012,
                    0.015 - credit_bump,
                    -0.004,
                    0.009,
                    0.014,
                    -0.003,
                    0.011,
                    0.013,
                ],
                steady_state_dividend_yield: 0.032 + r * 0.1,
                expected_dividend_growth: 0.045 + inflation * 0.2,
                expected_discount_rate: 0.078 + r * 0.5,
                dividend_growth_ar1_phi: 0.35,
                discount_rate_ar1_phi: 0.85,
            },
        );
        let dsr = ql_dml::evaluate_lopez_de_prado_deflated_sharpe_and_purged_cv(
            &ql_dml::LopezDePradoDsrPurgedCvSpec {
                observed_sharpe_ratio: 1.45 - credit_bump * 5.0,
                sample_length_t: 60.0,
                return_skewness: -0.65,
                return_kurtosis: 4.5,
                num_independent_trials_k: 25.0,
                trials_sharpe_std: 0.45 + vol * 0.1,
                total_cv_samples_n: 1000.0,
                cv_folds_k: 5.0,
                label_overlap_horizon_h: 5.0,
                embargo_fraction_pct: 0.01,
            },
        );
        let erc = ql_portfolio::evaluate_roncalli_spinu_erc_risk_parity(
            &ql_portfolio::RoncalliSpinuErcRiskParitySpec {
                covariance_3x3: [
                    [vol * vol, 0.008, 0.002],
                    [0.008, 0.0225 + credit_bump * 0.1, 0.003],
                    [0.002, 0.003, 0.0064],
                ],
                target_risk_budgets: [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0],
            },
        );
        let ilm = ql_portfolio::evaluate_ilmanen_carry_rolldown_and_vmc_factors(
            &ql_portfolio::IlmanenCarryRolldownVmcFactorSpec {
                current_yield_yt: r + 0.015,
                rolled_horizon_yield: r + 0.011,
                repo_financing_rate: r,
                modified_duration: 7.5,
                bond_convexity: 68.0,
                expected_yield_change: 0.001 + credit_bump * 0.2,
                yield_volatility: 0.0085 + vol * 0.01,
                value_style_sharpe: 0.45,
                momentum_style_sharpe: 0.50,
                carry_style_sharpe: 0.48,
                value_momentum_corr_rho: -0.45,
            },
        );
        let pen = ql_models::evaluate_penman_nissim_dupont_and_reoi_valuation(
            &ql_models::PenmanNissimDuPontReoiValuationSpec {
                net_operating_assets_0: 500.0,
                net_financial_obligations_0: 180.0,
                sales_revenue_1: 650.0 + spot * 0.5,
                after_tax_operating_income_1: 72.0 + inflation * 50.0,
                after_tax_net_financial_expense_1: 9.0 + credit_bump * 100.0,
                required_return_operations_rho: 0.09 + r * 0.2,
                perpetual_growth_g: 0.03,
            },
        );
        let mc = ql_models::evaluate_ljungqvist_sargent_mccall_bellman_search(
            &ql_models::LjungqvistSargentMccallSearchSpec {
                offer_states: [40.0, 55.0, 72.0, 95.0 + spot * 0.05],
                offer_probabilities: [0.25, 0.35, 0.25, 0.15],
                waiting_compensation_c: 32.0 + inflation * 20.0,
                discount_factor_beta: (1.0 / (1.0 + r)).clamp(0.80, 0.99),
            },
        );

        csa.ctd_csa_discounted_pv * 0.01
            + oas.callable_bond_fair_value * 0.01
            + jlt.ig_credit_spread_bps * 0.001
            + corr_vs.replicated_volatility_strike
            + lsm.lsm_control_variate_price * 0.01
            + lob.reservation_mid_price * 0.01
            + clm.equilibrium_log_dividend_price_ratio * 0.1
            + dsr.deflated_sharpe_ratio_dsr
            + erc.erc_portfolio_volatility
            + ilm.total_expected_excess_return
            + pen.intrinsic_common_equity_value * 0.001
            + mc.reservation_threshold_w_bar * 0.01
    }

    pub fn brigo_csa_ctd_callable_oas_jlt_corridor_lsm_live_metric(&self) -> f64 {
        self.eval_live_metric(
            Self::brigo_csa_ctd_callable_oas_jlt_corridor_lsm_live_metric_from_market,
        )
    }

    pub fn andersen_cms_special_repo_cds_upfront_ssr_kva_crack_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let (inflation, r) = inflation_adjusted_ois_rate(m, credit_bump);
        let spot = clamped_spot(m, 50.0);
        let vol = m.eq_vol.max(0.15);

        let cms = ql_curves::evaluate_andersen_piterbarg_cms_replication_convexity(
            &ql_curves::AndersenPiterbargCmsReplicationSpec {
                forward_swap_rate_s0: r + 0.005,
                swap_tenor_years_n: 10.0,
                payment_frequency_m: 2.0,
                fixing_expiry_te: 5.0,
                normal_swaption_vol_sigma_n: 0.0085 + credit_bump * 0.1,
                ois_spread_delta_r: 0.0015,
                mean_reversion_speed_a: 0.04,
            },
        );
        let repo = ql_fixed_income::evaluate_tuckman_special_repo_fail_penalty_ctd(
            &ql_fixed_income::TuckmanSpecialRepoFailPenaltyCtdSpec {
                general_collateral_rate_gc: r + 0.01,
                tmpg_fail_penalty_rate_p: 0.030,
                issue_short_demand_ratio_d: 1.4 + credit_bump * 20.0,
                lendable_supply_elasticity_k: 0.55,
                bond_clean_price: 98.5,
                accrued_interest_at_spot: 0.85,
                coupon_rate_annual: 0.040,
                futures_invoice_price_at_delivery: 99.65,
                holding_period_year_frac_tau: 0.25,
            },
        );
        let cds_uf = ql_credit::evaluate_okane_isda_standard_cds_upfront_triangle(
            &ql_credit::OKaneIsdaStandardCdsUpfrontSpec {
                notional_amount: 1000.0,
                market_par_spread_s: 0.0185 + credit_bump,
                standard_running_coupon_c: 0.0100,
                recovery_rate_r: 0.40,
                ois_zero_rate_r: r,
                maturity_years_t: 5.0,
                accrued_fraction_alpha: 0.35,
            },
        );
        let ssr = ql_vol::evaluate_gatheral_ssr_tanaka_stop_loss_hedging(
            &ql_vol::GatheralSsrTanakaStopLossSpec {
                spot_price_s0: spot,
                strike_price_k: 100.0,
                risk_free_rate_r: r,
                atm_implied_vol_sigma0: vol,
                atm_skew_slope_dsigma_dk: -0.18,
                spot_vol_regression_beta: -0.24 - credit_bump * 2.0,
                maturity_years_t: 0.5,
                rebalancing_steps_n: 252.0,
            },
        );
        let kva = ql_xva::evaluate_gregory_saccr_kva_regulatory_capital(
            &ql_xva::GregorySaccrKvaRegulatoryCapitalSpec {
                initial_sa_ccr_ead0: 150.0 + credit_bump * 500.0,
                counterparty_risk_weight_rw: 0.75,
                pillar_1_capital_ratio_k: 0.105,
                cva_capital_add_on_multiplier: 0.35,
                shareholder_hurdle_rate_hk: 0.11,
                risk_free_discount_rate_r: r,
                exposure_amortization_decay_mu: 0.18,
                portfolio_maturity_years_t: 5.0,
            },
        );
        let crk = ql_commodities::evaluate_eydeland_crack_spread_three_asset_kirk(
            &ql_commodities::EydelandThreeAssetCrackSpreadSpec {
                crude_forward_barrel_fc: spot * 0.76,
                gasoline_forward_barrel_fg: spot * 0.94 + inflation * 20.0,
                distillate_forward_barrel_fh: spot * 0.98,
                fixed_refining_strike_k: 6.5,
                crude_vol_sigma_c: vol + 0.1,
                gasoline_vol_sigma_g: 0.38,
                distillate_vol_sigma_h: 0.36,
                corr_gas_dist_rho_gh: 0.82,
                corr_product_crude_rho_pc: 0.86,
                risk_free_rate_r: r,
                expiry_years_t: 0.5,
            },
        );
        let prdc_cap =
            ql_fx::evaluate_wystup_fx_prdc_coupon_convexity(&ql_fx::WystupFxPrdcCallableCapSpec {
                spot_fx_s0: 108.0 - credit_bump * 40.0,
                initial_fx_s_init: 105.0,
                foreign_coupon_cf: 0.055,
                domestic_deduction_cd: 0.035,
                cap_rate_k_cap: 0.030,
                domestic_rate_rd: 0.012,
                foreign_rate_rf: r + 0.01,
                fx_vol_sigma_s: 0.115,
                dom_rate_vol_sigma_d: 0.008,
                fx_dom_corr_rho_sd: 0.35,
                coupon_horizon_t: 7.0,
            });
        let eso = ql_exotics::evaluate_haug_eso_vesting_barrier_dilution(
            &ql_exotics::HaugEsoVestingBarrierDilutionSpec {
                spot_price_s0: spot,
                strike_price_k: 100.0,
                risk_free_rate_r: r,
                dividend_yield_q: 0.015,
                volatility_sigma: vol,
                contractual_maturity_t: 10.0,
                vesting_period_tv: 3.0,
                forfeiture_hazard_lambda_f: 0.06 + credit_bump,
                suboptimal_exercise_multiple_m: 1.8,
                grant_to_shares_ratio_gamma: 0.05,
            },
        );
        let erc = ql_portfolio::evaluate_qian_risk_parity_spinu_log_barrier(
            &ql_portfolio::QianSpinuRiskParityLogBarrierSpec {
                asset_volatilities: [vol, vol * 0.7, 0.08 + credit_bump],
                risk_budgets_b: [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0],
                corr_01: 0.25,
                corr_02: -0.10,
                corr_12: 0.15,
            },
        );
        let cvar = ql_portfolio::evaluate_rockafellar_uryasev_cvar_minimization(
            &ql_portfolio::RockafellarUryasevCvarAuxiliarySpec {
                portfolio_weights: [0.6, 0.4],
                scenario_losses_asset0: [-0.02, 0.01, 0.04 + credit_bump, 0.09 + credit_bump],
                scenario_losses_asset1: [-0.01, 0.005, 0.02, 0.05],
                confidence_alpha: 0.75,
                smoothing_epsilon: 0.002,
            },
        );
        let pls =
            ql_dml::evaluate_htf_pls_vs_pcr_krylov_shrinkage(&ql_dml::HtfPlsKrylovShrinkageSpec {
                pc_eigenvalues_d2: [4.5 + credit_bump * 10.0, 1.8, 0.4],
                ols_pc_projections_u: [0.8, 1.4, 1.1],
                ridge_penalty_lambda: 0.6,
                noise_variance_sigma2: 0.05,
            });
        let fomc = ql_models::evaluate_piazzesi_swanson_fomc_futures_hike_tree(
            &ql_models::PiazzesiSwansonFomcFuturesHikeSpec {
                current_target_fed_funds_r0: r,
                futures_implied_month_avg_rate_f0: r + 0.0012 + inflation * 0.02,
                meeting_day_of_month_d: 15.0,
                total_days_in_month_n: 30.0,
                standard_hike_step_delta: 0.0025,
                piazzesi_swanson_term_premium_bps: 4.5 + credit_bump * 100.0,
                next_meeting_futures_rate_f1: r + 0.0038,
            },
        );

        cms.convexity_adjusted_cms_rate
            + repo.net_basis_after_specialness * 0.1
            + cds_uf.cash_settlement_upfront_amount * 0.01
            + ssr.minimum_variance_smile_delta
            + kva.lifetime_capital_valuation_adjustment_kva * 0.1
            + crk.crack_spread_call_price_per_bbl * 0.01
            + prdc_cap.capped_prdc_coupon_pv
            + eso.diluted_per_option_grant_cost * 0.01
            + erc.portfolio_volatility
            + cvar.minimized_auxiliary_cvar
            + pls.pls1_fitted_norm_sq * 0.05
            + fomc.physical_hike_probability_p
    }

    pub fn andersen_cms_special_repo_cds_upfront_ssr_kva_crack_live_metric(&self) -> f64 {
        self.eval_live_metric(
            Self::andersen_cms_special_repo_cds_upfront_ssr_kva_crack_live_metric_from_market,
        )
    }

    pub fn brigo_diff_swap_callable_muni_bkm_skew_break_cva_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let (inflation, r) = inflation_adjusted_ois_rate(m, credit_bump);
        let spot = clamped_spot(m, 50.0);
        let vol = m.eq_vol.max(0.15);

        let dswap = ql_curves::evaluate_brigo_differential_swap_quanto_fra(
            &ql_curves::BrigoDifferentialSwapQuantoFraSpec {
                domestic_ois_rate_rd: r,
                domestic_forward_rate_ld: r + 0.003,
                foreign_forward_rate_lf: 0.032 + credit_bump * 0.5,
                foreign_rate_vol_sigma_lf: vol,
                fx_spot_vol_sigma_fx: 0.12,
                rate_fx_correlation_rho: -0.45,
                reset_time_years_t1: 2.0,
                accrual_fraction_tau: 0.50,
            },
        );
        let muni = ql_fixed_income::evaluate_fabozzi_callable_muni_ytw_refunding(
            &ql_fixed_income::FabozziCallableMuniYtwRefundingSpec {
                tax_exempt_coupon_rate_c: 0.050,
                muni_mmd_benchmark_yield_ym: r * 0.78 + credit_bump * 0.5,
                treasury_yield_y_ust: r + 0.008,
                statutory_marginal_tax_rate_tau: 0.37,
                call_protection_years_tc: 5.0,
                final_maturity_years_t: 10.0,
                call_price_par: 100.0,
                muni_yield_volatility_sigma: 0.18 + credit_bump,
            },
        );
        let step_cb = ql_credit::evaluate_bielecki_rating_step_up_coupon_bond(
            &ql_credit::BieleckiRatingStepUpCouponBondSpec {
                base_coupon_rate_c0: 0.045,
                downgrade_step_up_spread_dc: 0.0125,
                ig_to_hy_downgrade_intensity_lambda_down: 0.08 + credit_bump * 2.0,
                hy_to_ig_upgrade_intensity_lambda_up: 0.03,
                ig_default_hazard_rate_lambda_d_ig: 0.005 + credit_bump * 0.5,
                hy_default_hazard_rate_lambda_d_hy: 0.035 + credit_bump,
                recovery_rate_r: 0.40,
                ois_discount_rate_r: r,
                maturity_years_t: 5.0,
            },
        );
        let bkm = ql_vol::evaluate_bakshi_kapadia_madan_moment_strip(
            &ql_vol::BakshiKapadiaMadanMomentStripSpec {
                spot_price_s0: spot,
                atm_implied_vol_sigma0: vol,
                smile_skew_slope_beta: -0.25 - credit_bump * 2.0,
                smile_curvature_gamma: 0.40,
                risk_free_rate_r: r,
                dividend_yield_q: 0.015,
                maturity_years_t: 0.25,
            },
        );
        let brk_cva = ql_xva::evaluate_gregory_break_clause_extinguishable_cva(
            &ql_xva::GregoryBreakClauseExtinguishableCvaSpec {
                unmitigated_swap_epe_profile: [18.0, 32.0, 45.0],
                break_clause_date_years_tb: 2.0,
                final_maturity_years_t: 5.0,
                counterparty_hazard_rate_lambda: 0.025 + credit_bump,
                break_execution_probability_p_exec: 0.85,
                break_settlement_slippage_fraction: 0.08,
                recovery_rate_r: 0.40,
                ois_discount_rate_r: r,
            },
        );
        let pwr = ql_commodities::evaluate_bessembinder_lemmon_power_forward_premium(
            &ql_commodities::BessembinderLemmonPowerForwardPremiumSpec {
                baseline_marginal_fuel_cost_c0: 28.0 + inflation * 50.0,
                expected_load_to_capacity_ratio_u: 0.84,
                load_shock_volatility_sigma_u: 0.12 + credit_bump,
                supply_stack_convexity_exponent_gamma: 4.5,
                peaking_merit_slope_alpha: 65.0,
                producer_variance_aversion_a_var: 0.015,
                retailer_spike_skew_preference_b_skew: 0.0045,
            },
        );
        let fader =
            ql_fx::evaluate_wystup_fx_fader_range_accrual(&ql_fx::WystupFxFaderRangeAccrualSpec {
                spot_fx_s0: 1.085 - credit_bump * 0.5,
                strike_fx_k: 1.080,
                accrual_corridor_lower_l: 1.040,
                accrual_corridor_upper_u: 1.130,
                domestic_rate_rd: r + 0.005,
                foreign_rate_rf: 0.030,
                volatility_sigma: 0.095 + credit_bump,
                maturity_years_t: 1.0,
            });
        let ext_opt = ql_exotics::evaluate_longstaff_extendible_option(
            &ql_exotics::LongstaffExtendibleOptionSpec {
                spot_price_s0: spot,
                initial_strike_k1: 102.0,
                extended_strike_k2: 105.0,
                initial_maturity_t1: 0.50,
                extended_maturity_t2: 1.25,
                holder_extension_fee_a: 1.50,
                risk_free_rate_r: r,
                dividend_yield_q: 0.015,
                volatility_sigma: vol,
            },
        );
        let kz = ql_portfolio::evaluate_kan_zhou_three_fund_combine(
            &ql_portfolio::KanZhouThreeFundCombineSpec {
                sample_sharpe_squared_theta2: 0.28 + credit_bump,
                gmv_sharpe_squared_theta_g2: 0.12,
                equal_weight_sharpe_squared_theta_ew2: 0.16,
                number_of_assets_n: 25.0,
                sample_observations_t: 120.0,
                risk_aversion_gamma: 3.0,
            },
        );
        let rbsa = ql_portfolio::evaluate_sharpe_return_based_style_analysis(
            &ql_portfolio::SharpeReturnBasedStyleAnalysisSpec {
                fund_mean_return_mu_p: 0.105 - credit_bump,
                fund_return_variance_var_p: 0.032,
                style_benchmark_means: [0.095, 0.075, 0.045],
                style_benchmark_variances: [0.040, 0.028, 0.010],
                fund_style_covariances: [0.024, 0.011, -0.002],
            },
        );
        let dm_hln = ql_dml::evaluate_diebold_mariano_hln_forecast_test(
            &ql_dml::DieboldMarianoHlnForecastTestSpec {
                model1_mse_loss_l1: 0.025 + credit_bump * 0.2,
                model2_mse_loss_l2: 0.036,
                forecast_error_correlation_rho12: 0.45,
                loss_differential_autocov_lag1: 0.0004,
                forecast_horizon_steps_h: 3.0,
                evaluation_sample_size_t: 80.0,
            },
        );
        let lw_rstar = ql_models::evaluate_laubach_williams_natural_rate_r_star(
            &ql_models::LaubachWilliamsNaturalRateRStarSpec {
                prior_trend_growth_g0: 0.018,
                prior_other_factor_z0: -0.004 - credit_bump * 0.2,
                nominal_policy_rate_i: r + 0.015,
                expected_inflation_pi_e: inflation,
                realized_core_inflation_pi: inflation + 0.004,
                is_curve_surprise_dy: 0.006,
                is_rate_sensitivity_a_r: 0.09,
                phillips_slope_b_y: 0.15,
                signal_to_noise_ratio_lambda_z: 0.042,
            },
        );

        dswap.domestic_discounted_diff_swaplet_pv * 0.1
            + muni.callable_muni_market_price * 0.01
            + step_cb.step_up_covenanted_bond_value * 0.01
            + bkm.cboe_skew_index_level * 0.01
            + brk_cva.break_clause_mitigated_cva
            + pwr.equilibrium_power_forward_price * 0.01
            + fader.fade_in_call_value * 10.0
            + ext_opt.writer_extendible_call_value * 0.1
            + kz.three_fund_expected_out_of_sample_utility * 10.0
            + rbsa.active_information_ratio
            + dm_hln.hln_corrected_dm_statistic * 0.1
            + lw_rstar.taylor_rule_implied_nominal_rate * 10.0
    }

    pub fn brigo_diff_swap_callable_muni_bkm_skew_break_cva_live_metric(&self) -> f64 {
        self.eval_live_metric(
            Self::brigo_diff_swap_callable_muni_bkm_skew_break_cva_live_metric_from_market,
        )
    }

    pub fn piterbarg_collateral_opt_tuckman_rolldown_merton_kmv_bartlett_sabr_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let (inflation, r) = inflation_adjusted_ois_rate(m, credit_bump);
        let spot = clamped_spot(m, 50.0);
        let vol = m.eq_vol.max(0.15);

        let pit_opt = ql_curves::evaluate_piterbarg_collateral_choice_option_funding_wedge(
            &ql_curves::PiterbargCollateralOptionFundingWedgeSpec {
                spot_price_s0: spot,
                strike_price_k: 100.0,
                csa_collateral_rate_r_c: r,
                equity_repo_financing_rate_r_r: r + 0.004,
                unsecured_funding_spread_s_f: 0.015 + credit_bump,
                dividend_yield_q: 0.015,
                equity_volatility_sigma_s: vol,
                funding_spread_volatility_sigma_f: 0.008,
                equity_funding_correlation_rho_sf: -0.35,
                maturity_years_t: 2.0,
            },
        );
        let tuck_roll = ql_fixed_income::evaluate_tuckman_par_spot_forward_rolldown_horizon_return(
            &ql_fixed_income::TuckmanRolldownHorizonReturnSpec {
                initial_maturity_years_t: 7.0,
                holding_horizon_years_dt: 1.0,
                current_bond_yield_y_t: r + 0.012,
                rolled_maturity_yield_y_t_minus_dt: r + 0.009,
                short_financing_rate_r_dt: r + 0.004,
                annual_coupon_rate_c: 0.045,
                modified_duration_at_horizon_d_mod: 5.20,
                convexity_at_horizon_conv: 32.5,
                expected_parallel_shift_bps: 15.0 + credit_bump * 200.0,
            },
        );
        let kmv_dd = ql_credit::evaluate_merton_kmv_distance_to_default_credit_equity_hedge(
            &ql_credit::MertonKmvDistanceToDefaultHedgeSpec {
                asset_value_v_a: 165.0 - credit_bump * 500.0,
                short_term_debt_std: 45.0,
                long_term_debt_ltd: 90.0,
                physical_asset_drift_mu_a: 0.075,
                risk_free_rate_r: r,
                asset_volatility_sigma_a: vol,
                horizon_years_t: 3.0,
            },
        );
        let bart_sabr = ql_vol::evaluate_hagan_bartlett_normal_sabr_minimum_variance_greeks(
            &ql_vol::HaganBartlettNormalSabrGreeksSpec {
                forward_rate_f: r + 0.008,
                strike_rate_k: 0.042,
                sabr_alpha: 0.045 + credit_bump,
                sabr_beta: 0.50,
                sabr_rho: -0.35,
                sabr_nu: 0.40,
                option_expiry_t: 2.0,
                ois_discount_factor_df: (-2.0 * r).exp(),
            },
        );
        let mpor_spk = ql_xva::evaluate_pykhtin_brownian_bridge_mpor_cashflow_spike_epe(
            &ql_xva::PykhtinMporCashflowSpikeEpeSpec {
                annualized_portfolio_mtm_volatility_sigma: 28.0 + credit_bump * 100.0,
                margin_period_of_risk_years_tau_mpor: 10.0 / 252.0,
                csa_threshold_plus_mta: 2.5,
                independent_amount_held_ia: 1.0,
                contractual_cashflow_paid_in_mpor: 6.0,
                post_payment_lookback_weight_theta: 0.60,
                counterparty_hazard_rate_lambda: 0.022 + credit_bump,
                counterparty_recovery_rate_r: 0.40,
                ois_discount_rate_r: r,
                maturity_years_t: 5.0,
            },
        );
        let ftr_opt =
            ql_commodities::evaluate_deng_johnson_locational_transmission_congestion_option(
                &ql_commodities::DengJohnsonTransmissionCongestionOptionSpec {
                    sink_hub_forward_price_fb: 68.0 + inflation * 100.0,
                    source_hub_forward_price_fa: 54.0,
                    transmission_loss_factor_eta: 0.96,
                    wheeling_tariff_strike_k_trans: 4.5,
                    sink_hub_volatility_sigma_b: 0.48 + credit_bump,
                    source_hub_volatility_sigma_a: 0.42,
                    hub_price_correlation_rho_ab: 0.78,
                    risk_free_rate_r: r,
                    expiry_years_t: 0.50,
                },
            );
        let fx_dig = ql_fx::evaluate_wystup_fx_digital_call_spread_skew_overhedge(
            &ql_fx::WystupFxDigitalSkewOverhedgeSpec {
                spot_fx_s0: 1.0850 - credit_bump * 0.5,
                digital_strike_k: 1.1000,
                domestic_rate_rd: r + 0.005,
                foreign_rate_rf: 0.030,
                atm_or_strike_vol_sigma_k: 0.095 + credit_bump,
                smile_slope_dsigma_dk: -0.18,
                call_spread_half_width_dk: 0.0050,
                expiry_years_t: 0.50,
            },
        );
        let cv_lb = ql_exotics::evaluate_conze_viswanathan_fixed_strike_lookback_excursion(
            &ql_exotics::ConzeViswanathanFixedStrikeLookbackSpec {
                spot_price_s0: spot,
                fixed_strike_k: 105.0,
                risk_free_rate_r: r + 0.02,
                dividend_yield_q: 0.015,
                volatility_sigma: vol,
                maturity_years_t: 1.0,
            },
        );
        let hot_es = ql_portfolio::evaluate_tasche_litterman_hot_spots_best_hedge_es_decomposition(
            &ql_portfolio::TascheLittermanHotSpotsBestHedgeSpec {
                focal_position_weight_w1: 0.45,
                core_portfolio_weight_w2: 0.55,
                focal_asset_volatility_sigma1: vol + credit_bump,
                core_portfolio_volatility_sigma2: 0.16,
                asset_core_correlation_rho12: 0.50,
                focal_expected_return_mu1: 0.08,
                core_expected_return_mu2: 0.06,
                gaussian_es_tail_multiplier_m_alpha: 2.338,
            },
        );
        let bab = ql_portfolio::evaluate_frazzini_pedersen_betting_against_beta_zero_beta_capm(
            &ql_portfolio::FrazziniPedersenBettingAgainstBetaSpec {
                low_beta_portfolio_beta_l: 0.65,
                high_beta_portfolio_beta_h: 1.45,
                low_beta_expected_return_r_l: 0.088,
                high_beta_expected_return_r_h: 0.118,
                risk_free_rate_r_f: r,
                shadow_funding_constraint_spread_psi: 0.022 + credit_bump,
                bab_factor_volatility_sigma_bab: 0.105,
            },
        );
        let pt_dir = ql_dml::evaluate_pesaran_timmermann_directional_timing_hit_ratio_test(
            &ql_dml::PesaranTimmermannDirectionalTimingSpec {
                true_positive_up_fraction_p11: 0.34 - credit_bump,
                true_negative_down_fraction_p00: 0.25,
                false_positive_up_fraction_p01: 0.20,
                sample_observations_t: 250.0,
                mean_absolute_return_move_bps: 85.0 + credit_bump * 500.0,
            },
        );
        let lmp = ql_models::evaluate_lucas_mehra_prescott_endowment_tree_equity_premium(
            &ql_models::LucasMehraPrescottEndowmentTreeSpec {
                mean_consumption_growth_mu_c: 0.018 - inflation * 0.1,
                consumption_growth_vol_sigma_c: 0.036 + credit_bump,
                dividend_consumption_leverage_lambda: 3.0,
                crra_risk_aversion_gamma: 2.5 + credit_bump * 10.0,
                subjective_discount_factor_beta: 0.99,
                historical_observed_equity_premium: 0.0618,
            },
        );

        pit_opt.total_piterbarg_funding_adjusted_call_price * 0.1
            + tuck_roll.horizon_expected_excess_return_pct
            + (kmv_dd.structural_credit_spread_bps * 0.01 + kmv_dd.physical_distance_to_default_dd)
            + bart_sabr.bartlett_minimum_variance_delta * 10.0
            + mpor_spk.total_mpor_collateralized_cva
            + ftr_opt.ftr_option_value_per_mwh * 0.1
            + fx_dig.skew_adjusted_digital_call_price * 10.0
            + cv_lb.fixed_strike_lookback_call_value * 0.1
            + hot_es.total_portfolio_expected_shortfall * 10.0
            + (bab.bab_factor_sharpe_ratio + bab.theoretical_funding_constrained_bab_alpha)
            + pt_dir.pesaran_timmermann_z_statistic
            + lmp.lucas_tree_price_dividend_ratio * 0.1
    }

    pub fn piterbarg_collateral_opt_tuckman_rolldown_merton_kmv_bartlett_sabr_live_metric(
        &self,
    ) -> f64 {
        self.eval_live_metric(Self::piterbarg_collateral_opt_tuckman_rolldown_merton_kmv_bartlett_sabr_live_metric_from_market)
    }

    pub fn piterbarg_ctd_collateral_tuckman_make_whole_bond_brigo_morini_cmcds_hagan_shifted_sabr_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let (inflation, r) = inflation_adjusted_ois_rate(m, credit_bump);
        let spot = clamped_spot(m, 50.0);
        let vol = m.eq_vol.max(0.15);

        let pit_ctd = ql_curves::evaluate_piterbarg_multi_currency_ctd_collateral_choice_discount(
            &ql_curves::PiterbargMultiCurrencyCtdCollateralSpec {
                domestic_ois_rate_rd: r,
                domestic_collateral_spread_s1: 0.0010,
                foreign_synthetic_collateral_spread_s2: 0.0025 + credit_bump * 0.5,
                collateral_spread_diff_volatility_sigma_x: 0.0035 + credit_bump * 0.1,
                spread_reversion_speed_kappa_x: 0.45,
                maturity_years_t: 5.0,
            },
        );
        let tuck_mw = ql_fixed_income::evaluate_tuckman_corporate_make_whole_and_par_call_bond(
            &ql_fixed_income::TuckmanMakeWholeCallableBondSpec {
                par_value_f: 100.0,
                coupon_rate_c: 0.056,
                treasury_benchmark_yield_y: r,
                issuer_credit_spread_s_corp: 0.014 + credit_bump,
                make_whole_treasury_spread_s_mw: 0.0030,
                credit_spread_volatility_sigma_s: 0.0065 + credit_bump * 0.1,
                treasury_yield_volatility_sigma_y: 0.0085,
                make_whole_horizon_t_mw: 2.0,
                par_call_window_start_t_par: 4.5,
                maturity_years_t_mat: 5.0,
            },
        );
        let bm_cmcds = ql_credit::evaluate_brigo_morini_constant_maturity_cds_convexity(
            &ql_credit::BrigoMoriniCmcdsSpec {
                notional_n: 1_000.0,
                forward_reference_cds_spread_s0: 0.015 + credit_bump,
                reference_cds_tenor_tau_cm: 5.0,
                cds_spread_volatility_sigma_s: 0.45,
                survival_hazard_rate_lambda: 0.025 + credit_bump,
                loss_given_default_lgd: 0.60,
                cmcds_cap_strike_k: 0.025,
                risk_free_rate_r: r,
                contract_maturity_years_t: 4.0,
            },
        );
        let hag_sabr = ql_vol::evaluate_hagan_shifted_sabr_negative_rate_implied_volatility(
            &ql_vol::HaganShiftedSabrSpec {
                forward_rate_f: -0.004 + credit_bump * 0.5,
                strike_rate_k: -0.008,
                displacement_shift_s: 0.030,
                sabr_alpha: 0.045,
                sabr_beta: 0.50,
                sabr_vol_of_vol_nu: 0.40 + credit_bump,
                sabr_correlation_rho: -0.35,
                discount_rate_r: r,
                expiry_years_t: 2.0,
            },
        );
        let gk_tva = ql_xva::evaluate_green_kenyon_tax_valuation_adjustment_tva(
            &ql_xva::GreenKenyonTvaSpec {
                initial_epe0: 25.0 + credit_bump * 50.0,
                initial_ene0: 14.0,
                counterparty_hazard_rate_lambda_c: 0.022 + credit_bump,
                bank_hazard_rate_lambda_b: 0.012,
                loss_given_default_lgd: 0.60,
                unsecured_funding_spread_sf: 0.0095 + credit_bump,
                corporate_tax_rate_tau: 0.25,
                funding_interest_deductibility_phi: 0.85,
                dva_tax_realizability_psi: 0.40,
                ois_discount_rate_r: r,
                maturity_years_t: 5.0,
            },
        );
        let ew_inter =
            ql_commodities::evaluate_eydeland_wolyniec_interconnector_transmission_spread_option(
                &ql_commodities::EydelandWolyniecInterconnectorSpec {
                    sink_pool_forward_f_sink: 88.0 + inflation * 50.0,
                    source_pool_forward_f_source: 68.0,
                    transmission_line_loss_fraction: 0.045,
                    wheeling_tariff_strike_k: 6.0,
                    sink_volatility_sigma1: 0.42 + credit_bump,
                    source_volatility_sigma2: 0.36,
                    cross_pool_correlation_rho: 0.74,
                    forced_outage_hazard_lambda: 0.80,
                    repair_rate_mu: 8.50,
                    risk_free_rate_r: r,
                    maturity_years_t: 1.0,
                },
            );
        let wc_str = ql_fx::evaluate_wystup_clark_fx_smile_strangle_market_convention(
            &ql_fx::WystupClarkFxSmileStrangleSpec {
                spot_fx_s0: 1.10,
                domestic_rate_rd: r,
                foreign_rate_rf: 0.030,
                atm_volatility_sigma_atm: 0.095 + credit_bump,
                risk_reversal_25d_rr: -0.015,
                butterfly_25d_bf: 0.0035,
                expiry_years_t: 1.0,
            },
        );
        let ki_bar = ql_exotics::evaluate_kunitomo_ikeda_curved_exponential_barrier_option(
            &ql_exotics::KunitomoIkedaCurvedBarrierSpec {
                spot_price_s0: spot,
                strike_price_k: 100.0,
                initial_down_barrier_h0: 88.0,
                barrier_curvature_rate_delta_h: 0.02,
                risk_free_rate_r: r,
                dividend_yield_q: 0.015,
                volatility_sigma: vol,
                maturity_years_t: 1.0,
            },
        );
        let clmx_var =
            ql_portfolio::evaluate_campbell_lettau_malkiel_xu_hierarchical_variance_decomposition(
                &ql_portfolio::CampbellLettauMalkielXuSpec {
                    market_volatility_sigma_m: vol,
                    industry_residual_volatility_sigma_ind: 0.12 + credit_bump,
                    firm_idiosyncratic_volatility_sigma_firm: 0.32,
                    industry_herfindahl_index_h_ind: 0.08,
                    portfolio_stock_count_n: 30.0,
                },
            );
        let kyle_eq = ql_portfolio::evaluate_kyle_multi_period_insider_market_depth_equilibrium(
            &ql_portfolio::KyleMultiPeriodEquilibriumSpec {
                prior_fundamental_variance_sigma0: 4.0 + credit_bump * 10.0,
                noise_trader_volatility_sigma_u: 12.0,
                insider_valuation_wedge_v_minus_p0: 2.5,
                auction_step_dt: 0.5,
            },
        );
        let hl_rv = ql_dml::evaluate_hansen_lunde_overnight_intraday_realized_variance_combination(
            &ql_dml::HansenLundeOvernightRvSpec {
                realized_overnight_sq_return_rv1: 0.00012 + credit_bump * 0.001,
                realized_intraday_variance_rv2: 0.00038,
                unconditional_overnight_mean_mu1: 0.00010,
                unconditional_intraday_mean_mu2: 0.00035,
                unconditional_full_day_iv_mu0: 0.00042,
                overnight_estimator_variance_eta1_sq: 2.5e-8,
                intraday_estimator_variance_eta2_sq: 1.8e-8,
                estimator_covariance_eta12: 0.4e-8,
            },
        );
        let dd_gp = ql_models::evaluate_diamond_dybvig_goldstein_pauzner_bank_run_global_game(
            &ql_models::DiamondDybvigGoldsteinPauznerBankRunSpec {
                short_term_deposit_payout_r1: 1.06,
                long_term_asset_return_r_bar: 1.55,
                liquid_reserve_ratio_l: (0.22 - credit_bump).max(0.05),
                fire_sale_recovery_fraction_psi: 0.65,
                impatient_depositor_fraction_lambda: 0.30,
                fundamental_prior_mean_mu_theta: 0.85 - credit_bump,
                fundamental_volatility_sigma_theta: 0.18,
            },
        );

        pit_ctd.ctd_collateral_discount_factor * 10.0
            + tuck_mw.callable_corporate_bond_price * 0.1
            + bm_cmcds.capped_cmcds_floating_leg_pv * 0.1
            + hag_sabr.shifted_bachelier_call_price * 100.0
            + gk_tva.post_tax_net_xva_with_tva
            + ew_inter.expected_interconnector_congestion_rent_pv
            + wc_str.smile_adjusted_strangle_present_value * 10.0
            + ki_bar.kunitomo_ikeda_down_and_out_call_price * 0.1
            + clmx_var.finite_n_portfolio_volatility * 10.0
            + kyle_eq.expected_insider_information_profit
            + hl_rv.hansen_lunde_combined_realized_volatility * 100.0
            + dd_gp.expected_depositor_welfare_value * 10.0
    }

    pub fn piterbarg_ctd_collateral_tuckman_make_whole_bond_brigo_morini_cmcds_hagan_shifted_sabr_live_metric(
        &self,
    ) -> f64 {
        self.eval_live_metric(Self::piterbarg_ctd_collateral_tuckman_make_whole_bond_brigo_morini_cmcds_hagan_shifted_sabr_live_metric_from_market)
    }

    pub fn mercurio_fva_multi_curve_swap_ingersoll_contingent_call_cb_hull_white_implied_copula_cdo_gatheral_jacquier_svi_jw_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let (inflation, r) = inflation_adjusted_ois_rate(m, credit_bump);
        let spot = clamped_spot(m, 50.0);
        let vol = m.eq_vol.max(0.15);

        let merc_fva = ql_curves::evaluate_mercurio_post_crisis_fva_adjusted_multi_curve_swap_rate(
            &ql_curves::MercurioFvaMultiCurveSwapSpec {
                ois_short_rate_r0: r,
                ois_curve_slope_theta: 0.004,
                initial_multiplicative_ibor_basis_b0: 0.0025 + credit_bump * 0.5,
                basis_term_decay_kappa_b: 0.25,
                funding_borrowing_spread_s_f: 0.0065 + credit_bump,
                swap_rate_volatility_sigma_s: 0.0085,
                swap_maturity_years_t: 4.0,
            },
        );
        let ing_cb =
            ql_fixed_income::evaluate_ingersoll_contingent_call_forced_conversion_convertible_bond(
                &ql_fixed_income::IngersollConvertibleBondSpec {
                    stock_price_s0: spot,
                    conversion_ratio_cr: 1.0,
                    straight_bond_coupon_c: 0.04,
                    call_trigger_price_k_call: 125.0,
                    call_protection_years_t_call: 2.0,
                    maturity_years_t: 5.0,
                    credit_adjusted_discount_rate_r_c: r + 0.02 + credit_bump,
                    equity_volatility_sigma: vol,
                },
            );
        let hw_cdo = ql_credit::evaluate_hull_white_implied_copula_bespoke_cdo_tranche_calibration(
            &ql_credit::HullWhiteImpliedCopulaCdoSpec {
                base_hazard_rate_lambda0: 0.015 + credit_bump,
                recession_hazard_multiplier_m_rec: 3.2,
                systemic_crash_hazard_lambda_crash: 0.14 + credit_bump * 2.0,
                crash_state_probability_p_crash: 0.06,
                loss_given_default_lgd: 0.60,
                tranche_attachment_k1: 0.03,
                tranche_detachment_k2: 0.07,
                risk_free_rate_r: r,
            },
        );
        let gj_svi = ql_vol::evaluate_gatheral_jacquier_svi_raw_to_jump_wing_reparameterization(
            &ql_vol::GatheralJacquierSviJumpWingSpec {
                raw_svi_a: 0.012 + credit_bump * 0.5,
                raw_svi_b: 0.14,
                raw_svi_rho: -0.42,
                raw_svi_m: 0.05,
                raw_svi_sigma: 0.18 + credit_bump,
                evaluation_log_moneyness_k: -0.10,
                expiry_years_t: 0.75,
            },
        );
        let bk_xva = ql_xva::evaluate_burgard_kjaer_semi_replication_funding_strategy_xva(
            &ql_xva::BurgardKjaerSemiReplicationFundingStrategyXvaSpec {
                risk_free_derivative_value_v0: 100.0 + credit_bump * 100.0,
                negative_exposure_ene0: 45.0,
                counterparty_hazard_rate_lambda_c: 0.022 + credit_bump,
                bank_hazard_rate_lambda_b: 0.015,
                loss_given_default_lgd: 0.60,
                own_bond_recovery_r_b: 0.40,
                semi_replication_hedge_weight_alpha: 0.65,
                ois_discount_rate_r: r,
            },
        );
        let benth_hdd =
            ql_commodities::evaluate_benth_cartea_saltyte_benth_seasonal_temperature_hdd_cdd_swap(
                &ql_commodities::BenthSeasonalTemperatureHddCddSpec {
                    initial_temperature_t0: 12.5 - inflation * 10.0,
                    seasonal_mean_level_a0: 15.0,
                    seasonal_amplitude_b1: 11.0,
                    mean_reversion_speed_kappa: 6.5,
                    temperature_volatility_sigma: 8.0 + credit_bump * 20.0,
                    degree_day_threshold_k_base: 18.0,
                    market_price_of_weather_risk_theta: -0.18,
                    discount_rate_r: r,
                },
            );
        let bp_fx = ql_fx::evaluate_baba_packer_nagano_fx_swap_implied_dollar_funding_basis(
            &ql_fx::BabaPackerFxSwapDollarBasisSpec {
                spot_fx_s0: 1.085,
                outright_forward_fx_f: 1.096,
                usd_ois_rate_r_usd: r + 0.015,
                foreign_ois_rate_r_for: r,
                dealer_balance_sheet_leverage_cost_lambda_bs: 0.0022 + credit_bump * 0.5,
                foreign_dollar_funding_demand_pressure_d_usd: 0.0035,
                swap_tenor_years_t: 0.50,
            },
        );
        let cv_lb =
            ql_exotics::evaluate_conze_viswanathan_floating_and_fixed_lookback_extremum_option(
                &ql_exotics::ConzeViswanathanLookbackSpec {
                    spot_price_s0: spot,
                    observed_running_minimum_s_min: 88.0,
                    risk_free_rate_r: r,
                    dividend_yield_q: 0.015,
                    volatility_sigma: vol,
                    discrete_monitoring_steps_m: 52.0,
                    maturity_years_t: 1.0,
                },
            );
        let hl_bl = ql_portfolio::evaluate_litterman_he_institutional_equilibrium_posterior_black_litterman_tilt(
            &ql_portfolio::HeLittermanBlackLittermanTiltSpec {
                risk_aversion_delta: 2.5,
                market_cap_weight_asset1_w1: 0.60,
                asset1_volatility_sigma1: vol,
                asset2_volatility_sigma2: 0.22 + credit_bump,
                asset_correlation_rho: 0.35,
                prior_uncertainty_scalar_tau: 0.05,
                relative_view_outperformance_q: 0.035,
                view_error_volatility_sigma_omega: 0.04,
            },
        );
        let ghs_is = ql_portfolio::evaluate_glasserman_heidelberger_shahabuddin_importance_sampling_credit_var(
            &ql_portfolio::GlassermanImportanceSamplingVaRSpec {
                portfolio_linear_delta_exposure_a: 1.80 + credit_bump * 10.0,
                portfolio_quadratic_gamma_exposure_b: 0.22,
                idiosyncratic_noise_volatility_sigma_e: 0.65,
                tail_loss_threshold_x: 5.20,
                constant_loss_drift_c0: 0.15,
                confidence_level_alpha: 0.99,
                effective_sample_paths_n: 1000.0,
            },
        );
        let egj_vecm =
            ql_dml::evaluate_engle_granger_johansen_cointegration_error_correction_pairs_spread(
                &ql_dml::EngleGrangerJohansenCointegrationSpec {
                    current_log_price_y: 4.65 + credit_bump,
                    current_log_price_x: 4.52,
                    cointegration_hedge_ratio_beta: 1.04,
                    equilibrium_intercept_mu: -0.08,
                    error_correction_speed_alpha: 0.28,
                    innovation_volatility_sigma_eps: 0.032,
                    canonical_correlation_r_sq: 0.24,
                },
            );
        let gab_dis =
            ql_models::evaluate_gabaix_rare_disasters_time_varying_resilience_equity_premium(
                &ql_models::GabaixRareDisastersResilienceSpec {
                    subjective_discount_rate_rho: 0.032,
                    relative_risk_aversion_gamma: 4.0,
                    normal_consumption_growth_g_c: 0.020,
                    normal_consumption_volatility_sigma_c: 0.018,
                    disaster_probability_p: 0.017 + credit_bump,
                    consumption_recovery_fraction_b_c: 0.72,
                    dividend_recovery_fraction_b_d: 0.18,
                    resilience_mean_reversion_phi_h: 0.18,
                },
            );

        merc_fva.fva_adjusted_uncollateralized_swap_rate * 100.0
            + ing_cb.convertible_bond_fair_value * 0.1
            + hw_cdo.bespoke_tranche_par_spread * 100.0
            + gj_svi.svi_implied_volatility_sigma_k * 10.0
            + bk_xva.total_burgard_kjaer_xva_charge * 0.1
            + benth_hdd.discounted_hdd_swap_present_value * 0.01
            + bp_fx.balance_sheet_adjusted_dollar_funding_pv * 100.0
            + cv_lb.discrete_floating_lookback_call_price * 0.1
            + hl_bl.posterior_expected_return_asset1 * 100.0
            + ghs_is.saddlepoint_adjusted_quadratic_var
            + egj_vecm.cointegration_confidence_weighted_sharpe
            + gab_dis.gabaix_equilibrium_price_dividend_ratio
    }

    pub fn mercurio_fva_multi_curve_swap_ingersoll_contingent_call_cb_hull_white_implied_copula_cdo_gatheral_jacquier_svi_jw_live_metric(
        &self,
    ) -> f64 {
        self.eval_live_metric(Self::mercurio_fva_multi_curve_swap_ingersoll_contingent_call_cb_hull_white_implied_copula_cdo_gatheral_jacquier_svi_jw_live_metric_from_market)
    }

    pub fn rebonato_cms_leland_toft_ascot_pool_roll_rie_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let inflation = first_inflation_or(m, 0.02);
        let r = m.ois_quotes.first().copied().unwrap_or(0.03) + credit_bump + inflation * 0.01;
        let f = m.eq_spot.max(1.0);
        let vols = m.eq_vol.max(0.1);
        let c = ql_curves::evaluate_brigo_mercurio_rebonato_swaption_and_cms(
            &ql_curves::BrigoMercurioRebonatoCmsSpec {
                fixing_tenors: vec![1.0, 2.0],
                accrual_taus: vec![1.0, 1.0],
                forward_rates: vec![r, r + 0.005],
                discount_factors: vec![(-r).exp(), (-2.0 * r).exp()],
                forward_vols: vec![vols, vols],
                corr_decay_beta: 0.1,
                option_expiry: 1.0,
                swaption_strike: r,
            },
        );
        let cr = ql_credit::evaluate_duffie_singleton_leland_toft_capital_structure(
            &ql_credit::DuffieSingletonLelandToftSpec {
                unlevered_asset_value: f,
                annual_coupon_c: 0.04 * f,
                debt_principal_p: 0.5 * f,
                rollover_maturity_t: 5.0,
                corporate_tax_rate: 0.25,
                bankruptcy_cost_alpha: 0.2,
                asset_payout_rate: 0.02,
                risk_free_rate: r.max(0.001),
                asset_volatility: vols,
            },
        );
        let ca = ql_fixed_income::evaluate_calamos_despiegeleer_ascot_and_gamma_scalp(
            &ql_fixed_income::CalamosDeSpiegeleerAscotGammaSpec {
                spot_price: f,
                reference_spot: f,
                bond_par: 100.0,
                coupon_rate: 0.04,
                conversion_ratio: 1.0,
                implied_vol: vols,
                realized_vol: vols * 1.1,
                risk_free_rate: r.max(0.001),
                dividend_yield: 0.01,
                base_hazard_rate: 0.02,
                equity_credit_power_p: 1.2,
                recovery_rate: 0.4,
                maturity_years: 3.0,
                holding_period_years: 1.0,
            },
        );
        let sp = ql_fixed_income::evaluate_tuckman_specified_pool_payup_and_dollar_roll(
            &ql_fixed_income::TuckmanSpecifiedPoolDollarRollSpec {
                net_coupon_rate: 0.03,
                discount_yield: r.max(0.001),
                effective_maturity_years: 5.0,
                ctd_tba_cpr: 0.08,
                llb_pool_cpr_multiplier: 0.7,
                tba_front_month_price: 100.0,
                tba_back_month_price: 99.8,
                gc_repo_rate: r,
            },
        );
        let og = ql_portfolio::evaluate_ohara_glosten_milgrom_sequential_spread(
            &ql_portfolio::OharaGlostenMilgromSequentialSpec {
                low_value_vl: f * 0.9,
                high_value_vh: f * 1.1,
                initial_prior_p0: 0.5,
                informed_trader_fraction_mu: 0.3,
                informed_signal_accuracy_theta: 0.8,
                dealer_inventory_gamma: 0.01,
                signed_order_flow: vec![0.2, -0.1, 0.3],
            },
        );
        let rie = ql_portfolio::evaluate_potters_bouchaud_stieltjes_rie_shrinkage(
            &ql_portfolio::PottersBouchaudStieltjesRieSpec {
                sample_eigenvalues: vec![0.5 + credit_bump, 1.0 + r * 0.01, 2.0 + vols * 0.01],
                aspect_ratio_q: (0.5 + credit_bump).min(0.9),
                stieltjes_bandwidth_eta: 0.1,
            },
        );
        let eg = ql_portfolio::evaluate_tsay_egarch_and_hamilton_markov_switching(
            &ql_portfolio::TsayEgarchHamiltonRegimeSpec {
                returns: vec![0.01 + r * 0.01, -0.02 + credit_bump, 0.015 + vols * 0.001],
                initial_variance: (0.04 + vols * 0.001).max(0.001),
                egarch_omega: -0.1,
                egarch_alpha: 0.1,
                egarch_leverage_gamma: -0.1,
                egarch_beta: 0.9,
                calm_mean: 0.0,
                calm_vol: 0.1,
                crisis_mean: 0.0,
                crisis_vol: 0.3,
                stay_calm_p00: 0.95,
                stay_crisis_p11: 0.9,
            },
        );
        let iv = ql_dml::evaluate_wooldridge_greene_2sls_iv_and_did(
            &ql_dml::WooldridgeGreene2slsDidSpec {
                endogenous_x: vec![1.0 + credit_bump, 2.0 + r * 0.01, 3.0 + vols * 0.01],
                instrument_z: vec![1.0, 2.1, 2.9],
                outcome_y: vec![1.2, 2.1, 3.2],
                treated_pre_mean: 1.0,
                treated_post_mean: 1.2,
                control_pre_mean: 1.0,
                control_post_mean: 1.1,
            },
        );
        let mc = ql_portfolio::evaluate_mcneil_frey_copula_tail_and_euler_allocation(
            &ql_portfolio::McneilFreyCopulaEulerAllocationSpec {
                clayton_theta: 2.0,
                gumbel_theta: 1.5,
                student_t_df_nu: 5.0,
                student_t_corr_rho: 0.3,
                desk_weights: [0.25 + credit_bump * 0.1, 0.25, 0.25, 0.25],
                desk_expected_losses: [0.01; 4],
                loss_covariance_4x4: [
                    [0.04, 0.01, 0.0, 0.0],
                    [0.01, 0.05, 0.01, 0.0],
                    [0.0, 0.01, 0.06, 0.01],
                    [0.0, 0.0, 0.01, 0.03],
                ],
                es_tail_multiplier: 2.0,
            },
        );
        let om = ql_portfolio::evaluate_bacon_omega_sortino_and_burke_drawdown(
            &ql_portfolio::BaconOmegaSortinoBurkeDrawdownSpec {
                period_returns: vec![0.01 + r * 0.01, -0.005 + credit_bump, 0.02 + vols * 0.001],
                mar_threshold: 0.0,
                risk_free_rate: 0.002,
            },
        );
        let rd = ql_models::evaluate_damodaran_rd_capitalization_and_patent_real_option(
            &ql_models::DamodaranRdCapitalizationRealOptionSpec {
                reported_ebit: 10.0,
                reported_invested_capital: 100.0,
                effective_tax_rate: 0.25,
                current_rd_expense: 5.0,
                historical_rd_expenses: vec![4.0, 3.0, 2.0],
                patent_project_pv: 20.0,
                patent_development_cost: 10.0,
                patent_life_years: 5.0,
                project_volatility: 0.3,
                risk_free_rate: r.max(0.001),
                abandonment_salvage_value: 2.0,
            },
        );
        let ad = ql_models::evaluate_mascolell_cochrane_arrow_debreu_sdf(
            &ql_models::MasColellCochraneArrowDebreuSdfSpec {
                state_probabilities: [0.3, 0.4, 0.3],
                consumption_growth_ratios: [0.98, 1.02 + credit_bump, 1.05 + r * 0.01],
                equity_payoff_states: [0.8, 1.1, 1.4],
                subjective_discount_beta: 0.99,
                crra_risk_aversion_gamma: 2.0,
            },
        );
        c.forward_swap_rate
            + cr.structural_credit_spread_bps * 1e-4
            + ca.expected_gamma_scalp_pnl
            + sp.specified_pool_payup_points * 1e-2
            + og.inventory_skewed_reservation_mid * 1e-4
            + rie.rie_condition_number * 1e-2
            + eg.terminal_filtered_crisis_probability
            + iv.two_stage_ls_iv_beta * 1e-2
            + mc.total_portfolio_es
            + om.keating_shadwick_omega_ratio * 1e-2
            + rd.total_strategic_expanded_npv * 1e-2
            + ad.equilibrium_equity_price * 1e-2
    }

    pub fn rebonato_cms_leland_toft_ascot_pool_roll_rie_live_metric(&self) -> f64 {
        self.eval_live_metric(
            Self::rebonato_cms_leland_toft_ascot_pool_roll_rie_live_metric_from_market,
        )
    }

    pub(crate) fn bcbs_irrbb_turfus_rfr_baran_mtm_bourgey_bg_live_metric_from_market_with_bump(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let r = bumped_ois_or(m, credit_bump, 0.03);
        let spot = m.eq_spot;
        let vol = m.eq_vol.max(1e-4);
        let credit = (m.fwd_quotes.first().copied().unwrap_or(r) - r)
            .abs()
            .max(0.01);
        let inf = first_inflation_or(m, 0.023);
        let irr = evaluate_bcbs_d368_six_scenario_irrbb(&BcbsD368SixScenarioIrrbbSpec {
            bucket_midpoints_years: vec![0.5, 2.0, 5.0],
            asset_repricing_cashflows: vec![10.0 + inf, 8.0, 5.0],
            liability_repricing_cashflows: vec![7.0, 6.0, 4.0],
            baseline_zero_rates: vec![r, r + 0.002, r + 0.004],
            parallel_shock_bps: 200.0,
            short_shock_bps: 250.0,
            long_shock_bps: 100.0,
            decay_tau_years: 4.0,
            tier1_capital: 100.0,
            pass_through_deposit_beta: 0.5,
        });
        let rfr = evaluate_turfus_willems_rfr_in_arrears_caplet_smile(
            &TurfusWillemsRfrInArrearsSmileSpec {
                accrual_start_t1: 0.1,
                accrual_end_t2: 0.6,
                forward_rfr_rate: r,
                strike_rate: r * 0.9,
                discount_factor_t2: (-r * 0.6).exp(),
                sabr_alpha: vol * 0.1,
                sabr_beta: 0.5,
                sabr_rho: -0.2,
                sabr_nu: vol,
                hull_white_mean_reversion: 0.1,
                notional: 1e6,
            },
        );
        let fx_spot = 1.1 + spot * 1e-4;
        let xccy =
            evaluate_baran_bianchetti_mtm_xccy_basis_swap(&BaranBianchettiMtmXccyBasisSpec {
                spot_fx_dom_per_for: fx_spot,
                foreign_notional: 100.0,
                payment_times: vec![0.5, 1.0, 1.5],
                dom_ois_discount_factors: vec![(-r * 0.5).exp(), (-r).exp(), (-r * 1.5).exp()],
                for_xccy_discount_factors: vec![0.98, 0.96, 0.94],
                dom_forward_rates: vec![r; 3],
                for_forward_rates: vec![r - 0.005; 3],
                quoted_dom_basis_spread: credit * 0.01,
                dom_rate_vol: vol,
                fx_spot_vol: vol,
                corr_dom_rate_fx: -0.3,
            });
        let bg = evaluate_bourgey_gatheral_bergomi_guyon_expansion(
            &BourgeyGatheralBergomiGuyonSmileSpec {
                forward_price: spot,
                strike_price: spot,
                maturity: 1.0,
                initial_instantaneous_vol: vol,
                vol_of_vol_eta: vol,
                spot_vol_corr_rho: -0.5,
                hurst_exponent: 0.1,
                mean_reversion_lambda: 1.0,
            },
        );
        let coco = evaluate_feds_despiegeleer_at1_coco_dual_trigger(
            &FedsDeSpiegeleerAt1CocoDualTriggerSpec {
                notional: 100.0,
                coupon_rate: 0.08,
                maturity: 5.0,
                risk_free_rate: r,
                initial_cet1_ratio: 0.12 + credit,
                mechanical_cet1_trigger: 0.07,
                ponv_cet1_trigger: 0.05,
                supervisory_ponv_hazard_lambda: credit,
                asset_volatility: vol,
                cet1_asset_elasticity: 1.0,
                initial_stock_price: spot,
                conversion_price: spot * 0.8,
                floor_stock_price: spot * 0.2,
                existing_common_shares: 100.0,
                write_down_fraction: 0.5,
                is_equity_conversion: true,
            },
        );
        let xv = evaluate_albanese_crepey_zeron_balance_sheet_xva(
            &AlbaneseCrepeyZeronBalanceSheetXvaSpec {
                maturity: 2.0,
                num_time_steps: 8,
                risk_free_rate: r,
                cpty_hazard_rate: credit,
                cpty_recovery: 0.4,
                bank_hazard_rate: credit * 0.5,
                bank_recovery: 0.4,
                bank_liquidity_basis: credit * 0.2,
                im_funding_spread: credit,
                shareholder_hurdle_rate: 0.1,
                base_unmargined_epe: 10.0 + inf,
                base_ene: 4.0,
                simm_delta_weight: 0.6,
                simm_vega_weight: 0.4,
                simm_delta_vega_corr: 0.2,
                regulatory_capital_ratio: 0.08,
            },
        );
        let rb =
            evaluate_jacquier_chebyshev_rough_vol_surrogate(&JacquierDeepRoughVolSurrogateSpec {
                forward: spot,
                maturity: 1.0,
                initial_var_xi0: vol * vol,
                hurst_h: 0.1,
                vol_of_vol_eta: vol,
                spot_vol_corr_rho: -0.7,
                target_market_vols_3_strikes: [vol * 1.1, vol, vol * 1.05],
                log_moneyness_strikes: [-0.1, 0.0, 0.1],
            });
        let sp = evaluate_choi_li_deng_multi_asset_spread_basket(
            &ChoiLiDengMultiAssetSpreadBasketSpec {
                long_leg_forward: spot,
                long_leg_weight: 1.0,
                long_leg_vol: vol,
                short_leg_forwards: vec![spot * 0.95],
                short_leg_weights: vec![1.0],
                short_leg_vols: vec![vol * 1.1],
                corr_long_short: vec![0.4],
                corr_short_short_equicorr: 0.0,
                strike: spot * 0.02,
                maturity: 1.0,
                risk_free_rate: r,
            },
        );
        let bs = evaluate_bess_analytical_sdp_degradation_storage(
            &BessAnalyticalSdpDegradationStorageSpec {
                energy_capacity_mwh: 100.0,
                max_power_mw: 50.0,
                initial_soc_fraction: 0.5,
                min_soc_fraction: 0.1,
                max_soc_fraction: 0.9,
                charge_efficiency: 0.9,
                discharge_efficiency: 0.9,
                battery_capex_usd: 100000.0,
                rated_cycle_life: 4000.0,
                peak_mean_price_mwh: spot,
                offpeak_mean_price_mwh: spot * 0.5,
                price_volatility_mwh: spot * 0.2,
                horizon_days: 365,
                discount_rate_annual: r,
            },
        );
        let dk = evaluate_mitchell_pedersen_slow_capital_and_kratz_dark_pool(
            &MitchellPedersenKratzDarkPoolSpiralSpec {
                initial_inventory_shares: 1e5,
                reference_price: spot,
                execution_horizon_days: 5.0,
                daily_volatility: vol,
                lit_temporary_impact_eta: 1e-6,
                lit_permanent_impact_gamma: 2e-6,
                risk_aversion_lambda: 0.1,
                dark_pool_poisson_intensity: 0.3,
                dark_pool_adverse_selection_bps: 5.0,
                specialist_immediate_capital: 1e7,
                slow_moving_external_capital: 2e7,
                capital_arrival_speed_beta: 0.4,
            },
        );
        let rm = evaluate_follmer_schied_convex_risk_and_diagnostic_expectations(
            &FollmerSchiedGennaioliDiagnosticRiskSpec {
                scenario_pnl: vec![spot * 0.01, -spot * 0.02, -spot * 0.05],
                baseline_probabilities: vec![0.5, 0.3, 0.2],
                entropic_ambiguity_theta: 2.0,
                kl_divergence_budget_eta: 0.1,
                diagnostic_overreaction_theta: 1.5,
                boom_news_drift_shock: inf,
                bust_news_drift_shock: credit,
            },
        );
        let pc =
            evaluate_huge_savine_differential_pca_and_twin_dml(&HugeSavineDifferentialPcaSpec {
                state_samples: vec![vec![0.2, 2.0], vec![0.3, -1.8], vec![-0.25, 1.5]],
                payoff_samples: vec![spot, spot * 0.98, spot * 1.02],
                aad_gradient_samples: vec![vec![2.2, 0.1], vec![1.8, -0.15], vec![-2.0, 0.12]],
                twin_fd_gradient_samples: vec![vec![2.0, 0.12], vec![1.7, -0.1], vec![-1.9, 0.1]],
                retained_rank: 1,
                ridge_regularization: 1e-6,
            });
        irr.baseline_eve
            + rfr.in_arrears_caplet_pv * 1e-6
            + xccy.mtm_swap_npv_in_dom
            + bg.atm_implied_vol_second_order
            + coco.at1_coco_fair_value * 1e-3
            + xv.ftd_cva
            + rb.surrogate_smile_vols[0]
            + sp.choi_gauss_hermite_price * 1e-2
            + bs.total_bess_npv_usd * 1e-5
            + dk.kratz_schoneborn_dark_lit_cost * 1e-3
            + rm.follmer_schied_entropic_risk_measure
            + pc.truncation_gradient_mse_bound
            + inf
    }

    pub fn bcbs_irrbb_turfus_rfr_baran_mtm_bourgey_bg_live_metric_from_market(
        m: &MarketSnapshot,
    ) -> f64 {
        Self::bcbs_irrbb_turfus_rfr_baran_mtm_bourgey_bg_live_metric_from_market_with_bump(m, 0.0)
    }

    pub fn bcbs_irrbb_turfus_rfr_baran_mtm_bourgey_bg_live_metric(&self) -> f64 {
        self.eval_live_metric(
            Self::bcbs_irrbb_turfus_rfr_baran_mtm_bourgey_bg_live_metric_from_market_with_bump,
        )
    }

    pub fn fabozzi_krd_cmo_pac_asquith_cb_asc470_colva_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let r = bumped_ois_or(m, credit_bump, 0.03);
        let inf = m.inflation_quotes.first().map(|(_, v)| *v).unwrap_or(0.02);
        let k = ql_curves::evaluate_fabozzi_tuckman_key_rate_and_lsc_immunization(
            &ql_curves::FabozziKeyRateLscImmunizationSpec {
                cashflow_tenors: vec![1.0, 3.0, 5.0, 10.0],
                cashflows: vec![2.0, 2.0, 2.0, 102.0],
                zero_rates: vec![r, r + 0.002, r + 0.004, r + 0.006],
                key_rate_tenors: vec![1.0, 5.0, 10.0],
                ns_decay_lambda: 0.5 + inf,
                liability_horizon_years: 5.0,
                barbell_short_tenor: 1.0,
                barbell_long_tenor: 10.0,
                twist_slope_shock_bps: 25.0,
                butterfly_curvature_shock_bps: 15.0,
            },
        );
        let cmo = ql_fixed_income::evaluate_davidson_levin_cmo_pac_companion_waterfall(
            &ql_fixed_income::DavidsonLevinCmoPacCompanionSpec {
                initial_pool_balance: 100.0,
                gross_wac_rate: r + 0.03,
                net_coupon_rate: r + 0.02,
                num_periods: 24,
                pac_lower_psa: 100.0,
                pac_upper_psa: 300.0,
                realized_psa: 180.0 + credit_bump * 100.0,
                discount_yield: r,
            },
        );
        let cb = ql_fixed_income::evaluate_asquith_sirbu_shreve_cb_call_delay_and_dynkin_game(
            &ql_fixed_income::AsquithSirbuShreveCbGameSpec {
                firm_value: 130.0,
                stock_price: 100.0,
                conversion_ratio: 1.0,
                annual_coupon_amount: 3.0,
                annual_dividend_per_share: 1.0,
                corporate_tax_rate: 0.25,
                effective_call_price: 105.0,
                call_notice_period_years: 30.0 / 365.0,
                firm_volatility: m.eq_vol.max(0.05),
                risk_free_rate: r,
                firm_payout_rate: 0.02,
                dilution_gamma: 0.8,
            },
        );
        let asu = ql_fixed_income::evaluate_fasb_asu2024_induced_conversion_and_cpdi_oid(
            &ql_fixed_income::FasbAsu2024InducedConversionCpdiSpec {
                net_income: 12.0,
                basic_shares: 100.0,
                bond_par: 100.0,
                stated_coupon_rate: 0.03,
                comparable_noncontingent_yield: r + 0.01,
                tax_rate: 0.25,
                original_conversion_shares: 1.0,
                induced_sweetener_extra_shares: 0.05,
                induced_sweetener_cash: 1.0,
                stock_price_at_acceptance: m.eq_spot,
                maturity_years: 5.0,
            },
        );
        let modif = ql_credit::evaluate_rsm_asc470_debt_modification_and_restructuring(
            &ql_credit::RsmAsc470DebtModificationSpec {
                carrying_amount: 100.0,
                original_par: 100.0,
                original_coupon_rate: 0.03,
                original_effective_rate: r,
                modified_par: 100.0,
                modified_coupon_rate: 0.025,
                remaining_years: 5.0,
                lender_fee_paid: 1.0,
                conversion_option_fv_change: 0.5,
                market_exit_yield: r + 0.01,
            },
        );
        let colva = ql_xva::evaluate_gregory_csa_threshold_mta_and_ctd_colva(
            &ql_xva::GregoryCsaThresholdMtaCtdColvaSpec {
                time_grid: vec![1.0, 2.0, 3.0, 5.0],
                expected_mtm_profile: vec![5.0, 8.0, 10.0, 12.0],
                exposure_vol: 3.0 + m.eq_vol,
                mpor_years: 10.0 / 252.0,
                csa_threshold: 2.0,
                minimum_transfer_amount: 1.0,
                independent_amount: 0.5,
                hazard_rate: 0.02 + credit_bump,
                lgd: 0.6,
                risk_free_rate: r,
                ccy1_collateral_spread: 0.01,
                ccy2_collateral_spread: 0.008,
                collateral_spread_vol: 0.01,
            },
        );
        let evt = ql_portfolio::evaluate_embrechts_hill_pickands_and_subexponential_tail(
            &ql_portfolio::EmbrechtsHillPickandsSubexponentialSpec {
                loss_samples: vec![
                    160.0, 110.0, 82.0, 66.0, 56.0, 50.0, 46.0, 43.0, 40.0, 38.0, 36.0, 35.0,
                ],
                tail_order_k: 2,
                extreme_tail_prob: 0.01,
                portfolio_positions_count: 8,
            },
        );
        let tlf = ql_portfolio::evaluate_bouchaud_potters_power_law_cumulant_and_smile_scaling(
            &ql_portfolio::BouchaudPottersCumulantSmileSpec {
                single_period_vol: m.eq_vol,
                single_period_skewness: -0.2,
                single_period_excess_kurtosis: 3.0,
                vol_of_vol_kurtosis_component: 2.0,
                vol_decorrelation_steps: 10.0,
                horizon_steps_n: 20.0,
                log_moneyness: 0.0,
                confidence_z: 2.33,
            },
        );
        let attr = ql_portfolio::evaluate_karnosky_singer_multicurrency_and_menchero_attribution(
            &ql_portfolio::KarnoskySingerMencheroAttributionSpec {
                portfolio_asset_weights: vec![0.6, 0.4],
                benchmark_asset_weights: vec![0.5, 0.5],
                portfolio_currency_weights: vec![0.6, 0.4],
                benchmark_currency_weights: vec![0.5, 0.5],
                local_portfolio_returns: vec![0.08, 0.03],
                local_benchmark_returns: vec![0.06, 0.04],
                local_eurodollar_rates: vec![0.02, 0.025],
                base_eurodollar_rate: r,
                spot_fx_returns: vec![0.01, -0.005],
                multi_period_port_returns: vec![0.02, 0.03],
                multi_period_bench_returns: vec![0.018, 0.025],
            },
        );
        let tm = ql_portfolio::evaluate_dgtw_characteristic_and_treynor_mazuy_timing(
            &ql_portfolio::DgtwTreynorMazuyTimingSpec {
                current_weights: vec![0.6, 0.4],
                lagged_weights: vec![0.5, 0.5],
                stock_returns: vec![0.08, 0.03],
                current_char_bench_returns: vec![0.06, 0.04],
                lagged_char_bench_returns: vec![0.05, 0.04],
                portfolio_excess_series: vec![0.01, 0.02, 0.04, 0.08],
                market_excess_series: vec![0.0, 0.02, 0.04, 0.08],
            },
        );
        let bh = ql_portfolio::evaluate_brock_hommes_adaptive_belief_switching(
            &ql_portfolio::BrockHommesAdaptiveBeliefSpec {
                initial_price_deviation: 0.1,
                risk_free_rate: r,
                fundamentalist_damping_v1: 0.8,
                chartist_trend_extrapolation_g: 1.2,
                fundamentalist_info_cost_c1: 0.1,
                intensity_of_choice_beta: 8.0,
                fitness_memory_eta: 0.8,
                risk_aversion_sigma2: 1.0,
                shock_innovations: vec![0.01, -0.005, 0.003],
            },
        );
        let pen = ql_models::evaluate_penman_reoi_and_ohlson_juettner_aeg_valuation(
            &ql_models::PenmanReoiOhlsonJuettnerSpec {
                net_operating_assets_0: 100.0,
                net_financial_obligations_0: 30.0,
                operating_income_after_tax_1: 12.0,
                operating_income_after_tax_2: 13.0,
                net_financial_expense_after_tax_1: 2.0,
                wacc: r + 0.02,
                terminal_reoi_growth: 0.02,
                current_share_price: m.eq_spot,
                forward_eps_1: 5.0,
                forward_eps_2: 5.5,
                forward_dps_1: 2.0,
                perpetual_aeg_growth: 0.03,
            },
        );
        k.bond_present_value
            + cmo.pac_present_value
            + cb.perpetual_dynkin_cb_fair_value
            + cb.asquith_safety_call_trigger_stock_price * 1e-2
            + cb.conversion_value_to_call_ratio
            + asu.basic_eps
            + asu.asu2020_06_instrument_c_net_share_eps
            + asu.asu2024_04_induced_conversion_expense * 1e-2
            + asu.cpdi_projected_contingent_terminal_payment * 1e-3
            + modif.pv_modified_cashflows_at_orig_eir
            + modif.prospective_modified_eir
            + colva.ctd_multi_currency_colva
            + evt.weissman_extreme_var * 1e-3
            + tlf.bouchaud_potters_non_gaussian_var
            + attr.cumulative_active_return
            + attr.karnosky_singer_security_selection
            + attr.karnosky_singer_currency_management
            + attr.menchero_natural_scaling_multiplier * 1e-3
            + tm.treynor_mazuy_timing_gamma
            + tm.dgtw_characteristic_selectivity_cs
            + bh.terminal_price_deviation
            + pen.reoi_intrinsic_equity_value * 1e-2
            + pen.ohlson_juettner_implied_cost_of_equity
    }

    pub fn fabozzi_krd_cmo_pac_asquith_cb_asc470_colva_live_metric(&self) -> f64 {
        self.eval_live_metric(
            Self::fabozzi_krd_cmo_pac_asquith_cb_asc470_colva_live_metric_from_market,
        )
    }

    pub fn step_tick(&mut self) -> WorkstationFrameData {
        self.tick += 1;
        let market = self.scenario_market();
        let convertible_desk_snapshot = self.active_convertible_desk_snapshot(&market);
        let start = Instant::now();
        let summary = self.evaluate_scenario_portfolio(&market);
        let elapsed = start.elapsed().as_secs_f64() * 1e6;
        // Keep the public DAG current even when reusing a cached scenario frame.
        // Stressed scenarios are market-invariant across ticks.  Reuse the
        // fully evaluated frame and only update presentation-time fields;
        // Normal intentionally carries a tiny spot drift and therefore does
        // not hit this whole-frame cache on every tick.
        if let Some(cached) = self.scenario_frame_cache.iter().find(|entry| {
            entry.scenario == self.scenario
                && ql_portfolio::same_market_snapshot(&entry.market, &market)
        }) {
            let mut frame = cached.frame.clone();
            let prev = self.npv_history.last().copied().unwrap_or(frame.total_npv);
            self.last_summary = summary.clone();
            frame.tick = self.tick;
            frame.chart_mode = self.chart_mode;
            frame.eval_micros = elapsed;
            frame.intraday_pnl = frame.total_npv - prev;
            frame.dag_recomputed_trades = summary.last_trade_recomputes;
            frame.dag_curves_rebuilt = summary.last_curve_recomputes > 0;
            frame.convertible_desk_snapshot = convertible_desk_snapshot.clone();
            frame.convertible_snapshot = convertible_desk_snapshot.clone();
            self.npv_history.push(frame.total_npv);
            self.refresh_chart(&frame);
            return frame;
        }
        let (credit_raw, jtd, _, cds_npv) = self.credit_metrics(&market, self.scenario);
        let (cva, dva, fva) = self.xva_metrics(&market, self.scenario);
        let mva = self.mva_metric(&market);
        let (inflation, inflation_npv) = self.inflation_metrics(&market, self.scenario);
        let active_curves = self.active_curve_system(&market);
        let curve = FlatForwardCurve::new(market.ref_date, market.ois_quotes[0]);
        let credit_bump = self.scenario_credit_bump();
        // Live telemetry evaluates representative engines on the
        // current market/scenario snapshot so every tick and stress path is
        // reflected in the workstation metric.
        let sinhou_metric = price_sinh_ou_rfr_caplet(
            &SinhOuRfrCapletSpec {
                notional: 100.0,
                start_time: 0.5,
                end_time: 0.75,
                strike: market.ois_quotes[0] + credit_bump,
                alpha_mean_reversion: 0.05,
                sigma_short_rate: (0.01 + market.eq_vol * 0.03).max(1e-4),
                gamma_smile: 1.0 + market.eq_vol,
                y_star_skew: -0.15,
                is_caplet: true,
                is_backward_compounded: true,
            },
            &curve,
        )
        .npv
        .val();
        let mrb_metric = evaluate_mixed_rough_bergomi_vix(&MixedRoughBergomiVixSpec {
            xi0: (market.eq_vol * market.eq_vol).max(1e-4),
            hurst: 0.12,
            mixing_weight_lambda: 0.55,
            nu1: 0.9,
            nu2: 2.0 + market.eq_vol,
            expiry: 0.25,
            vix_window: 1.0 / 12.0,
            strike: 20.0,
            discount_factor: (-market.ois_quotes[0] * 0.25).exp(),
        })
        .vix_call_price
        .val();
        let choi_metric =
            ql_exotics::price_choi_sum_of_bsm_basket_option(&ql_exotics::ChoiSumOfBsmBasketSpec {
                spots: vec![market.eq_spot.max(1e-4), (0.9 * market.eq_spot).max(1e-4)],
                weights: vec![1.0, -1.0],
                vols: vec![market.eq_vol.max(1e-4), (0.8 * market.eq_vol).max(1e-4)],
                div_yields: vec![0.01, 0.02],
                correlation_matrix: vec![vec![1.0, 0.5], vec![0.5, 1.0]],
                strike: 5.0 + credit_bump * 100.0,
                risk_free_rate: market.ois_quotes[0],
                expiry: 1.0,
                is_call: true,
            })
            .price
            .val();
        let afs_metric = solve_alfonsi_fruth_schied_lob_execution(&AlfonsiFruthSchiedLobSpec {
            total_order_size: 100.0 + market.eq_spot * 0.01,
            horizon: 1.0,
            num_intervals: 4,
            lob_density_q: 50.0,
            shape_exponent_alpha: 0.4,
            resilience_rho: 1.2 + market.eq_vol,
        })
        .volume_resilience_cost
        .val();
        let exvar_metric =
            evaluate_and_optimize_expectile_portfolio(&ExpectileRiskAndPortfolioSpec {
                scenario_returns: vec![
                    vec![-0.07 - credit_bump, -0.01],
                    vec![-0.04, -0.005],
                    vec![0.02 - market.eq_vol * 0.01, 0.008],
                    vec![0.05, 0.012],
                ],
                initial_weights: vec![0.5, 0.5],
                tau_confidence: 0.85,
                return_weight_lambda: 0.2,
                smoothing_eps: 1e-3,
            })
            .optimal_expectile_exvar
            .val();
        let speed_metric =
            evaluate_third_order_speed_vol_expansion(&ThirdOrderSpeedVolExpansionSpec {
                xi0: (market.eq_vol * market.eq_vol).max(1e-4),
                omega_vol_of_vol: 1.8,
                k_mean_reversion: 3.0,
                expiry: 0.25,
                window_delta: 1.0 / 12.0,
                strike: 0.20,
                discount_factor: (-market.ois_quotes[0] * 0.25).exp(),
            })
            .call_price
            .val();

        // Complete telemetry: all fourteen engines consume the live
        // market/scenario snapshot so rates, equity, credit and tick changes
        // propagate through the aggregate metric.
        let cir_metric = ql_rates::price_cirpp_sofr_futures(
            &ql_rates::CirppSofrFuturesSpec {
                start_time: 0.5,
                end_time: 0.75,
                x0: market.ois_quotes[0] + credit_bump,
                b_drift: 0.006,
                beta_mean_reversion: 0.20,
                sigma: 0.06 + market.eq_vol * 0.02,
            },
            &curve,
        )
        .futures_rate_3m_compounded
        .val();
        let bk_metric = ql_fixed_income::analyze_black_karasinski_callable_frn_oas_ad(
            &ql_fixed_income::BlackKarasinskiCallableFrnSpec {
                face_amount: 100.0,
                quoted_margin: 0.008,
                cap_rate: 0.055,
                floor_rate: 0.020,
                maturity: 2.0,
                coupon_steps: 6,
                mean_reversion: 0.15,
                log_rate_vol: 0.22 + market.eq_vol * 0.005,
                flat_zero_rate: market.ois_quotes[0],
                call_price: 100.2,
                first_call_time: 1.0,
                target_market_price: 99.8 + credit_bump * 100.0,
                smoothing_eps: 1e-3,
            },
        )
        .oas_spread
        .val();
        let surv = ql_credit::SurvivalProbabilityCurve::new(
            market.ref_date,
            vec![1.0, 2.0, 3.0, 4.0, 5.0],
            vec![0.025 + credit_bump; 5],
        );
        let mb_metric = ql_credit::price_morini_brigo_credit_index_option(
            &ql_credit::MoriniBrigoIndexOptionSpec {
                notional: 100.0,
                strike_spread: 0.025 + credit_bump,
                option_expiry: 1.0,
                payment_times: vec![2.0, 3.0, 4.0, 5.0],
                recovery_rate: 0.40,
                spread_vol: 0.45 + market.eq_vol * 0.01,
                num_constituents: 50,
                systemic_copula_corr: 0.60,
                is_payer: true,
            },
            &curve,
            &surv,
        )
        .npv
        .val();
        let wwm_metric = ql_xva::compute_brigo_vrins_wwm_cva(&ql_xva::BrigoVrinsWwmCvaSpec {
            times: vec![0.5, 1.0, 2.0],
            discount_rate: market.ois_quotes[0],
            base_mtm_profile: vec![10.0 + market.eq_spot * 0.01, 12.0, 11.0],
            exposure_vol_nu: 8.0,
            is_brownian_bridge_swap: false,
            y0: 0.02,
            cir_kappa: 0.35,
            cir_theta: 0.025,
            cir_vol: 0.08,
            intensity_shift_psi: 0.005,
            wwr_correlation: 0.60,
            lgd: 0.60,
        })
        .wwm_cva
        .val();
        let bcs_metric =
            ql_xva::compute_bichuch_capponi_sturm_xva_band(&ql_xva::AsymmetricRateXvaBandSpec {
                maturity: 1.0,
                num_steps: 6,
                clean_claim_value: 25.0 + market.eq_spot * 0.01,
                clean_delta_notional: 40.0,
                asset_vol: 0.20 + market.eq_vol * 0.005,
                collateral_alpha: 0.50,
                dividend_discount_rate: 0.02,
                repo_lend_rate: 0.020,
                repo_borrow_rate: 0.024,
                funding_lend_rate: 0.022,
                funding_borrow_rate: 0.036 + credit_bump,
                collateral_lend_rate: 0.020,
                collateral_borrow_rate: 0.022,
                own_bond_yield_mu_i: 0.042,
                cpty_bond_yield_mu_c: 0.048 + credit_bump,
                own_lgd: 0.60,
                cpty_lgd: 0.60,
            })
            .no_arbitrage_band_width
            .val();
        let ldz_metric = ql_exotics::price_li_deng_zhou_multi_spread_option(
            &ql_exotics::LiDengZhouMultiSpreadSpec {
                long_spot: market.eq_spot,
                long_div_yield: 0.01,
                long_vol: market.eq_vol.max(1e-4),
                short_spots: vec![0.9 * market.eq_spot, 0.85 * market.eq_spot],
                short_weights: vec![0.5, 0.5],
                short_div_yields: vec![0.015, 0.02],
                short_vols: vec![0.20, 0.22],
                correlation_matrix: vec![
                    vec![1.0, 0.5, 0.4],
                    vec![0.5, 1.0, 0.6],
                    vec![0.4, 0.6, 1.0],
                ],
                strike: 5.0 + credit_bump * 100.0,
                risk_free_rate: market.ois_quotes[0],
                expiry: 1.0,
                is_call: true,
            },
        )
        .price
        .val();
        let mrjd_metric = ql_commodities::price_hikspoors_jaimungal_mrjd_commodity(
            &ql_commodities::HikspoorsJaimungalMrjdSpec {
                x0: 0.10,
                y0: 4.20 + market.eq_spot * 0.001,
                j0_spike: 0.04,
                seasonal_phi: 0.0,
                kappa_x: 1.5,
                sigma_x: 0.35 + market.eq_vol * 0.005,
                mu_y_rn: 0.02,
                sigma_y: 0.18,
                rho_xy: -0.2,
                kappa_j_spike: 12.0,
                jump_intensity: 2.5 + credit_bump * 10.0,
                mean_jump_size: 0.22,
                option_expiry: 0.5,
                futures_maturity: 1.0,
                strike: 70.0,
                risk_free_rate: market.ois_quotes[0],
                is_call: true,
            },
        )
        .futures_option_price
        .val();
        let pcrp_metric = ql_portfolio::solve_principal_component_risk_parity(
            &ql_portfolio::FactorEigenRiskParitySpec {
                covariance: vec![
                    vec![0.04 + market.eq_vol * 0.0005, 0.02],
                    vec![0.02, 0.05 + credit_bump * 0.01],
                ],
                factor_risk_budgets: vec![0.5, 0.5],
            },
        )
        .weights[0]
            .val();
        let sinhou_mb_rbergomi_choi_afs_expectile_metric = sinhou_metric
            + mrb_metric
            + choi_metric
            + afs_metric
            + exvar_metric
            + speed_metric
            + cir_metric
            + bk_metric
            + mb_metric
            + wwm_metric
            + bcs_metric
            + ldz_metric
            + mrjd_metric
            + pcrp_metric;
        let fx = FxVannaVolgaSmile::new(
            market.eq_spot,
            0.03,
            0.01,
            1.0,
            FxSmileQuote {
                atm_vol: 0.1,
                rr_25d: 0.01,
                bf_25d: 0.005,
            },
        );
        let fx_delta =
            garman_kohlhagen_spot_delta(market.eq_spot, fx.k3, fx.sigma3, 1.0, 0.03, 0.01, true)
                .val();
        // Assemble the actual cross-asset SIMM buckets from the current
        // sensitivities, rather than applying one arbitrary scalar weight to
        // the whole IR ladder.  All values are expressed in the same dollar
        // sensitivity units before the risk weights are applied.
        let buckets = [
            SimmBucket {
                sensitivities: summary.total_par_dv01.iter().map(|x| *x * 1e-4).collect(),
                risk_weights: vec![50.0; summary.total_par_dv01.len()],
                concentration_threshold: 1e6,
                intra_corr: vec![
                    vec![1.0; summary.total_par_dv01.len()];
                    summary.total_par_dv01.len()
                ],
            },
            SimmBucket {
                sensitivities: vec![inflation],
                risk_weights: vec![50.0],
                concentration_threshold: 1e6,
                intra_corr: vec![vec![1.0]],
            },
            SimmBucket {
                sensitivities: credit_raw.iter().map(|(_, value)| *value * 1e-4).collect(),
                risk_weights: vec![100.0; credit_raw.len()],
                concentration_threshold: 1e6,
                intra_corr: vec![vec![1.0; credit_raw.len()]; credit_raw.len()],
            },
            SimmBucket {
                sensitivities: vec![summary.total_eq_delta * market.eq_spot],
                risk_weights: vec![0.15],
                concentration_threshold: 1e6,
                intra_corr: vec![vec![1.0]],
            },
            SimmBucket {
                sensitivities: vec![fx_delta * market.eq_spot],
                risk_weights: vec![0.08],
                concentration_threshold: 1e6,
                intra_corr: vec![vec![1.0]],
            },
        ];
        let class = |bucket: &SimmBucket<f64>| {
            compute_isda_simm(std::slice::from_ref(bucket), &[vec![1.0]])
        };
        let ir_margin = compute_isda_simm(&buckets[..2], &[vec![1.0, 0.5], vec![0.5, 1.0]]);
        let class_margins = [
            ir_margin,
            class(&buckets[2]),
            0.0,
            class(&buckets[3]),
            0.0,
            class(&buckets[4]),
        ];
        let simm = compute_isda_simm_6_risk_classes(&class_margins);
        let adjusted_total_npv = summary.total_npv + cds_npv + inflation_npv;
        let prev = self
            .npv_history
            .last()
            .copied()
            .unwrap_or(adjusted_total_npv);
        self.npv_history.push(adjusted_total_npv);
        self.last_summary = summary.clone();
        let rate = active_curves.curves[0].zero_rate(1.0).val();
        let eq_vega = {
            let params = HestonParams {
                v0: ql_ad::Dual::<1>::variable(market.eq_vol * market.eq_vol, 0),
                kappa: ql_ad::Dual::from_value(market.heston_params.kappa),
                theta: ql_ad::Dual::from_value(market.heston_params.theta),
                sigma_v: ql_ad::Dual::from_value(market.heston_params.sigma_v),
                rho: ql_ad::Dual::from_value(market.heston_params.rho),
            };
            let v = ql_models::heston_cos_price(
                ql_ad::Dual::from_value(market.eq_spot),
                ql_ad::Dual::from_value(100.0),
                ql_ad::Dual::from_value(1.0),
                ql_ad::Dual::from_value(rate),
                ql_ad::Dual::from_value(0.0),
                &params,
                128,
                10.0,
                true,
            );
            v.d[0] * 2.0 * market.eq_vol
        };
        let ir_buckets: Vec<(String, f64)> = summary
            .total_par_dv01
            .iter()
            .enumerate()
            .map(|(i, x)| {
                let label = ["OIS 1Y", "OIS 2Y", "OIS 5Y", "FWD 1Y", "FWD 2Y", "FWD 5Y"]
                    .get(i)
                    .map(|s| (*s).to_string())
                    .unwrap_or_else(|| format!("Pillar {}", i + 1));
                (label, *x * 1e-4)
            })
            .collect();
        let credit_buckets: Vec<(String, f64)> = credit_raw
            .iter()
            .map(|(label, value)| (label.clone(), *value * 1e-4))
            .collect();
        let irs_npv = if let (Some(ois), Some(fwd)) =
            (active_curves.curves.first(), active_curves.curves.get(1))
        {
            let spec = VanillaSwapSpec {
                effective_date: market.ref_date,
                termination_date: market.ref_date.add_months(60, false),
                notional: 1_000_000.0,
                fixed_rate_or_coupon: 0.02,
                fixed_tenor: Period::Years(1),
                float_tenor: Period::Years(1),
                calendar: Arc::new(BitsetCalendar::weekend_only()),
                bdc: BusinessDayConvention::Unadjusted,
                fixed_dc: DayCounter::Act365Fixed,
                float_dc: DayCounter::Act365Fixed,
                swap_type: SwapType::Payer,
            };
            spec.resolve(market.ref_date).npv(ois, fwd)
        } else {
            0.0
        };
        let heston_npv = ql_models::heston_cos_price(
            market.eq_spot,
            100.0,
            1.0,
            rate,
            0.0,
            &market.heston_params,
            128,
            10.0,
            true,
        );
        let script_npv = match self.trades.get(5) {
            Some(PortfolioTrade::ScriptedNote { program, .. }) => ql_scripting::ScriptMcEngine {
                n_paths: 1024,
                seed: 42,
            }
            .price_gbm(program, market.eq_spot, market.eq_vol, rate, 0.0)
            .val(),
            _ => 0.0,
        };
        let (_, inflation_curve) = self.inflation_calibration(&market, self.scenario);
        let zciis = ZeroCouponInflationSwap {
            notional: 1_000_000.0,
            fixed_rate: 0.021,
            maturity_years: 5.0,
            target_month: Some(7),
            pay_fixed: true,
        };
        let zciis_npv = zciis
            .npv(&inflation_curve.discount, &inflation_curve.curve)
            .val();
        let g2_swaption = EuropeanSwaption {
            notional: 1_000_000.0,
            strike: 0.025,
            expiry: 1.0,
            swap_times: (1..=6).map(|x| x as f64).collect(),
            is_payer: true,
            settlement: SwaptionSettlement::Physical,
        };
        let g2 = G2PlusPlus {
            a: 0.1,
            sigma: 0.01,
            b: 0.3,
            eta: 0.015,
            rho: -0.75,
        };
        let g2_npv = g2
            .swaption_price(&active_curves.curves[0], &g2_swaption, 16)
            .val();
        let vg = VarianceGamma {
            sigma: 0.18,
            nu: 0.20,
            theta: -0.10,
        };
        let levy_npv = cos_levy_price(
            &vg,
            market.eq_spot,
            100.0,
            rate,
            0.0,
            1.0,
            ql_instruments::OptionType::Call,
            128,
        )
        .val();
        let conv_spec = ConvertibleBondSpec {
            spot: market.eq_spot,
            conversion_ratio: 1.0,
            face_value: 100.0,
            coupon_rate: 0.03,
            coupon_times: (1..=3).map(|x| x as f64).collect(),
            maturity: 3.0,
            rate,
            div_yield: 0.0,
            credit_spread: 0.02,
            vol: market.eq_vol,
            call_price: None,
            put_price: None,
        };
        let (conv_npv, _) = price_convertible_bond_tf(&conv_spec, 48);
        let rfr_spec = RfrCapletSpec {
            notional: 1_000_000.0,
            forward_rate: 0.045,
            strike: 0.04,
            tau_0: 0.5,
            tau_1: 1.0,
            accrual_fraction: 0.5,
            discount_tau_1: active_curves.curves[0].discount_factor(1.0).val(),
            is_caplet: true,
            rate_type: RfrRateType::BackwardLooking,
        };
        let rfr_npv =
            willems_backward_sabr_caplet_price(&rfr_spec, 0.08, 0.5, -0.35, 0.45, 1.0).val();
        let xccs = ConstNotionalXccs {
            dom_notional: 1_100_000.0,
            for_notional: 1_000_000.0,
            spot_fx: 1.1,
            payment_times: (1..=5).map(|x| x as f64).collect(),
            accrual_fractions: vec![1.0; 5],
            for_basis_spread: 0.001,
            dom_spread: 0.0,
            receive_foreign: true,
        };
        let xccs_npv = xccs
            .npv(
                &active_curves.curves[0],
                &active_curves.curves[1],
                &active_curves.curves[1],
            )
            .val();
        let es = gaussian_expected_shortfall(
            summary.total_npv,
            summary.total_eq_delta.abs().max(1.0),
            0.975,
        );
        let rough_params = LiftedHestonParams {
            v0: market.heston_params.v0,
            lambda: market.heston_params.kappa,
            theta: market.heston_params.theta,
            nu: market.heston_params.sigma_v,
            rho: market.heston_params.rho,
            hurst: 0.1,
            n_factors: 8,
            r_n: 2.5,
        };
        let rough_npv = lifted_heston_cos_price(
            market.eq_spot,
            100.0,
            1.0,
            rate,
            0.0,
            &rough_params,
            64,
            8.0,
            16,
            true,
        )
        .val();
        let barrier_spec = BarrierOptionSpec {
            option_type: ql_instruments::OptionType::Call,
            barrier_type: ExoticBarrierType::DownOut,
            spot: market.eq_spot,
            strike: 100.0,
            barrier: 90.0,
            rebate: 0.0,
            rate,
            div_yield: 0.0,
            vol: market.eq_vol,
            expiry: 1.0,
            monitoring: MonitoringFrequency::Discrete { observations: 12 },
        };
        let barrier_npv = price_barrier_option(&barrier_spec).val();
        let commodity = SchwartzSmith2F {
            chi0: 0.0,
            xi0: market.eq_spot.ln(),
            kappa: 1.0,
            sigma_chi: 0.3,
            mu_xi: 0.0,
            sigma_xi: 0.2,
            rho: -0.3,
        };
        let commodity_futures = commodity.futures_price(1.0);
        let commodity_option = commodity
            .price_futures_option(
                1.0,
                1.5,
                commodity_futures,
                rate,
                ql_instruments::OptionType::Call,
            )
            .val();
        let crack = kirk_spread_option(
            commodity_futures,
            3.0,
            0.0,
            0.3,
            0.25,
            0.2,
            rate,
            1.0,
            ql_instruments::OptionType::Call,
        )
        .val();
        // Live telemetry for the final two workstation tabs.  These
        // are deliberately computed from the active scenario curves rather
        // than being display-only constants.
        let bermudan = BermudanSwaption {
            notional: 1_000_000.0,
            strike: 0.02,
            exercise_times: vec![1.0, 2.0, 3.0],
            swap_times: (0..=5).map(|x| x as f64).collect(),
            is_payer: true,
            settlement: SwaptionSettlement::Physical,
        };
        let bermudan_value = HullWhiteBermudanTreeEngine { steps: 30 }
            .price_single_curve(
                &HullWhite1F {
                    a: 0.05,
                    sigma: 0.01,
                },
                &active_curves.curves[0],
                &bermudan,
            )
            .val();
        let sa_report = compute_sa_ccr_ead(&SaCcrNettingSet {
            trades: vec![SaCcrTrade {
                mtm: irs_npv,
                notional: 1_000_000.0,
                maturity: 5.0,
                asset_class: SaCcrAssetClass::InterestRate {
                    ccy: "USD".to_string(),
                    start_time: 0.0,
                    end_time: 5.0,
                },
                is_long_primary: true,
                option_spec: None,
            }],
            collateral: 0.0,
            is_margined: false,
            threshold: 0.0,
            mta: 0.0,
            nica: 0.0,
            mpor_years: 0.5,
        });
        let commodity_curve = CommodityFuturesCurve::from_futures_pillars(
            vec![1.0, 2.0, 3.0],
            &[80.0, 81.0, 82.0],
            ql_commodities::SeasonalParams {
                a1: 0.0,
                b1: 0.0,
                a2: 0.0,
                b2: 0.0,
            },
        );
        let swing_value = price_swing_option(
            &SwingOptionSpec {
                exercise_times: vec![1.0, 2.0, 3.0],
                strike: 80.0,
                unit_volume: 1.0,
                min_exercises: 0,
                max_exercises: 2,
                is_call: true,
            },
            &commodity_curve,
            1.0,
            0.3,
            rate,
            2,
        )
        .val();
        let qp = box_constrained_markowitz_weights(&BoxConstrainedMarkowitzSpec {
            covariance: vec![vec![0.04, 0.01], vec![0.01, 0.09]],
            expected_returns: vec![0.06, market.ois_quotes[2]],
            risk_aversion: 3.0,
            lower_bounds: vec![0.15, 0.15],
            upper_bounds: vec![0.80, 0.80],
        });
        let qp_value = qp[0];
        let storage_value = price_gas_storage(
            &GasStorageSpec {
                decision_times: vec![1.0, 2.0],
                max_capacity: 10.0,
                initial_inventory: 5.0,
                max_injection_rate: 5.0,
                max_withdrawal_rate: 5.0,
                injection_loss: 0.0,
                withdrawal_loss: 0.0,
                injection_cost: 0.0,
                withdrawal_cost: 0.0,
                inventory_grid_points: 10,
            },
            &commodity_curve,
            1.0,
            0.3,
            rate,
        );
        let sabr_forward = market.eq_spot / 100.0;
        let sabr_quotes = (0..5)
            .map(|i| SmileStrikeQuote {
                strike: sabr_forward * (0.96 + 0.02 * i as f64),
                market_vol: 0.20 + 0.004 * (i as f64 - 2.0).abs(),
                weight: 1.0,
            })
            .collect::<Vec<_>>();
        let sabr_live =
            CalibratedSabrSmile::calibrate(sabr_forward, 1.0, 0.5, (0.1, -0.2, 0.4), &sabr_quotes)
                .expect("live SABR telemetry");
        let (sabr_atm, sabr_vega) = sabr_live.vol_and_quote_vega(sabr_forward);
        let sabr_metric = sabr_atm + sabr_vega.iter().sum::<f64>();
        let rough_metric = rbergomi_hybrid_mc_price(
            market.eq_spot,
            100.0,
            1.0,
            rate,
            0.0,
            &RoughBergomiParams {
                xi0: market.heston_params.v0,
                eta: market.heston_params.sigma_v,
                rho: market.heston_params.rho,
                hurst: 0.1,
            },
            8,
            64,
            true,
            self.tick as u64,
        )
        .val()
            + price_worst_of_autocallable(
                &WorstOfAutocallableSpec {
                    notional: 1.0,
                    spots: vec![market.eq_spot, market.eq_spot * 0.98],
                    vols: vec![market.eq_vol, market.eq_vol * 1.05],
                    divs: vec![0.0, 0.0],
                    rate,
                    correlation: vec![vec![1.0, 0.5], vec![0.5, 1.0]],
                    observation_times: vec![0.5, 1.0],
                    autocall_barriers: vec![1.05, 1.05],
                    redemption_bonuses: vec![0.0, 0.0],
                    coupon_barriers: vec![0.8, 0.8],
                    coupon_rates: vec![0.03, 0.03],
                    memory_coupon: true,
                    knock_in_barrier: 0.65,
                    put_strike: 1.0,
                    observe_ki_all_dates: true,
                    smoothing_half_width: 0.01,
                    smooth_min_temp: 0.01,
                },
                32,
                self.tick as u64 + 17,
            )
            .unwrap_or(0.0);
        let execution_metric = obizhaeva_wang_execution(&ObizhaevaWangSpec {
            initial_inventory: 1_000_000.0,
            trade_times: (0..=8).map(|i| i as f64 / 8.0).collect(),
            volatility: market.eq_vol,
            transient_impact: 0.01,
            resilience_speed: 0.5,
            temporary_impact: 0.001,
            risk_aversion: 0.1,
        })
        .mean_variance_utility
        .val()
            + compute_frtb_sa(&ql_xva::FrtbSaSpec {
                buckets: vec![ql_xva::FrtbSensitivityBucket {
                    risk_class: ql_xva::FrtbRiskClass::Girr,
                    bucket_id: 0,
                    delta_sensitivities: vec![summary.total_par_dv01.iter().sum::<f64>()],
                    delta_risk_weights: vec![0.015],
                    vega_sensitivities: vec![sabr_metric],
                    vega_risk_weights: vec![0.55],
                    curvature_up_pnl: vec![0.0],
                    curvature_down_pnl: vec![0.0],
                    curvature_shock_weights: vec![0.015],
                    intra_bucket_corr: vec![vec![1.0]],
                }],
                inter_bucket_corr: vec![],
                drc_obligors: vec![],
                exotic_residual_notionals: vec![],
                other_residual_notionals: vec![],
            })
            .sbm_med
                * 1e-3
            + sabr_metric * 1e-3;
        // Tab 23 telemetry must be sourced from the four engines named
        // by the tab, rather than reusing the SLV/FRTB aggregates above.  Keep
        // each contribution tied to the active scenario so a stress tick is
        // observable in the workstation frame and in the rendered dashboard.
        let monotone_curve = MonotoneConvexZeroCurve::new(
            market.ref_date,
            vec![1.0, 2.0, 5.0],
            market.ois_quotes.to_vec(),
        );
        let monotone_metric = [0.5, 1.5, 3.0]
            .iter()
            .map(|&t| monotone_curve.zero_rate(t).val())
            .sum::<f64>();
        let vix_params = BatesParams {
            heston: market.heston_params,
            lambda: 0.1,
            mu_j: -0.05,
            sigma_j: 0.2,
        };
        let vix =
            heston_bates_vix_future_and_option_price(&vix_params, 1.0, 30.0 / 365.0, 0.2, 0.98);
        let parisian = ParisianBarrierOptionSpec {
            option_type: ql_instruments::OptionType::Call,
            barrier_type: ExoticBarrierType::DownOut,
            clock_kind: ExcursionClockKind::ParisianConsecutive,
            spot: market.eq_spot,
            strike: 100.0,
            barrier: 90.0,
            rebate: 0.0,
            window_duration: 0.20,
            rate,
            div_yield: 0.0,
            vol: market.eq_vol,
            expiry: 1.0,
        };
        let parisian_metric = price_parisian_option_mc_ad(&parisian, 64, 16, 0.01, 23).val();
        let robust_weights = robust_markowitz_weights(&RobustMarkowitzSpec {
            covariance: vec![vec![0.04, 0.01], vec![0.01, 0.09]],
            return_uncertainty_cov: vec![vec![0.01, 0.0], vec![0.0, 0.02]],
            expected_returns: vec![0.06, market.ois_quotes[2]],
            risk_aversion: 3.0,
            uncertainty_radius: 0.1,
            lower_bounds: vec![0.0, 0.0],
            upper_bounds: vec![0.8, 0.8],
        });
        let robust_metric = robust_weights
            .iter()
            .enumerate()
            .map(|(i, weight)| (i + 1) as f64 * weight)
            .sum::<f64>();
        let vix_parisian_robust_metric = monotone_metric
            + vix.vix_future
            + vix.call_price
            + vix.put_price
            + parisian_metric
            + robust_metric;
        let dh_metric = double_heston_cos_price(
            market.eq_spot,
            100.0,
            1.0,
            rate,
            0.0,
            &DoubleHestonParams {
                factor1: market.heston_params,
                factor2: HestonParams {
                    v0: 0.01,
                    kappa: 2.0,
                    theta: 0.01,
                    sigma_v: 0.2,
                    rho: -0.3,
                },
            },
            48,
            10.0,
            true,
        )
        .val();
        let tarf_metric = price_fx_tarf_mc_ad(
            &FxTarfSpec {
                notional: 100.0,
                spot: 1.05,
                strike: 1.0,
                r_dom: rate,
                r_for: 0.01,
                vol: 0.12,
                fixing_times: vec![0.25, 0.5, 0.75, 1.0],
                target_profit: 0.15,
                downside_leverage: 1.5,
                is_exporter_call: true,
                cap_convention: FxTarfCapConvention::ExactCap,
                smoothing_eps: 1e-3,
            },
            32,
            7,
        )
        .npv;
        let coco_metric = price_coco_bond_ds(&CocoBondSpec {
            face_value: 100.0,
            coupon_rate: 0.05,
            coupon_times: vec![1.0, 2.0],
            maturity: 2.0,
            rate,
            credit_spread: 0.015,
            spot: market.eq_spot,
            trigger_barrier: 60.0,
            div_yield: 0.0,
            eq_vol: market.eq_vol,
            trigger_payoff: CocoTriggerPayoff::WriteDown {
                recovery_fraction: 0.4,
            },
        })
        .dirty_price;
        let hrp_w = hierarchical_risk_parity_weights(&[vec![0.04, 0.01], vec![0.01, 0.09]]);
        let double_heston_tarf_coco_hrp_metric =
            dh_metric + tarf_metric + coco_metric + hrp_w[0] + 2.0 * hrp_w[1];
        let jy_curve = ZeroInflationCurve::new(
            market.ref_date,
            100.0,
            vec![1.0, 2.0, 5.0, 10.0],
            vec![0.02, 0.021, 0.023, 0.025],
            None,
        );
        let jy_instrument = YoYInflationCapFloor {
            notional: 1.0,
            maturity_years: 10,
            cap_rate: Some(0.025),
            floor_rate: None,
            gearing: 1.0,
            spread: 0.0,
            cap_floor_type: YoYInflationCapFloorType::Cap,
        };
        let jy_value = price_yoy_capfloor_jarrow_yildirim(
            &jy_instrument,
            &active_curves.curves[0],
            &jy_curve,
            &JarrowYildirimParams {
                a_nom: 0.1,
                sigma_nom: 0.01,
                a_real: 0.08,
                sigma_real: 0.012,
                sigma_cpi: 0.01,
                rho_nom_real: 0.2,
                rho_nom_cpi: 0.1,
                rho_real_cpi: -0.2,
            },
        )
        .0
        .val();
        let tba = analyze_tba_dollar_roll(&TbaDollarRollSpec {
            front_clean_price: 99.0,
            back_clean_price: 98.5,
            wac: 0.04,
            pass_through_rate: 0.035,
            remaining_months: 120,
            front_accrued_fraction: 0.5,
            back_accrued_fraction: 0.5,
            roll_period_years: 1.0,
            assumed_cpr: 0.06,
            repo_rate: rate,
        });
        let pool = price_specified_pool_mbs(
            &SpecifiedPoolMbsSpec {
                original_balance: 100.0,
                wac: 0.04,
                pass_through_rate: 0.035,
                term_months: 120,
                seasoning_months: 30,
                cpr_min: 0.02,
                cpr_max: 0.10,
                refi_slope: 2.0,
                refi_inflection: 0.0,
                primary_secondary_spread: 0.01,
                cdr: 0.002,
                loss_severity: 0.4,
            },
            &active_curves.curves[0],
            0.0,
        );
        let bg = bergomi_2f_implied_vol_bg(
            &Bergomi2FParams {
                xi0: 0.04,
                omega: 0.4,
                theta: 0.5,
                k1: 1.0,
                k2: 2.0,
                rho12: 0.25,
                rho_s1: -0.5,
                rho_s2: -0.3,
            },
            100.0,
            100.0,
            1.0,
        )
        .val();
        let returns = (0..16)
            .map(|i| {
                vec![
                    0.01 * (i as f64 - 7.0),
                    0.02 * ((i % 5) as f64 - 2.0),
                    0.015 * ((i % 3) as f64 - 1.0),
                    0.01 * ((i % 4) as f64 - 1.5),
                ]
            })
            .collect::<Vec<_>>();
        let gerber = gerber_covariance_matrix(&returns, 0.5, 1e-3).unwrap_or_default();
        let nco =
            nested_clustered_optimization_weights(&ql_portfolio::NestedClusteredOptimizationSpec {
                covariance: gerber,
                expected_returns: None,
                risk_aversion: 1.0,
                num_clusters: 2,
            });
        let jy_tba_bergomi_nco_metric = jy_value
            + tba.net_roll_advantage.val()
            + pool.pv.val() * 1e-3
            + bg
            + nco.iter().sum::<f64>();
        let cheyette = price_cheyette_swaption_markov_projection(
            &CheyetteSwaptionSpec {
                notional: 100.0,
                strike: 0.032,
                option_expiry: 1.0,
                payment_times: vec![2.0, 3.0, 4.0, 5.0],
                mean_reversion: 0.05,
                sigma0: 0.008,
                skew_b: -1.5,
                is_payer: true,
            },
            &active_curves.curves[0],
        );
        let cmo = price_cmo_waterfall(
            &CmoWaterfallSpec {
                original_balance: 100.0,
                wac: 0.05,
                pass_through_rate: 0.045,
                term_months: 24,
                psa_speed: 150.0,
                pac_collar_psa: Some((100.0, 300.0)),
                tranches: vec![
                    CmoTrancheSpec {
                        initial_balance: 60.0,
                        coupon_rate: 0.04,
                        is_pac: true,
                    },
                    CmoTrancheSpec {
                        initial_balance: 40.0,
                        coupon_rate: 0.045,
                        is_pac: false,
                    },
                ],
            },
            &active_curves.curves[0],
            0.0,
        );
        let qrh = qrh_implied_vol_expansion(
            &QuadraticRoughHestonParams {
                hurst: 0.1,
                nu: 0.35,
                lambda: 1.2,
                a: 0.45,
                b: 0.2,
                c: market.eq_vol * market.eq_vol,
                z0: 0.0,
            },
            market.eq_spot,
            market.eq_spot,
            1.0,
        );
        let ctd = analyze_treasury_futures_ctd(&TreasuryFuturesBasketSpec {
            futures_price: 98.5,
            delivery_time: 0.25,
            repo_rate: rate,
            notional_standard_yield: 0.06,
            deliverables: vec![
                TreasuryFutureDeliverable {
                    clean_price: 99.2,
                    coupon_rate: 0.06,
                    remaining_semiannual_periods: 16,
                    accrued_interest_spot: 0.5,
                    accrued_interest_delivery: 1.0,
                    interim_coupon: 0.0,
                    yield_vol: 0.008,
                    modified_duration: 6.5,
                },
                TreasuryFutureDeliverable {
                    clean_price: 89.0,
                    coupon_rate: 0.045,
                    remaining_semiannual_periods: 18,
                    accrued_interest_spot: 0.4,
                    accrued_interest_delivery: 0.8,
                    interim_coupon: 0.0,
                    yield_vol: 0.008,
                    modified_duration: 7.2,
                },
            ],
        })
        .option_adjusted_futures_price;
        let prdc = price_prdc_note_hybrid(&PrdcNoteSpec {
            notional: 100.0,
            spot_fx: 150.0,
            r_dom: 0.01,
            r_for: 0.04,
            a_dom: 0.05,
            sigma_dom: 0.008,
            a_for: 0.08,
            sigma_for: 0.01,
            sigma_fx: 0.12,
            rho_fx_dom: 0.3,
            rho_fx_for: -0.2,
            rho_dom_for: 0.25,
            coupon_times: vec![1.0, 2.0],
            foreign_gearing: 0.15,
            domestic_gearing: 0.10,
            coupon_cap: 0.08,
            fx_knockout_barrier: Some(180.0),
        })
        .npv;
        let factor_attr = factor_risk_attribution(
            &[0.4, 0.6],
            &[vec![1.1, 0.3], vec![0.8, 0.9]],
            &[vec![0.04, 0.005], vec![0.005, 0.02]],
            &[0.01, 0.015],
        )
        .total_volatility;
        let dd_returns = (0..16)
            .map(|i| -0.045 + 0.006 * i as f64 - 0.002 * rate)
            .collect::<Vec<_>>();
        let evar_cdar = conditional_drawdown_at_risk(&dd_returns, 0.75).cdar
            + entropic_value_at_risk(&dd_returns, 0.90);
        let base_quotes = vec![
            BaseCorrelationTrancheQuote {
                attachment: 0.0,
                detachment: 0.03,
                running_spread: 0.015 + rate,
                upfront: 0.0,
            },
            BaseCorrelationTrancheQuote {
                attachment: 0.03,
                detachment: 0.07,
                running_spread: 0.02 + rate,
                upfront: 0.0,
            },
        ];
        let base_corr = bootstrap_base_correlation_curve(
            &base_quotes,
            0.02 + rate * 0.1,
            0.4,
            rate,
            &[1.0, 2.0, 3.0, 4.0, 5.0],
        );
        let (_, base_fair, _) = ql_credit::price_mezzanine_tranche_base_correlation(
            &base_corr,
            0.02,
            0.05,
            0.02 + rate,
            100.0,
        );
        let cheyette_cmo_qrh_evar_metric = cheyette.npv.val()
            + cmo.total_structure_pv.val()
            + qrh.val()
            + ctd
            + prdc
            + evar_cdar
            + factor_attr
            + base_fair.val();
        let asw_discount_curve = FlatForwardCurve::new(market.ref_date, rate);
        let asw = analyze_bond_asset_swap_and_z_spread(
            &BondAssetSwapSpec {
                clean_price: 0.97,
                accrued_interest: 0.01,
                coupon_rate: 0.04,
                payment_times: vec![1.0, 2.0, 3.0, 4.0, 5.0],
                accrual_fractions: vec![1.0; 5],
            },
            &asw_discount_curve,
        );
        let mf = price_markov_functional_1f(
            &MarkovFunctionalSwaptionSpec {
                expiry: 1.0,
                payment_times: vec![2.0, 3.0, 4.0, 5.0],
                mean_reversion: 0.05 + rate * 0.1,
                atm_normal_vol: 0.008 + market.eq_vol * 0.01,
                sabr_rho: -0.25,
                sabr_nu: 0.35,
                strike: 0.031 + rate * 0.05,
                notional: 100.0,
                is_payer: true,
            },
            &asw_discount_curve,
            12,
        );
        let ba_cva = compute_ba_cva_capital(&BaCvaPortfolioSpec {
            counterparties: vec![BaCvaCounterpartySpec {
                risk_weight: 0.05,
                effective_maturity: 3.0,
                ead: 100.0 + market.eq_vol * 20.0,
                single_name_hedges: vec![BaCvaSingleNameHedge {
                    notional: 35.0,
                    maturity: 3.0,
                    hedge_correlation: 0.8,
                }],
            }],
            index_hedges: vec![],
            hurdle_rate: 0.10,
            risk_free_rate: rate,
        });
        let black_cox = analyze_structural_credit_black_cox(&BlackCoxStructuralSpec {
            asset_value: 140.0,
            debt_face_value: 100.0,
            default_barrier: 85.0,
            barrier_growth_rate: 0.02,
            asset_vol: 0.20 + market.eq_vol,
            risk_free_rate: rate + credit_bump,
            asset_payout_rate: 0.01,
            maturity: 3.0,
            recovery_rate: 0.40,
        });
        let ah_slice = solve_andreasen_huge_step(
            &AndreasenHugeGridSpec {
                forward: 100.0,
                rate,
                dt: 0.5,
                strike_min: 70.0,
                strike_max: 130.0,
                n_grid: 25,
                local_vol_atm: 0.18 + market.eq_vol,
                local_vol_skew: -0.15,
                local_vol_smile: 0.10,
            },
            None,
        );
        let ah_call = interpolate_andreasen_huge_call(&ah_slice, 100.0);
        let bess_futures_curve = CommodityFuturesCurve::from_futures_pillars(
            vec![0.25, 0.50, 0.75, 1.0],
            &[
                45.0 + market.eq_vol * 5.0 + market.eq_spot * 1e-3,
                58.0,
                42.0,
                62.0,
            ],
            ql_commodities::SeasonalParams {
                a1: 0.0,
                b1: 0.0,
                a2: 0.0,
                b2: 0.0,
            },
        );
        let bess = price_bess_arbitrage_dp(
            &BessSpec {
                decision_times: vec![0.25, 0.50, 0.75, 1.0],
                energy_capacity_mwh: 4.0,
                initial_soc_mwh: 2.0,
                max_charge_mw: 8.0,
                max_discharge_mw: 8.0,
                charge_efficiency: 0.92,
                discharge_efficiency: 0.92,
                cycle_degradation_cost: 1.5,
                ancillary_reserve_rate: 2.0,
                soc_grid_points: 3,
            },
            &bess_futures_curve,
            1.5,
            0.35 + market.eq_vol,
            rate,
        );
        let fx_accumulator = price_fx_accumulator_strip_no_ko(&FxAccumulatorSpec {
            base_notional_per_fixing: 1.0,
            spot: market.eq_spot,
            strike: 100.0,
            knockout_barrier: 120.0,
            r_dom: rate + credit_bump,
            r_for: 0.01,
            vol: market.eq_vol.max(0.01),
            fixing_times: vec![0.25, 0.50, 0.75, 1.0],
            guaranteed_fixings: 0,
            downside_gearing: 1.2,
            is_accumulator: true,
            smoothing_eps: 1e-6,
        });
        let atlas = price_atlas_option_mc_ad(
            &AtlasOptionSpec {
                spots: vec![market.eq_spot, market.eq_spot * 1.02, market.eq_spot * 0.98],
                vols: vec![market.eq_vol.max(0.01); 3],
                div_yields: vec![0.01; 3],
                correlation: 0.35,
                rate: rate + credit_bump,
                expiry: 1.0,
                strike: 0.0,
                notional: 1.0,
                remove_best: 0,
                remove_worst: 0,
            },
            32,
            17,
        );
        let take_or_pay = price_take_or_pay_contract(
            &TakeOrPayContractSpec {
                decision_times: vec![0.25, 0.50, 0.75, 1.0],
                strike: 50.0 + credit_bump,
                daily_min_qty: 1.0,
                daily_max_qty: 3.0,
                cumulative_min_qty: 6.0,
                cumulative_max_qty: 10.0,
                shortfall_penalty_rate: 50.0,
                daily_discretization_steps: 2,
            },
            &bess_futures_curve,
            1.5,
            0.30 + market.eq_vol,
            rate + credit_bump,
        );
        let bl = idzorek_black_litterman_posterior(&IdzorekBlackLittermanSpec {
            covariance: vec![vec![0.04, 0.01], vec![0.01, 0.09]],
            market_weights: vec![0.6, 0.4],
            risk_aversion: 2.5,
            tau: 0.05,
            view_matrix: vec![vec![1.0, -1.0]],
            view_returns: vec![0.03 + rate * 0.1],
            view_confidences: vec![0.65 + market.eq_vol * 0.1],
        });
        let kelly = kelly_fractional_allocation(&KellyAllocationSpec {
            expected_returns: vec![0.05 + rate, 0.07 + market.eq_vol],
            covariance: vec![vec![0.04, 0.01], vec![0.01, 0.09]],
            risk_free_rate: rate,
            max_kelly_fraction: 0.50,
            max_drawdown_limit: 0.20,
            drawdown_tail_prob: 0.10,
        });
        let dark_lit = optimal_dark_lit_execution(&DarkLitRoutingSpec {
            initial_inventory: 100.0,
            horizon: 1.0,
            num_steps: 4,
            volatility: market.eq_vol,
            lit_temporary_impact: 1e-3,
            lit_permanent_impact: 2e-4,
            dark_fill_intensity: 1.5 + rate * 2.0,
            risk_aversion: 0.25,
        });
        let asw_mf1f_ah_bess_ep_metric = asw.z_spread.val()
            + asw.par_asset_swap_spread.val()
            + mf.swaption_npv.val()
            + mf.cms_swaplet_rate.val()
            + ba_cva.capital_charge.val()
            + black_cox.black_cox_cds_spread.val()
            + ah_call.val()
            + bess.total_npv.val()
            + bl.weights.iter().map(|x| x.val()).sum::<f64>()
            + kelly.effective_kelly_fraction.val()
            + kelly.expected_log_growth_rate.val()
            + dark_lit.expected_total_cost.val()
            + fx_accumulator.val()
            + atlas.val()
            + take_or_pay.npv.val()
            + market.eq_spot * 1e-6;
        let mtm_foreign_curve =
            FlatForwardCurve::new(market.ref_date, rate * 0.85 + inflation * 0.2);
        let mtm_csa_curve = FlatForwardCurve::new(market.ref_date, rate * 0.90 + credit_bump * 0.3);
        let mtm_xccs = price_mtm_resetting_xccs(
            &MtmResettingXccs {
                for_notional: 100.0,
                spot_fx: market.eq_spot + (market.eq_spot - 100.0) * 0.001,
                payment_times: vec![0.5, 1.0, 1.5, 2.0],
                accrual_fractions: vec![0.5; 4],
                for_basis_spread: -0.0015 - credit_bump * 0.2,
                dom_spread: 0.0,
                receive_foreign: true,
            },
            &asw_discount_curve,
            &mtm_foreign_curve,
            &mtm_csa_curve,
        );
        let tenor_basis = price_tenor_basis_swap(
            &TenorBasisSwapSpec {
                notional: 100.0,
                short_leg_times: vec![0.5, 1.0],
                long_leg_times: vec![1.0],
                short_leg_basis_spread: 0.001 + credit_bump * 0.1,
                pay_short_leg: true,
            },
            &asw_discount_curve,
            &mtm_foreign_curve,
            &mtm_csa_curve,
        );
        let callable_oas = analyze_callable_bond_oas_ad(&CallableBondOasSpec {
            market_dirty_price: 100.0 - credit_bump * 50.0,
            face_amount: 100.0,
            coupon_rate: 0.04 + inflation * 0.2,
            payment_times: vec![1.0, 2.0, 3.0],
            call_price: Some(101.0),
            put_price: None,
            short_rate: rate,
            short_rate_vol: 0.012 + market.eq_vol * 0.02,
            tree_steps: 8,
            smoothing_eps: 1e-3,
        });
        let ctd_colva = compute_multicurrency_ctd_colva(&MultiCurrencyCsaSpec {
            eligible_currency_spreads: vec![
                0.008 + rate * 0.1,
                0.010 + credit_bump * 0.5,
                0.009 + inflation * 0.3,
            ],
            spread_vols: vec![0.006 + market.eq_vol * 0.01, 0.008, 0.007],
            cross_currency_corr: 0.25,
            collateral_balance_profile: vec![50.0, 40.0],
            payment_times: vec![0.5, 1.0],
        });
        let turlakov_wwr = compute_turlakov_wwr_cva_fva(&TurlakovWwrSpec {
            times: vec![0.5, 1.0],
            base_epe: vec![10.0, 14.0],
            stressed_epe: vec![25.0 + (100.0 - market.eq_spot).max(0.0), 32.0],
            base_mtm: vec![8.0, 10.0],
            stressed_mtm: vec![20.0, 24.0],
            sovereign_hazard_rate: 0.02 + credit_bump,
            counterparty_hazard_rate: 0.025 + credit_bump,
            crisis_prob_threshold: 0.08,
            coupling_lambda: 0.45,
            lgd: 0.60,
            base_funding_spread: 0.01,
            stressed_funding_spread: 0.025 + credit_bump,
            discount_rate: rate,
        });
        let zabr_q = evaluate_zabr_smile(
            &ZabrParams {
                alpha: 0.18 + market.eq_vol * 0.5,
                beta: 0.7,
                nu: 0.40,
                rho: -0.25,
                gamma: 0.85,
            },
            market.eq_spot,
            105.0,
            1.0,
        );
        let pdv_iv = pdv_implied_vol_expansion(
            &GuyonPdvParams {
                beta0: 0.15 + market.eq_vol * 0.5,
                beta1: -0.12,
                beta2: 0.25,
                theta1: 0.5,
                theta2: 0.5,
                r10: -0.05,
                r11: -0.02,
                r20: 0.04,
                r21: 0.04,
            },
            market.eq_spot,
            95.0,
            1.0,
        );
        let fx_kiko = price_fx_kiko_option(&FxKikoOptionSpec {
            spot: market.eq_spot,
            strike: 100.0,
            lower_barrier: 75.0,
            upper_barrier: 125.0,
            vol: market.eq_vol,
            expiry: 1.0,
            r_dom: rate,
            r_for: 0.01,
            is_call: true,
            lower_is_ko_upper_is_ki: true,
        });
        let fx_wb = price_fx_window_barrier_option(&FxWindowBarrierSpec {
            spot: market.eq_spot,
            strike: 100.0,
            barrier: 130.0,
            vol: market.eq_vol,
            expiry: 1.0,
            r_dom: rate,
            r_for: 0.01,
            window_start: 0.1,
            window_end: 0.8,
            is_up_and_out: true,
            is_call: true,
        });
        let everest_val = price_everest_option_mc_ad(
            &EverestOptionSpec {
                spots: vec![market.eq_spot, 102.0, 98.0],
                vols: vec![market.eq_vol, 0.22, 0.20],
                correlation: 0.4,
                rate,
                expiry: 1.0,
                strike: 0.85,
                notional: 10.0,
                tau_temp: 0.02,
            },
            16,
        );
        let capped_timer = price_capped_timer_option_quadrature(
            &FiniteCapTimerOptionSpec {
                spot: market.eq_spot,
                strike: 100.0,
                rate,
                div_yield: 0.01,
                variance_budget: 0.04,
                t_max: 0.8,
                is_call: true,
            },
            &market.heston_params,
        );
        let weather_opt = price_weather_hdd_cdd_option(&WeatherDerivativeSpec {
            kind: DegreeDayKind::Hdd,
            temperature_base: 18.0,
            initial_temperature: 12.0 + inflation * 50.0,
            mean_level: 13.0,
            seasonal_amplitude: 5.0,
            seasonal_phase: 0.2,
            mean_reversion: 0.25,
            daily_vol: 2.0,
            market_price_risk: 0.05,
            times: vec![1.0, 2.0, 3.0],
            strike: 14.0,
            notional: 5.0,
            is_call: true,
            cap: Some(60.0),
        });
        let clean_spread = price_clean_spark_dark_spread(&CleanSparkDarkSpreadSpec {
            power: 80.0 + inflation * 100.0,
            fuel: 3.0,
            carbon: 20.0,
            heat_rate: 7.0,
            emission_factor: 0.5,
            strike: 10.0,
            vol_power: 0.22 + market.eq_vol * 0.2,
            vol_fuel: 0.30,
            vol_carbon: 0.35,
            rho_power_fuel: 0.45,
            rho_power_carbon: 0.25,
            rho_fuel_carbon: 0.20,
            rate,
            expiry: 1.0,
            option_type: OptionType::Call,
        });
        let min_torsion_enb = effective_number_of_bets_minimum_torsion(
            &[0.6, 0.4],
            &[
                vec![0.04 + market.eq_vol * 0.05, 0.012],
                vec![0.012, 0.09 + credit_bump * 0.5],
            ],
        );
        let ep_post = entropy_pooling_posterior(&EntropyPoolingSpec {
            scenario_returns: vec![vec![0.08, 0.02], vec![-0.04, 0.06], vec![0.02, -0.03]],
            prior_probs: vec![1.0 / 3.0; 3],
            view_matrix: vec![vec![0.08, -0.04, 0.02]],
            view_targets: vec![0.03 + rate * 0.2],
            risk_aversion: 2.5,
        });
        let mtmxccs_colva_zabr_weather_enb_metric = mtm_xccs.npv
            + tenor_basis.npv
            + callable_oas.oas * 100.0
            + ctd_colva.total_ctd_colva
            + turlakov_wwr.wwr_cva
            + zabr_q.call_price
            + pdv_iv
            + fx_kiko
            + fx_wb
            + everest_val
            + capped_timer.npv
            + weather_opt.npv
            + clean_spread
            + min_torsion_enb.enb
            + ep_post.weights[0];
        // Institutional engines: evaluate each live path against the
        // current scenario market and aggregate into the workstation telemetry.
        let burnout_mbs = analyze_mbs_burnout_oas_ad(
            &MbsBurnoutOasSpec {
                market_price: 101.0 + market.eq_spot * 0.01,
                original_balance: 100.0,
                wac: 0.06,
                pass_through_rate: 0.055,
                term_months: 24,
                seasoning_months: 12,
                turnover_cpr: 0.06,
                max_refi_cpr: 0.30,
                refi_slope: 60.0,
                refi_incentive_threshold: 0.005,
                burnout_beta: 10.0 + market.eq_vol,
                primary_secondary_spread: 0.01,
            },
            &active_curves.curves[0],
        )
        .oas;
        let jy_zciis = price_zciis_capfloor_jarrow_yildirim(
            &ZciisCapFloorSpec {
                notional: 100.0,
                maturity_years: 5.0,
                strike_annual_rate: 0.02 + credit_bump,
                target_month: None,
                is_cap: true,
            },
            &active_curves.curves[0],
            &inflation_curve.curve,
            &JarrowYildirimParams {
                a_nom: 0.05,
                sigma_nom: 0.008,
                a_real: 0.04,
                sigma_real: 0.006,
                sigma_cpi: 0.012 + market.eq_vol * 0.01,
                rho_nom_real: 0.3,
                rho_nom_cpi: 0.2,
                rho_real_cpi: -0.1,
            },
        )
        .npv;
        let p19_credit = SurvivalProbabilityCurve::new(
            market.ref_date,
            vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            vec![0.02 + credit_bump; 6],
        );
        let cmcds_price = price_cmcds_market_model(
            &CmCdsMarketModelSpec {
                notional: 100.0,
                grid_times: vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
                start_idx: 0,
                end_idx: 3,
                cm_tenor_periods: 2,
                participation_rate: 0.95,
                lgd: 0.6,
                forward_cds_vols: vec![0.30 + market.eq_vol * 0.1; 6],
                forward_cds_corr: 0.8,
            },
            &active_curves.curves[0],
            &p19_credit,
        )
        .seller_npv;
        let dynamic_simm = compute_dynamic_simm_mva_and_spike(&DynamicSimmMvaSpec {
            times: vec![0.5, 1.0, 1.5],
            bucket_sensitivities_t0: vec![100.0 + summary.total_eq_delta.abs(), 70.0],
            bucket_decay_rates: vec![0.25, 0.30],
            risk_weights: vec![0.5, 0.6],
            concentration_thresholds: vec![80.0, 80.0],
            inter_bucket_corr: 0.35,
            scheduled_cashflows: vec![12.0, 15.0, 18.0],
            mpor_years: 10.0 / 252.0,
            margin_funding_spread: 0.015 + credit_bump,
            hazard_rate: 0.02 + credit_bump,
            lgd: 0.6,
            discount_rate: rate,
        })
        .total_aps_cva;
        let jlt_credit = evaluate_jlt_rating_migration_credit(&JltRatingMigrationSpec {
            generator_matrix: vec![
                vec![-0.06, 0.045, 0.01, 0.005],
                vec![0.02, -0.09, 0.055, 0.015],
                vec![0.005, 0.025, -0.11, 0.08],
                vec![0.0, 0.0, 0.0, 0.0],
            ],
            risk_premium_multipliers: vec![1.2 + credit_bump, 1.4, 1.6, 1.0],
            initial_rating_index: 0,
            horizon_years: 3.0,
            payment_times: vec![1.0, 2.0, 3.0],
            base_coupon_rate: 0.04,
            downgrade_step_up_spreads: vec![0.0, 0.005, 0.015, 0.0],
            recovery_rate: 0.4,
            risk_free_rate: rate,
        })
        .step_up_bond_price;
        let quintic_ou = evaluate_quintic_ou_spx_vix(
            &QuinticOuParams {
                xi0: 0.04 + market.eq_vol * 0.01,
                kappa: 2.5,
                nu: 0.8,
                rho: -0.7,
                alpha0: 1.0,
                alpha1: 0.30,
                alpha3: 0.10,
                alpha5: 0.02,
            },
            0.5,
            1.0 / 12.0,
            20.0,
            (-rate * 0.5).exp(),
        )
        .vix_call_price;
        let free_boundary_sabr = evaluate_free_boundary_sabr(
            &FreeBoundarySabrParams {
                forward: -0.003 + market.eq_spot * 1e-5,
                expiry: 1.0,
                alpha: 0.008 + market.eq_vol * 0.001,
                beta: 0.25,
                rho: -0.20,
                nu: 0.40,
            },
            -0.001,
            (-rate).exp(),
        )
        .call_price;
        let afv_cb = price_convertible_bond_afv_pde(
            &AfvConvertibleBondSpec {
                spot: market.eq_spot,
                conversion_ratio: 1.0,
                face_value: 100.0,
                coupon_rate: 0.03,
                maturity: 1.5,
                rate,
                div_yield: 0.01,
                vol: market.eq_vol,
                base_hazard_rate: 0.02 + credit_bump,
                hazard_equity_elasticity: 1.2,
                equity_loss_on_default_eta: 0.5,
                bond_recovery_rate: 0.4,
                call_price: Some(115.0),
                soft_call_trigger_spot: Some(130.0),
                put_price: Some(95.0),
            },
            15,
            8,
        )
        .total_price;
        let gamma_variance_option =
            price_gamma_swap_and_variance_option(&GammaSwapAndVarOptionSpec {
                spot: market.eq_spot,
                rate,
                div_yield: 0.01,
                expiry: 1.0,
                cut_strike: 100.0,
                variance_strike: 0.04,
                quotes: vec![
                    ql_exotics::VarianceSwapStrikeQuote {
                        strike: 85.0,
                        implied_vol: 0.24,
                    },
                    ql_exotics::VarianceSwapStrikeQuote {
                        strike: 100.0,
                        implied_vol: 0.20,
                    },
                    ql_exotics::VarianceSwapStrikeQuote {
                        strike: 115.0,
                        implied_vol: 0.18,
                    },
                ],
                heston: HestonParams {
                    v0: market.heston_params.v0,
                    kappa: 2.0,
                    theta: 0.04,
                    sigma_v: 0.35,
                    rho: -0.7,
                },
                is_variance_call: true,
            })
            .variance_option_price;
        let clewlow_strickland_swaption =
            price_clewlow_strickland_strip_swaption(&ClewlowStricklandSwaptionSpec {
                option_expiry: 0.5,
                delivery_times: vec![0.75, 1.0, 1.25],
                forward_prices: vec![75.0 + market.eq_spot * 0.01, 76.0, 74.0],
                delivery_weights: vec![1.0 / 3.0; 3],
                strike: 74.5,
                rate,
                sigma_short: 0.32 + market.eq_vol * 0.1,
                alpha_short: 1.1,
                sigma_long: 0.15,
                rho_factors: 0.2,
                seasonal_vol_amp: 0.05,
                is_payer_call: true,
            })
            .npv;
        let market_making_pnl = solve_avellaneda_stoikov_market_making(&AvellanedaStoikovMmSpec {
            mid_price: market.eq_spot,
            initial_inventory: 3.0 + credit_bump * 100.0,
            horizon: 1.0,
            num_steps: 6,
            volatility: market.eq_vol,
            risk_aversion: 0.5,
            order_book_kappa: 1.5,
            base_arrival_intensity: 10.0,
            alpha_drift: 0.01,
        })
        .expected_spread_capture_pnl;
        let mean_cdar = optimize_mean_cdar_portfolio(&MeanCdarPortfolioSpec {
            path_asset_returns: vec![
                vec![0.03, 0.01],
                vec![-0.06, -0.01],
                vec![-0.04, -0.005],
                vec![0.04, 0.012],
            ],
            expected_returns: vec![0.09 + market.eq_vol * 0.01, 0.04],
            cdar_aversion: 4.0,
            confidence: 0.80,
            smoothing_eps: 1e-3,
        })
        .cdar;
        let schur_hrp_variance = schur_complementary_hrp(&SchurHrpSpec {
            covariance: vec![
                vec![0.04 + market.eq_vol * 0.01, 0.012],
                vec![0.012, 0.09 + credit_bump],
            ],
            gamma: 0.6,
        })
        .portfolio_variance;
        let oas_shrinkage = oas_and_nonlinear_shrinkage_covariance(&[
            vec![0.02 + market.eq_vol * 0.001, -0.01],
            vec![-0.015, 0.025 + credit_bump * 0.1],
            vec![0.01, 0.005],
            vec![-0.005, -0.01],
        ])
        .oas_shrinkage_intensity;
        let burnout_cmcds_quintic_afv_cs_schur_metric = burnout_mbs * 100.0
            + jy_zciis
            + cmcds_price
            + dynamic_simm
            + jlt_credit
            + quintic_ou
            + free_boundary_sabr * 100.0
            + afv_cb
            + gamma_variance_option
            + clewlow_strickland_swaption
            + market_making_pnl
            + mean_cdar
            + schur_hrp_variance
            + oas_shrinkage;
        let krd_lpi_coco_bergomi2f_cgmy_gueant_meucci_metric =
            Self::krd_lpi_coco_bergomi2f_cgmy_gueant_meucci_live_metric(&market, credit_bump);
        let blotter_rows = vec![
            ("IRS 5Y PayFix".to_string(), irs_npv, "IFT".to_string()),
            ("Heston Call 1Y".to_string(), heston_npv, "COS".to_string()),
            (
                "RoughHest H=.1".to_string(),
                rough_npv,
                "Lift 8-Fac".to_string(),
            ),
            ("Autocall Note".to_string(), script_npv, "AAD".to_string()),
            ("CDS 5Y BuyProt".to_string(), cds_npv, "IFT".to_string()),
            (
                "ZCIIS 5Y CPI".to_string(),
                zciis_npv,
                "Seasonal".to_string(),
            ),
            (
                "FX 25D VV Call".to_string(),
                fx.price_vanna_volga(fx.k3, true).val(),
                "Dual3".to_string(),
            ),
            (
                "EXOT-BAR-DN-OUT-1Y".to_string(),
                barrier_npv,
                "Dual5 BGK".to_string(),
            ),
            (
                "CMDTY-WTI-SS2F-1Y".to_string(),
                commodity_option + crack,
                "SS2F/Kirk".to_string(),
            ),
            ("G2++ Swaption".to_string(), g2_npv, "G2 Quad".to_string()),
            ("LEVY-VG-COS-1Y".to_string(), levy_npv, "COS VG".to_string()),
            (
                "CONV-TF-BOND-3Y".to_string(),
                conv_npv.val(),
                "TF + ASB".to_string(),
            ),
            (
                "SOFR RFR SABR 1Y".to_string(),
                rfr_npv,
                "Willems".to_string(),
            ),
            (
                "EURUSD XCCS 5Y".to_string(),
                xccs_npv,
                "IFT Basis".to_string(),
            ),
            ("Portfolio ES 97.5%".to_string(), es, "Acerbi".to_string()),
            (
                "Bermudan HW 3Y".to_string(),
                bermudan_value,
                "Tree IFT".to_string(),
            ),
            (
                "SA-CCR EAD".to_string(),
                sa_report.ead,
                "BCBS279".to_string(),
            ),
            (
                "Commodity Swing".to_string(),
                swing_value,
                "OU DP".to_string(),
            ),
            ("Box Markowitz".to_string(), qp_value, "KKT IFT".to_string()),
            (
                "Gas Storage DP".to_string(),
                storage_value,
                "OU DP".to_string(),
            ),
            (
                "CONV-5Y-SHOUT".to_string(),
                self.dag
                    .cached_trade_valuation(CONVERTIBLE_TRADE_ID)
                    .expect("live convertible")
                    .npv,
                "Dual<2> + curve IFT".to_string(),
            ),
        ];
        // Cache presentation-independent tab metrics in the frame snapshot.
        // Rendering must not rerun pricing or portfolio optimization engines.
        let american_hybrid_metric =
            BaroneAdesiWhaleyEngine::price(100.0, 100.0, 0.03, 0.01, 0.2, 1.0, true);
        let bl_risk_parity_weights =
            equal_risk_contribution_weights(&[vec![0.04, 0.01], vec![0.01, 0.09]]);
        let bl_risk_parity_metric =
            bl_risk_parity_weights.iter().sum::<f64>() / bl_risk_parity_weights.len().max(1) as f64;
        let eval = |f: fn(&MarketSnapshot, f64) -> f64| f(&market, credit_bump);
        let frame = WorkstationFrameData {
            tick: self.tick,
            scenario: self.scenario,
            chart_mode: self.chart_mode,
            market: market.clone(),
            eval_micros: elapsed,
            dag_recomputed_trades: summary.last_trade_recomputes,
            dag_total_trades: self.trades.len(),
            dag_curves_rebuilt: summary.last_curve_recomputes > 0,
            total_npv: adjusted_total_npv,
            intraday_pnl: adjusted_total_npv - prev,
            eq_delta: summary.total_eq_delta,
            eq_vega,
            fx_spot_delta: fx_delta,
            inflation_par_delta_sum: inflation,
            cva,
            dva,
            fva,
            mva,
            simm_initial_margin: simm,
            ir_dv01_buckets: ir_buckets,
            credit_cs01_buckets: credit_buckets,
            jump_to_default: jtd,
            american_hybrid_metric,
            bl_risk_parity_metric,
            bermudan_sabr_metric: bermudan_value + sabr_metric,
            sacc_swing_qp_metric: sa_report.ead + swing_value + qp_value,
            slv_rough_worst_of_metric: rough_metric,
            frtb_cvar_execution_metric: execution_metric,
            vix_parisian_robust_metric,
            double_heston_tarf_coco_hrp_metric,
            jy_tba_bergomi_nco_metric,
            cheyette_cmo_qrh_evar_metric,
            asw_mf1f_ah_bess_ep_metric,
            mtmxccs_colva_zabr_weather_enb_metric,
            burnout_cmcds_quintic_afv_cs_schur_metric,
            sinhou_mb_rbergomi_choi_afs_expectile_metric,
            monotone_convex_clark_saccr_rvol_cartea_paleologo_metric: eval(monotone_convex_clark_saccr_rvol_cartea_live_metric),
            krd_lpi_coco_bergomi2f_cgmy_gueant_meucci_metric,
            rkhs_fmm_vv_lsv_jlt_ctd_qrh_parisian_aid_propagator_nco_dml_metric:
                eval(Self::rkhs_fmm_vv_lsv_jlt_ctd_qrh_parisian_aid_nco_live_metric_from_market),
            mbs_rmv_mo_sig_garch_rie_gp_ierp_metric: eval(Self::mbs_io_po_rmv_mo_xva_dilution_sig_garch_pot_live_metric_from_market),
            kalman_vecm_hj_ifrs9_cpt_hasbrouck_fv_lando_lppl_cbarb_causal_malliavin_metric:
                eval(Self::kalman_rts_vecm_hj_sdf_ifrs9_cpt_hasbrouck_live_metric_from_market),
            mf_rates_wildcard_ctd_pivot_tarf_bergomi_metric: eval(Self::mf_rates_wildcard_ctd_pivot_tarf_bergomi_live_metric_from_market),
            cochrane_ftpl_g2_twist_essvi_offshore_cb_metric: eval(Self::cochrane_ftpl_g2_twist_essvi_offshore_cb_live_metric_from_market),
            veronesi_conv_lando_gen_gatheral_corridor_metric: eval(Self::veronesi_conv_lando_gen_gatheral_corridor_live_metric_from_market_with_bump),
            romer_taylor_damodaran_crp_christoffersen_var_metric: eval(Self::romer_taylor_damodaran_crp_christoffersen_var_live_metric_from_market_with_bump),
            fabozzi_krd_cmo_pac_asquith_cb_asc470_colva_metric: eval(Self::fabozzi_krd_cmo_pac_asquith_cb_asc470_colva_live_metric_from_market),
            cheyette_caplet_adb_ndirs_zabr_qrh_cmcds_adi_metric: eval(Self::cheyette_caplet_adb_ndirs_zabr_qrh_cmcds_adi_live_metric_from_market),
            rebonato_cms_leland_toft_ascot_pool_roll_rie_metric: eval(Self::rebonato_cms_leland_toft_ascot_pool_roll_rie_live_metric_from_market),
            tuckman_repo_bk_fva_decs_io_po_kyle_pin_gjr_lppl_metric: eval(Self::tuckman_repo_bk_fva_decs_io_po_kyle_pin_gjr_lppl_live_metric_from_market),
            hagan_west_ctd_switch_afv_cb_kth_default_sa_cva_metric: eval(Self::hagan_west_ctd_switch_afv_cb_kth_default_sa_cva_live_metric_from_market),
            brigo_csa_ctd_callable_oas_jlt_corridor_lsm_metric: eval(Self::brigo_csa_ctd_callable_oas_jlt_corridor_lsm_live_metric_from_market),
            brigo_nss_krd_tips_floor_rmv_triangle_sticky_lv_metric: eval(Self::brigo_nss_krd_tips_floor_rmv_triangle_sticky_lv_live_metric_from_market),
            hagan_west_tension_pac_cmo_fama_mac_beth_asvi_bgk_metric: eval(Self::hagan_west_tension_pac_cmo_fama_mac_beth_asvi_bgk_live_metric_from_market),
            brigo_xccy_mtm_spec_pool_marshall_olkin_vix_vvix_metric: eval(Self::brigo_xccy_mtm_spec_pool_marshall_olkin_vix_vvix_live_metric_from_market),
            brigo_ois_fallback_collared_frn_cds_fep_spark_prdc_metric: eval(Self::brigo_ois_fallback_collared_frn_cds_fep_spark_prdc_live_metric_from_market),
            andersen_cms_special_repo_cds_upfront_ssr_kva_crack_metric: eval(Self::andersen_cms_special_repo_cds_upfront_ssr_kva_crack_live_metric_from_market),
            darbyshire_step_ois_cb_soft_call_cdx_skew_malz_fly_metric: eval(Self::darbyshire_step_ois_cb_soft_call_cdx_skew_malz_fly_live_metric_from_market),
            henrard_tenor_basis_msr_recapture_cdo_base_corr_kiko_metric:
                eval(Self::henrard_tenor_basis_msr_recapture_cdo_base_corr_kiko_live_metric_from_market),
            brigo_diff_swap_callable_muni_bkm_skew_break_cva_metric:
                eval(Self::brigo_diff_swap_callable_muni_bkm_skew_break_cva_live_metric_from_market),
            andersen_sofr_fut_hayre_mbs_pedersen_cdx_dupire_lv_metric:
                eval(Self::andersen_sofr_fut_hayre_mbs_pedersen_cdx_dupire_lv_live_metric_from_market),
            litterman_scheinkman_pca_fly_tf_split_cb_double_t_cdo_lee_wings_metric:
                eval(Self::litterman_scheinkman_pca_fly_tf_split_cb_double_t_cdo_lee_wings_live_metric_from_market),
            piterbarg_collateral_opt_tuckman_rolldown_merton_kmv_bartlett_sabr_metric:
                eval(Self::piterbarg_collateral_opt_tuckman_rolldown_merton_kmv_bartlett_sabr_live_metric_from_market),
            gsw_svensson_curve_fabozzi_mbs_esf_vasicek_gordy_irb_carr_wu_vol_metric:
                eval(Self::gsw_svensson_curve_fabozzi_mbs_esf_vasicek_gordy_irb_carr_wu_vol_live_metric_from_market),
            kim_wright_shadow_brennan_schwartz_cb_duffie_singleton_rmv_fukasawa_gamma_metric:
                eval(Self::kim_wright_shadow_brennan_schwartz_cb_duffie_singleton_rmv_fukasawa_gamma_live_metric_from_market),
            jps_unspanned_macro_kalotay_refunding_hull_white_ntd_derman_sticky_metric:
                eval(Self::jps_unspanned_macro_kalotay_refunding_hull_white_ntd_derman_sticky_live_metric_from_market),
            lyashenko_fmm_caplet_tuckman_cpi_seasonality_brigo_alfonsi_cir_fouque_sv_metric:
                eval(Self::lyashenko_fmm_caplet_tuckman_cpi_seasonality_brigo_alfonsi_cir_fouque_sv_live_metric_from_market),
            jsz_canonical_gdtsm_tsiveriotis_fernandes_cb_laurent_gregory_cdo_broadie_jain_varswap_metric:
                eval(Self::jsz_canonical_gdtsm_tsiveriotis_fernandes_cb_laurent_gregory_cdo_broadie_jain_varswap_live_metric_from_market),
            bianchetti_two_curve_quanto_bdt_callable_bond_schonbucher_cds_swaption_bates_svj_metric:
                eval(Self::bianchetti_two_curve_quanto_bdt_callable_bond_schonbucher_cds_swaption_bates_svj_live_metric_from_market),
            andersen_piterbarg_cms_spread_fabozzi_z_bond_cmo_duffie_garleanu_affine_cdo_carr_lee_metric:
                eval(Self::andersen_piterbarg_cms_spread_fabozzi_z_bond_cmo_duffie_garleanu_affine_cdo_carr_lee_live_metric_from_market),
            piterbarg_ctd_collateral_tuckman_make_whole_bond_brigo_morini_cmcds_hagan_shifted_sabr_metric:
                eval(Self::piterbarg_ctd_collateral_tuckman_make_whole_bond_brigo_morini_cmcds_hagan_shifted_sabr_live_metric_from_market),
            mercurio_fva_multi_curve_swap_ingersoll_contingent_call_cb_hull_white_implied_copula_cdo_gatheral_jacquier_svi_jw_metric:
                eval(Self::mercurio_fva_multi_curve_swap_ingersoll_contingent_call_cb_hull_white_implied_copula_cdo_gatheral_jacquier_svi_jw_live_metric_from_market),
            ametrano_bianchetti_tenor_basis_fabozzi_hayre_io_po_strip_hull_brigo_wwr_cds_bossens_vanna_volga_barrier_metric:
                eval(Self::ametrano_bianchetti_tenor_basis_fabozzi_hayre_io_po_strip_hull_brigo_wwr_cds_bossens_vanna_volga_barrier_live_metric_from_market),
            smith_wilson_ufr_kalotay_williams_fabozzi_callable_schonbucher_clayton_cdo_buehler_variance_curve_metric:
                eval(Self::smith_wilson_ufr_kalotay_williams_fabozzi_callable_schonbucher_clayton_cdo_buehler_variance_curve_live_metric_from_market),
            mcculloch_tax_curve_andersen_buffum_cb_okane_recovery_lock_cds_derman_kani_implied_tree_metric:
                eval(Self::mcculloch_tax_curve_andersen_buffum_cb_okane_recovery_lock_cds_derman_kani_implied_tree_live_metric_from_market),
            hagan_west_monotone_convex_fabozzi_effective_duration_oas_frye_altman_downturn_lgd_gatheral_jacquier_svi_arbitrage_metric:
                eval(Self::hagan_west_monotone_convex_fabozzi_effective_duration_oas_frye_altman_downturn_lgd_gatheral_jacquier_svi_arbitrage_live_metric_from_market),
            mercurio_russo_ibor_ois_basis_jarrow_yildirim_yoy_inflation_duffie_lando_hybrid_cds_bayer_friz_gatheral_rough_skew_metric:
                eval(Self::mercurio_russo_ibor_ois_basis_jarrow_yildirim_yoy_inflation_duffie_lando_hybrid_cds_bayer_friz_gatheral_rough_skew_live_metric_from_market),
            filipovic_larsson_trolle_linear_rational_duffie_krishnamurthy_special_repo_duffie_saita_wang_stochastic_default_carr_madan_neuberger_log_contract_metric:
                eval(Self::filipovic_larsson_trolle_linear_rational_duffie_krishnamurthy_special_repo_duffie_saita_wang_stochastic_default_carr_madan_neuberger_log_contract_live_metric_from_market),
            lyashenko_mercurio_rfr_in_arrears_pennacchi_sundaresan_coco_at1_pedersen_brigo_cds_index_fep_broadie_jain_sepp_svj_volswap_metric:
                eval(Self::lyashenko_mercurio_rfr_in_arrears_pennacchi_sundaresan_coco_at1_pedersen_brigo_cds_index_fep_broadie_jain_sepp_svj_volswap_live_metric_from_market),
            cieslak_povala_trend_inflation_cycle_gabaix_krishnamurthy_vigneron_mbs_oas_errais_giesecke_goldberg_hawkes_credit_martin_bondarenko_svix_lower_bound_metric:
                eval(Self::cieslak_povala_trend_inflation_cycle_gabaix_krishnamurthy_vigneron_mbs_oas_errais_giesecke_goldberg_hawkes_credit_martin_bondarenko_svix_lower_bound_live_metric_from_market),
            bianchetti_mercurio_multi_curve_fra_quanto_acharya_amihud_bharath_liquidity_stress_brigo_alfonsi_correlated_cir_cds_fukasawa_asymptotic_skew_varswap_metric:
                eval(Self::bianchetti_mercurio_multi_curve_fra_quanto_acharya_amihud_bharath_liquidity_stress_brigo_alfonsi_correlated_cir_cds_fukasawa_asymptotic_skew_varswap_live_metric_from_market),
            hanson_stein_greenwood_vayanos_duration_supply_fleckenstein_longstaff_lustig_tips_puzzle_collin_dufresne_goldstein_yang_super_senior_cdo_todorov_option_spot_volatility_metric:
                eval(Self::hanson_stein_greenwood_vayanos_duration_supply_fleckenstein_longstaff_lustig_tips_puzzle_collin_dufresne_goldstein_yang_super_senior_cdo_todorov_option_spot_volatility_live_metric_from_market),
            klingler_syrstad_sofr_repo_spike_longstaff_mithal_neis_cds_bond_basis_pan_singleton_sovereign_cds_medvedev_scaillet_short_maturity_smile_metric:
                eval(Self::klingler_syrstad_sofr_repo_spike_longstaff_mithal_neis_cds_bond_basis_pan_singleton_sovereign_cds_medvedev_scaillet_short_maturity_smile_live_metric_from_market),
            bauer_rudebusch_qe_signaling_boyarchenko_fuster_lucca_mbs_oas_azizpour_giesecke_schwenkler_default_clustering_bollerslev_todorov_jump_fear_metric:
                eval(Self::bauer_rudebusch_qe_signaling_boyarchenko_fuster_lucca_mbs_oas_azizpour_giesecke_schwenkler_default_clustering_bollerslev_todorov_jump_fear_live_metric_from_market),
            gurkaynak_sack_swanson_fomc_path_bao_pan_wang_bond_illiquidity_collin_dufresne_goldstein_martin_credit_determinants_andersen_fusari_todorov_left_tail_metric:
                eval(Self::gurkaynak_sack_swanson_fomc_path_bao_pan_wang_bond_illiquidity_collin_dufresne_goldstein_martin_credit_determinants_andersen_fusari_todorov_left_tail_live_metric_from_market),
            nakamura_steinsson_fomc_info_dick_nielsen_feldhutter_lando_illiquidity_berndt_duffie_credit_premia_christoffersen_heston_jacobs_variance_kernel_metric:
                eval(Self::nakamura_steinsson_fomc_info_dick_nielsen_feldhutter_lando_illiquidity_berndt_duffie_credit_premia_christoffersen_heston_jacobs_variance_kernel_live_metric_from_market),
            wright_inflation_uncertainty_damico_fan_kitsul_tips_liquidity_culp_nozawa_veronesi_pseudo_firm_bollerslev_todorov_xu_tail_predictability_metric:
                eval(Self::wright_inflation_uncertainty_damico_fan_kitsul_tips_liquidity_culp_nozawa_veronesi_pseudo_firm_bollerslev_todorov_xu_tail_predictability_live_metric_from_market),
            duffie_singleton_swap_spread_chen_lesmond_wei_lot_illiquidity_giesecke_longstaff_schaefer_strebulaev_default_regime_drechsler_yaron_uncertainty_jump_vrp_metric:
                eval(Self::duffie_singleton_swap_spread_chen_lesmond_wei_lot_illiquidity_giesecke_longstaff_schaefer_strebulaev_default_regime_drechsler_yaron_uncertainty_jump_vrp_live_metric_from_market),
            bikbov_chernov_macro_yield_krishnamurthy_vissing_jorgensen_treasury_convenience_bhamra_kuehn_strebulaev_credit_equity_pan_implicit_jump_fear_vrp_metric:
                eval(Self::bikbov_chernov_macro_yield_krishnamurthy_vissing_jorgensen_treasury_convenience_bhamra_kuehn_strebulaev_credit_equity_pan_implicit_jump_fear_vrp_live_metric_from_market),
            ang_piazzesi_macro_var_he_kelly_manela_intermediary_bond_hackbarth_miao_morellec_regime_credit_bates_two_factor_crash_skew_metric:
                eval(Self::ang_piazzesi_macro_var_he_kelly_manela_intermediary_bond_hackbarth_miao_morellec_regime_credit_bates_two_factor_crash_skew_live_metric_from_market),
            ludvigson_ng_macro_pca_bond_gurkaynak_sack_wright_tips_breakeven_eom_helwege_huang_structural_spread_bakshi_cao_chen_svj_rate_smile_metric:
                eval(Self::ludvigson_ng_macro_pca_bond_gurkaynak_sack_wright_tips_breakeven_eom_helwege_huang_structural_spread_bakshi_cao_chen_svj_rate_smile_live_metric_from_market),
            dai_singleton_yang_regime_term_structure_bongaerts_de_jong_driessen_bond_liquidity_chen_collin_dufresne_goldstein_habit_credit_neuberger_realized_skewness_swap_metric: eval(Self::dai_singleton_yang_regime_term_structure_bongaerts_de_jong_driessen_bond_liquidity_chen_collin_dufresne_goldstein_habit_credit_neuberger_realized_skewness_swap_live_metric_from_market),
            froot_survey_expectations_hypothesis_deng_quigley_van_order_mbs_hazard_ericsson_jacobs_oviedo_cds_determinants_bondarenko_price_weighted_variance_metric: eval(Self::froot_survey_expectations_hypothesis_deng_quigley_van_order_mbs_hazard_ericsson_jacobs_oviedo_cds_determinants_bondarenko_price_weighted_variance_live_metric_from_market),
            balduzzi_das_foresi_sundaram_central_tendency_campbell_cocco_mortgage_choice_cremers_driessen_maenhout_option_credit_ait_sahalia_karaman_mancini_varswap_term_metric: eval(Self::balduzzi_das_foresi_sundaram_central_tendency_campbell_cocco_mortgage_choice_cremers_driessen_maenhout_option_credit_ait_sahalia_karaman_mancini_varswap_term_live_metric_from_market),
            bekaert_cho_moreno_new_keynesian_yield_stanton_heterogeneous_mbs_burnout_friewald_jankowitsch_subrahmanyam_bond_illiquidity_santa_clara_yan_jump_intensity_rp_metric: eval(Self::bekaert_cho_moreno_new_keynesian_yield_stanton_heterogeneous_mbs_burnout_friewald_jankowitsch_subrahmanyam_bond_illiquidity_santa_clara_yan_jump_intensity_rp_live_metric_from_market),
            duffee_hidden_factor_term_premium_longstaff_callable_treasury_puzzle_coval_jurek_stafford_catastrophe_tranche_dew_becker_giglio_forward_variance_claim_metric: eval(Self::duffee_hidden_factor_term_premium_longstaff_callable_treasury_puzzle_coval_jurek_stafford_catastrophe_tranche_dew_becker_giglio_forward_variance_claim_live_metric_from_market),
            ahn_dittmar_gallant_quadratic_term_structure_dunn_mcconnell_gnma_mbs_prepayment_feldhutter_schaefer_credit_spread_myth_carr_wu_short_maturity_smile_tail_metric: eval(Self::ahn_dittmar_gallant_quadratic_term_structure_dunn_mcconnell_gnma_mbs_prepayment_feldhutter_schaefer_credit_spread_myth_carr_wu_short_maturity_smile_tail_live_metric_from_market),
            bauer_hamilton_robust_bond_premia_lou_yan_zhang_treasury_auction_concession_giesecke_incomplete_info_cdo_todorov_jump_variance_risk_premium_metric: eval(Self::bauer_hamilton_robust_bond_premia_lou_yan_zhang_treasury_auction_concession_giesecke_incomplete_info_cdo_todorov_jump_variance_risk_premium_live_metric_from_market),
            crump_eusepi_moench_survey_term_structure_chernov_dunn_longstaff_macro_prepayment_mbs_benzoni_collin_dufresne_goldstein_helwege_fragile_beliefs_buraschi_jackwerth_option_smile_spanning_metric: eval(Self::crump_eusepi_moench_survey_term_structure_chernov_dunn_longstaff_macro_prepayment_mbs_benzoni_collin_dufresne_goldstein_helwege_fragile_beliefs_buraschi_jackwerth_option_smile_spanning_live_metric_from_market),
            abrahams_adrian_crump_moench_yu_real_nominal_yield_stein_backdoor_equity_convertible_mortensen_correlated_affine_cdo_feunou_jahan_parvar_okou_downside_vrp_metric: eval(Self::abrahams_adrian_crump_moench_yu_real_nominal_yield_stein_backdoor_equity_convertible_mortensen_correlated_affine_cdo_feunou_jahan_parvar_okou_downside_vrp_live_metric_from_market),
            bansal_shaliastovich_bond_uncertainty_kang_pflueger_corporate_inflation_oehmke_zawadowski_cds_anatomy_garleanu_pedersen_poteshman_demand_option_metric: eval(Self::bansal_shaliastovich_bond_uncertainty_kang_pflueger_corporate_inflation_oehmke_zawadowski_cds_anatomy_garleanu_pedersen_poteshman_demand_option_live_metric_from_market),
            boenkost_schmidt_xccy_basis_ammann_kind_wilde_convertible_andersen_sidenius_basu_recursive_cdo_bekaert_hoerova_vix_variance_premium_metric: eval(Self::boenkost_schmidt_xccy_basis_ammann_kind_wilde_convertible_andersen_sidenius_basu_recursive_cdo_bekaert_hoerova_vix_variance_premium_live_metric_from_market),
            fontaine_garcia_bond_liquidity_kitsul_wright_inflation_density_hull_predescu_white_cds_rating_basis_cont_da_fonseca_implied_surface_metric: eval(Self::fontaine_garcia_bond_liquidity_kitsul_wright_inflation_density_hull_predescu_white_cds_rating_basis_cont_da_fonseca_implied_surface_live_metric_from_market),
            hu_pan_wang_treasury_noise_he_milbradt_endogenous_bond_liquidity_cousin_laurent_local_intensity_cdo_gatheral_jaisson_rosenbaum_rough_vol_metric: eval(Self::hu_pan_wang_treasury_noise_he_milbradt_endogenous_bond_liquidity_cousin_laurent_local_intensity_cdo_gatheral_jaisson_rosenbaum_rough_vol_live_metric_from_market),
            hordahl_tristani_vestin_macro_yield_schwartz_torous_proportional_hazards_mbs_duffie_pedersen_singleton_sovereign_spread_dumas_fleming_whaley_implied_vol_function_metric: eval(Self::hordahl_tristani_vestin_macro_yield_schwartz_torous_proportional_hazards_mbs_duffie_pedersen_singleton_sovereign_spread_dumas_fleming_whaley_implied_vol_function_live_metric_from_market),
            filipovic_trolle_interbank_risk_korkeamaki_moore_convertible_call_kalemanova_schmid_werner_nig_cdo_egloff_leippold_wu_varswap_term_metric: eval(Self::filipovic_trolle_interbank_risk_korkeamaki_moore_convertible_call_kalemanova_schmid_werner_nig_cdo_egloff_leippold_wu_varswap_term_live_metric_from_market),
            diebold_rudebusch_aruoba_macro_yield_kau_keenan_muller_epperson_mortgage_augustin_sovereign_cds_slope_foresi_wu_crashophobia_smirk_metric: eval(Self::diebold_rudebusch_aruoba_macro_yield_kau_keenan_muller_epperson_mortgage_augustin_sovereign_cds_slope_foresi_wu_crashophobia_smirk_live_metric_from_market),
            schrimpf_sushko_rfr_credit_spread_acharya_carpenter_hostile_call_bond_burtschell_gregory_laurent_random_recovery_cdo_filipovic_gourier_mancini_quadratic_varswap_metric: eval(Self::schrimpf_sushko_rfr_credit_spread_acharya_carpenter_hostile_call_bond_burtschell_gregory_laurent_random_recovery_cdo_filipovic_gourier_mancini_quadratic_varswap_live_metric_from_market),
            joslin_le_singleton_macro_canonical_yield_downing_stanton_wallace_two_factor_mbs_junge_trolle_cds_liquidity_beta_carr_wu_near_term_implied_vol_metric: eval(Self::joslin_le_singleton_macro_canonical_yield_downing_stanton_wallace_two_factor_mbs_junge_trolle_cds_liquidity_beta_carr_wu_near_term_implied_vol_live_metric_from_market),
            corradin_maddaloni_special_repo_scarcity_brennan_kraus_volatility_signaling_convertible_cousin_jeanblanc_laurent_markovian_contagion_cdo_kallsen_muhle_karbe_voss_affine_variance_option_metric: eval(Self::corradin_maddaloni_special_repo_scarcity_brennan_kraus_volatility_signaling_convertible_cousin_jeanblanc_laurent_markovian_contagion_cdo_kallsen_muhle_karbe_voss_affine_variance_option_live_metric_from_market),
            rudebusch_wu_macro_taylor_yield_curve_duarte_mortgage_convexity_hedging_vol_berndt_douglas_duffie_ferguson_cds_risk_premium_alos_leon_vives_short_time_mallavin_skew_metric: eval(Self::rudebusch_wu_macro_taylor_yield_curve_duarte_mortgage_convexity_hedging_vol_berndt_douglas_duffie_ferguson_cds_risk_premium_alos_leon_vives_short_time_mallavin_skew_live_metric_from_market),
            eisenschmidt_tapking_interbank_liquidity_basis_king_mauer_callable_bond_refunding_efficiency_duffie_eckner_horel_saita_frailty_correlated_default_cont_kokholm_spot_variance_levy_varswap_metric: eval(Self::eisenschmidt_tapking_interbank_liquidity_basis_king_mauer_callable_bond_refunding_efficiency_duffie_eckner_horel_saita_frailty_correlated_default_cont_kokholm_spot_variance_levy_varswap_live_metric_from_market),
            chernov_mueller_hidden_survey_inflation_yield_boudoukh_whitelaw_richardson_stanton_mbs_pricing_blanco_brennan_marsh_cds_price_discovery_deuschel_friz_jacquier_violante_tail_smile_metric: eval(Self::chernov_mueller_hidden_survey_inflation_yield_boudoukh_whitelaw_richardson_stanton_mbs_pricing_blanco_brennan_marsh_cds_price_discovery_deuschel_friz_jacquier_violante_tail_smile_live_metric_from_market),
            taylor_williams_black_swan_libor_ois_basis_constantinides_warrant_convertible_dilution_brigo_pallavicini_torresetti_gpl_cdo_javaheri_wilmott_haug_garch_volswap_convexity_metric: eval(Self::taylor_williams_black_swan_libor_ois_basis_constantinides_warrant_convertible_dilution_brigo_pallavicini_torresetti_gpl_cdo_javaheri_wilmott_haug_garch_volswap_convexity_live_metric_from_market),
            mcandrews_sarkar_wang_taf_interbank_basis_dunn_spatt_due_on_sale_prepayment_penalty_ericsson_reneby_barrier_corporate_security_friz_gerhold_gulisashvili_sturm_refined_wing_smile_metric: eval(Self::mcandrews_sarkar_wang_taf_interbank_basis_dunn_spatt_due_on_sale_prepayment_penalty_ericsson_reneby_barrier_corporate_security_friz_gerhold_gulisashvili_sturm_refined_wing_smile_live_metric_from_market),
            campbell_sunderam_viceira_nominal_bond_hedge_leland_agency_cost_risk_management_debt_buhler_trapp_bond_cds_liquidity_basis_sepp_svjj_realized_variance_option_metric: eval(Self::campbell_sunderam_viceira_nominal_bond_hedge_leland_agency_cost_risk_management_debt_buhler_trapp_bond_cds_liquidity_basis_sepp_svjj_realized_variance_option_live_metric_from_market),
            gyntelberg_wooldridge_trimmed_interbank_fixing_lewis_convertible_forcing_call_dilution_okane_livesey_base_correlation_tranche_benaim_friz_regular_variation_smile_wing_metric: eval(Self::gyntelberg_wooldridge_trimmed_interbank_fixing_lewis_convertible_forcing_call_dilution_okane_livesey_base_correlation_tranche_benaim_friz_regular_variation_smile_wing_live_metric_from_market),
            kozicki_tinsley_shifting_endpoint_term_structure_badoer_james_long_term_corporate_gap_filling_packer_zhu_cds_restructuring_clause_premium_kaeck_alexander_non_affine_variance_swap_metric: eval(Self::kozicki_tinsley_shifting_endpoint_term_structure_badoer_james_long_term_corporate_gap_filling_packer_zhu_cds_restructuring_clause_premium_kaeck_alexander_non_affine_variance_swap_live_metric_from_market),
            gefang_koop_potter_libor_ois_decomposition_fuster_lo_willen_intermediary_mortgage_spread_schonbucher_schubert_copula_intensity_jump_forde_jacquier_lee_small_time_heston_smile_metric: eval(Self::gefang_koop_potter_libor_ois_decomposition_fuster_lo_willen_intermediary_mortgage_spread_schonbucher_schubert_copula_intensity_jump_forde_jacquier_lee_small_time_heston_smile_live_metric_from_market),
            orphanides_wei_evolving_macro_term_structure_mauer_lewellen_tax_timing_callable_bond_hilscher_pollet_wilson_equity_to_cds_lead_lag_kozhan_neuberger_schneider_skew_risk_premium_metric: eval(Self::orphanides_wei_evolving_macro_term_structure_mauer_lewellen_tax_timing_callable_bond_hilscher_pollet_wilson_equity_to_cds_lead_lag_kozhan_neuberger_schneider_skew_risk_premium_live_metric_from_market),
            schwarz_mind_the_gap_liquidity_credit_spread_chakraborty_yilmaz_adverse_selection_convertible_frey_backhaus_interacting_intensity_cdo_de_marco_hillairet_jacquier_atom_zero_smile_metric: eval(Self::schwarz_mind_the_gap_liquidity_credit_spread_chakraborty_yilmaz_adverse_selection_convertible_frey_backhaus_interacting_intensity_cdo_de_marco_hillairet_jacquier_atom_zero_smile_live_metric_from_market),
            chun_survey_monetary_policy_term_structure_sarkar_callable_bond_refunding_probability_siriwardane_dealer_capital_cds_spread_demeterfi_derman_kamal_zou_varswap_strike_grid_metric: eval(Self::chun_survey_monetary_policy_term_structure_sarkar_callable_bond_refunding_probability_siriwardane_dealer_capital_cds_spread_demeterfi_derman_kamal_zou_varswap_strike_grid_live_metric_from_market),
            dubecq_monfort_renne_roussellet_quadratic_interbank_basis_mcconnell_schwartz_lyon_convertible_note_graziano_rogers_markov_cdo_tranche_figueroa_lopez_olafsson_short_time_levy_smile_metric: eval(Self::dubecq_monfort_renne_roussellet_quadratic_interbank_basis_mcconnell_schwartz_lyon_convertible_note_graziano_rogers_markov_cdo_tranche_figueroa_lopez_olafsson_short_time_levy_smile_live_metric_from_market),
            smith_taylor_policy_rule_term_structure_narayanan_lim_zero_coupon_call_provision_cao_yu_zhong_option_implied_cds_spread_little_pant_discrete_dividend_varswap_pde_metric: eval(Self::smith_taylor_policy_rule_term_structure_narayanan_lim_zero_coupon_call_provision_cao_yu_zhong_option_implied_cds_spread_little_pant_discrete_dividend_varswap_pde_live_metric_from_market),
            jarrow_protter_liquidity_supply_term_structure_boudoukh_richardson_smith_whitelaw_mbs_convexity_density_glasserman_suchintabandid_correlation_copula_cdo_tranche_gobet_miri_asymptotic_time_dependent_heston_smile_metric: eval(Self::jarrow_protter_liquidity_supply_term_structure_boudoukh_richardson_smith_whitelaw_mbs_convexity_density_glasserman_suchintabandid_correlation_copula_cdo_tranche_gobet_miri_asymptotic_time_dependent_heston_smile_live_metric_from_market),
            gallmeyer_hollifield_zin_taylor_rule_term_structure_ho_singer_sinking_fund_delivery_option_tang_yan_liquidity_characteristics_cds_spread_neuberger_log_contract_realized_variance_aggregation_metric: eval(Self::gallmeyer_hollifield_zin_taylor_rule_term_structure_ho_singer_sinking_fund_delivery_option_tang_yan_liquidity_characteristics_cds_spread_neuberger_log_contract_realized_variance_aggregation_live_metric_from_market),
            kijima_tanaka_linear_basis_multi_curve_swap_lau_kwok_credit_spread_reset_convertible_schloegl_okane_distributional_tranche_loss_lorig_pagliarani_pascucci_explicit_implied_vols_metric: eval(Self::kijima_tanaka_linear_basis_multi_curve_swap_lau_kwok_credit_spread_reset_convertible_schloegl_okane_distributional_tranche_loss_lorig_pagliarani_pascucci_explicit_implied_vols_live_metric_from_market),
            ireland_macro_no_arbitrage_term_structure_dunn_spatt_callable_refinancing_cost_cap_subrahmanyam_tang_wang_cds_inception_credit_risk_zhu_lian_heston_discrete_variance_swap_metric: eval(Self::ireland_macro_no_arbitrage_term_structure_dunn_spatt_callable_refinancing_cost_cap_subrahmanyam_tang_wang_cds_inception_credit_risk_zhu_lian_heston_discrete_variance_swap_live_metric_from_market),
            filipovic_trolle_interbank_risk_term_structure_stanton_rational_prepayment_heterogeneous_mbs_shelton_semi_analytic_cdo_saddlepoint_gulisashvili_asymptotic_wing_tail_smile_metric: eval(Self::filipovic_trolle_interbank_risk_term_structure_stanton_rational_prepayment_heterogeneous_mbs_shelton_semi_analytic_cdo_saddlepoint_gulisashvili_asymptotic_wing_tail_smile_live_metric_from_market),
            bekaert_engstrom_grenadier_moody_investor_term_structure_jordan_jorgensen_kuipers_callable_puttable_bond_zhang_zhou_zhu_equity_volatility_jump_cds_spread_zheng_kwok_generalized_corridor_variance_swap_metric: eval(Self::bekaert_engstrom_grenadier_moody_investor_term_structure_jordan_jorgensen_kuipers_callable_puttable_bond_zhang_zhou_zhu_equity_volatility_jump_cds_spread_zheng_kwok_generalized_corridor_variance_swap_live_metric_from_market),
            angelini_nobili_picillo_interbank_borrower_lender_spread_mayers_sequential_financing_convertible_call_hull_predescu_white_structural_passage_cdo_tranche_fukasawa_normalizing_transformation_smile_metric: eval(Self::angelini_nobili_picillo_interbank_borrower_lender_spread_mayers_sequential_financing_convertible_call_hull_predescu_white_structural_passage_cdo_tranche_fukasawa_normalizing_transformation_smile_live_metric_from_market),
            jardet_monfort_pegoraro_near_cointegrated_term_structure_king_callable_coupon_bond_agency_tax_value_acharya_johnson_informed_bank_cds_lead_lag_broadie_kaya_exact_affine_integrated_variance_metric: eval(Self::jardet_monfort_pegoraro_near_cointegrated_term_structure_king_callable_coupon_bond_agency_tax_value_acharya_johnson_informed_bank_cds_lead_lag_broadie_kaya_exact_affine_integrated_variance_live_metric_from_market),
            bech_klee_fed_funds_bargaining_basis_archer_ling_mcgill_collateral_income_constrained_mbs_herbertsson_matrix_analytic_contagion_cdo_tranche_tehranchi_long_maturity_asymptotic_smile_metric: eval(Self::bech_klee_fed_funds_bargaining_basis_archer_ling_mcgill_collateral_income_constrained_mbs_herbertsson_matrix_analytic_contagion_cdo_tranche_tehranchi_long_maturity_asymptotic_smile_live_metric_from_market),
            bansal_zhou_regime_switching_term_structure_asquith_mullins_convertible_call_cash_flow_advantage_carr_wu_joint_stock_option_cds_valuation_crosby_davis_ratio_generalized_variance_swap_metric: eval(Self::bansal_zhou_regime_switching_term_structure_asquith_mullins_convertible_call_cash_flow_advantage_carr_wu_joint_stock_option_cds_valuation_crosby_davis_ratio_generalized_variance_swap_live_metric_from_market),
            hamilton_daily_reserve_maintenance_fed_funds_mattey_wallace_housing_price_dispersion_mbs_burnout_longstaff_rajan_three_factor_portfolio_credit_cdo_backus_foresi_wu_gram_charlier_yield_option_smile_metric: eval(Self::hamilton_daily_reserve_maintenance_fed_funds_mattey_wallace_housing_price_dispersion_mbs_burnout_longstaff_rajan_three_factor_portfolio_credit_cdo_backus_foresi_wu_gram_charlier_yield_option_smile_live_metric_from_market),
            buraschi_jiltsov_monetary_habit_inflation_risk_premium_kish_livingston_callable_debt_determinants_value_forte_pena_stock_implied_cds_price_discovery_carr_pelts_convexity_free_implied_volatility_surface_metric: eval(Self::buraschi_jiltsov_monetary_habit_inflation_risk_premium_kish_livingston_callable_debt_determinants_value_forte_pena_stock_implied_cds_price_discovery_carr_pelts_convexity_free_implied_volatility_surface_live_metric_from_market),
            afonso_lagos_otc_fed_funds_search_bargaining_ambrose_buttimer_embedded_mortgage_default_prepayment_krekel_distressed_stochastic_recovery_cdo_tranche_romano_touzi_correlated_stochastic_vol_smile_metric: eval(Self::afonso_lagos_otc_fed_funds_search_bargaining_ambrose_buttimer_embedded_mortgage_default_prepayment_krekel_distressed_stochastic_recovery_cdo_tranche_romano_touzi_correlated_stochastic_vol_smile_live_metric_from_market),
            monfort_pegoraro_switching_varma_term_structure_loncarski_ter_horst_veld_convertible_arbitrage_delta_norden_weber_stock_cds_bond_co_movement_lead_keller_ressel_muhle_karbe_variance_option_asymptotics_metric: eval(Self::monfort_pegoraro_switching_varma_term_structure_loncarski_ter_horst_veld_convertible_arbitrage_delta_norden_weber_stock_cds_bond_co_movement_lead_keller_ressel_muhle_karbe_variance_option_asymptotics_live_metric_from_market),
            furfine_interbank_overnight_credit_tiering_lacour_little_borrower_credit_migration_prepayment_tarashev_zhu_correlation_misspecification_cdo_tranche_durrleman_spot_dynamics_local_implied_vol_surface_metric: eval(Self::furfine_interbank_overnight_credit_tiering_lacour_little_borrower_credit_migration_prepayment_tarashev_zhu_correlation_misspecification_cdo_tranche_durrleman_spot_dynamics_local_implied_vol_surface_live_metric_from_market),
            ang_piazzesi_wei_yield_curve_gdp_growth_forecast_sarkar_hong_callable_corporate_bond_effective_duration_jorion_zhang_intra_industry_cds_credit_contagion_jacquier_roome_forward_start_implied_vol_asymptotics_metric: eval(Self::ang_piazzesi_wei_yield_curve_gdp_growth_forecast_sarkar_hong_callable_corporate_bond_effective_duration_jorion_zhang_intra_industry_cds_credit_contagion_jacquier_roome_forward_start_implied_vol_asymptotics_live_metric_from_market),
            poole_whitesell_corridor_reserve_demand_green_shoven_interest_rate_lock_in_mortgage_duration_chapovsky_rennie_tavares_stochastic_intensity_cdo_ren_madan_qian_calibrated_local_stochastic_vol_metric: eval(Self::poole_whitesell_corridor_reserve_demand_green_shoven_interest_rate_lock_in_mortgage_duration_chapovsky_rennie_tavares_stochastic_intensity_cdo_ren_madan_qian_calibrated_local_stochastic_vol_live_metric_from_market),
            bernanke_reinhart_sack_monetary_policy_alternatives_yield_choi_getmansky_tookes_convertible_arbitrage_liquidity_das_hanouna_sarin_accounting_transparency_cds_spread_howison_rafailidis_rasmussen_volatility_derivatives_pde_metric: eval(Self::bernanke_reinhart_sack_monetary_policy_alternatives_yield_choi_getmansky_tookes_convertible_arbitrage_liquidity_das_hanouna_sarin_accounting_transparency_cds_spread_howison_rafailidis_rasmussen_volatility_derivatives_pde_live_metric_from_market),
            carpenter_demiralp_liquidity_effect_reserve_balances_titman_torous_commercial_mortgage_contingent_claims_finger_one_factor_creditmetrics_cdo_granularity_antonov_konikov_spector_free_boundary_sabr_smile_metric: eval(Self::carpenter_demiralp_liquidity_effect_reserve_balances_titman_torous_commercial_mortgage_contingent_claims_finger_one_factor_creditmetrics_cdo_granularity_antonov_konikov_spector_free_boundary_sabr_smile_live_metric_from_market),
            kuttner_monetary_policy_surprises_bill_bond_yield_bliss_ronn_callable_treasury_implied_volatility_spread_nashikkar_subrahmanyam_mahanti_latent_liquidity_cds_basis_swishchuk_markov_modulated_stochastic_vol_variance_swap_metric: eval(Self::kuttner_monetary_policy_surprises_bill_bond_yield_bliss_ronn_callable_treasury_implied_volatility_spread_nashikkar_subrahmanyam_mahanti_latent_liquidity_cds_basis_swishchuk_markov_modulated_stochastic_vol_variance_swap_live_metric_from_market),
            bartolini_bertola_prati_day_to_day_monetary_policy_fed_funds_caplin_freeman_tracy_collateral_damage_regional_mbs_refinancing_mortensen_intensity_gamma_structural_cdo_tranche_castagna_mercurio_consistent_vanna_volga_fx_smile_metric: eval(Self::bartolini_bertola_prati_day_to_day_monetary_policy_fed_funds_caplin_freeman_tracy_collateral_damage_regional_mbs_refinancing_mortensen_intensity_gamma_structural_cdo_tranche_castagna_mercurio_consistent_vanna_volga_fx_smile_live_metric_from_market),
            fleming_remolona_macro_announcement_yield_curve_response_green_risk_shifting_convertible_warrant_debt_bai_wu_firm_fundamentals_anchored_cds_spread_elliott_siu_chan_regime_switching_heston_volatility_swap_metric: eval(Self::fleming_remolona_macro_announcement_yield_curve_response_green_risk_shifting_convertible_warrant_debt_bai_wu_firm_fundamentals_anchored_cds_spread_elliott_siu_chan_regime_switching_heston_volatility_swap_live_metric_from_market),
            ashcraft_mcandrews_skeie_precautionary_reserves_interbank_hendershott_van_order_contingent_claims_mortgage_refinancing_pykhtin_multi_factor_gaussian_copula_granularity_cdo_fouque_lorig_sircar_second_order_multiscale_vol_smile_metric: eval(Self::ashcraft_mcandrews_skeie_precautionary_reserves_interbank_hendershott_van_order_contingent_claims_mortgage_refinancing_pykhtin_multi_factor_gaussian_copula_granularity_cdo_fouque_lorig_sircar_second_order_multiscale_vol_smile_live_metric_from_market),
            balduzzi_bertola_foresi_target_change_term_structure_vu_nonconvertible_bond_call_delay_wealth_transfer_qiu_yu_endogenous_dealer_depth_cds_liquidity_bernard_cui_discrete_sampling_variance_swap_asymptotics_metric: eval(Self::balduzzi_bertola_foresi_target_change_term_structure_vu_nonconvertible_bond_call_delay_wealth_transfer_qiu_yu_endogenous_dealer_depth_cds_liquidity_bernard_cui_discrete_sampling_variance_swap_asymptotics_live_metric_from_market),
            demiralp_preslopsky_whitesell_fed_funds_intraday_regime_constantinides_competitive_block_warrant_conversion_gordy_asymptotic_single_risk_factor_portfolio_invariant_cdo_derman_kani_stochastic_implied_tree_surface_drift_metric: eval(Self::demiralp_preslopsky_whitesell_fed_funds_intraday_regime_constantinides_competitive_block_warrant_conversion_gordy_asymptotic_single_risk_factor_portfolio_invariant_cdo_derman_kani_stochastic_implied_tree_surface_drift_live_metric_from_market),
            poole_rasche_thornton_market_anticipation_monetary_policy_ederington_stock_refunding_call_optimal_delay_yield_campbell_taksler_idiosyncratic_equity_volatility_credit_spread_itkin_carr_generalized_power_levy_variance_swap_metric: eval(Self::poole_rasche_thornton_market_anticipation_monetary_policy_ederington_stock_refunding_call_optimal_delay_yield_campbell_taksler_idiosyncratic_equity_volatility_credit_spread_itkin_carr_generalized_power_levy_variance_swap_live_metric_from_market),
            clouse_dow_discount_window_stigma_fixed_cost_fed_funds_mcconnell_singh_rational_prepayment_cmo_tranche_valuation_gibson_synthetic_cdo_tranche_correlation_leverage_britten_jones_neuberger_option_implied_stochastic_vol_metric: eval(Self::clouse_dow_discount_window_stigma_fixed_cost_fed_funds_mcconnell_singh_rational_prepayment_cmo_tranche_valuation_gibson_synthetic_cdo_tranche_correlation_leverage_britten_jones_neuberger_option_implied_stochastic_vol_live_metric_from_market),
            backus_zin_reverse_engineering_arma_yield_curve_crabbe_callable_corporate_bond_interest_rate_uncertainty_rutkowski_armstrong_credit_default_swaption_fep_cui_kirkby_nguyen_general_stochastic_vol_discrete_varswap_metric: eval(Self::backus_zin_reverse_engineering_arma_yield_curve_crabbe_callable_corporate_bond_interest_rate_uncertainty_rutkowski_armstrong_credit_default_swaption_fep_cui_kirkby_nguyen_general_stochastic_vol_discrete_varswap_live_metric_from_market),
            ho_saunders_dealer_interest_rate_margin_interbank_spread_mikkelson_convertible_debt_forced_conversion_signaling_frey_mcneil_dependent_defaults_latent_variable_cdo_rubinstein_implied_binomial_tree_edgeworth_smile_metric: eval(Self::ho_saunders_dealer_interest_rate_margin_interbank_spread_mikkelson_convertible_debt_forced_conversion_signaling_frey_mcneil_dependent_defaults_latent_variable_cdo_rubinstein_implied_binomial_tree_edgeworth_smile_live_metric_from_market),
            ang_piazzesi_bergomi_gordy_pykhtin_kunitomo_gibson_bauer_bekaert_kalkbrener_obizhaeva_bns_merton_metric: eval(ang_piazzesi_bergomi_gordy_pykhtin_kunitomo_gibson_bauer_bekaert_kalkbrener_obizhaeva_bns_merton_live_metric),
            bcbs_irrbb_turfus_rfr_baran_mtm_bourgey_bg_metric: eval(Self::bcbs_irrbb_turfus_rfr_baran_mtm_bourgey_bg_live_metric_from_market_with_bump),
            blotter_rows,
            convertible_desk_snapshot: convertible_desk_snapshot.clone(),
            convertible_snapshot: convertible_desk_snapshot,
        };
        self.refresh_chart(&frame);
        if self.scenario_frame_cache.len() >= 16 {
            self.scenario_frame_cache.remove(0);
        }
        self.scenario_frame_cache.push(ScenarioFrameCacheEntry {
            scenario: self.scenario,
            market,
            frame: frame.clone(),
        });
        frame
    }

    fn chart_for_market(
        &self,
        market: &MarketSnapshot,
        scenario: ScenarioKind,
        mode: ChartMode,
    ) -> BrailleCanvas {
        let mut canvas = BrailleCanvas::new(58, 10);
        let curves = self.active_curve_system(market);
        match mode {
            ChartMode::YieldAndInflationCurves => {
                let x32: [f64; 32] = std::array::from_fn(|i| 0.25 + i as f64 * 9.75 / 31.0);
                let (_, inflation) = self.inflation_calibration(market, scenario);
                let ois: Vec<f64> = x32
                    .iter()
                    .map(|&t| curves.curves[0].zero_rate(t).val())
                    .collect();
                let fwd: Vec<f64> = x32
                    .iter()
                    .map(|&t| curves.curves[1].zero_rate(t).val())
                    .collect();
                let cpi: Vec<f64> = x32
                    .iter()
                    .map(|&t| {
                        let month = (((t * 12.0).round() as i32 - 1).rem_euclid(12) + 1) as u8;
                        ZeroCouponInflationSwap {
                            notional: 1.0,
                            fixed_rate: 0.0,
                            maturity_years: t,
                            target_month: Some(month),
                            pay_fixed: true,
                        }
                        .fair_rate(&inflation.curve)
                        .val()
                    })
                    .collect();
                let (lo, hi) = range3(&ois, &fwd, &cpi);
                canvas.plot_series(&x32, &ois, lo, hi, [0, 220, 255]);
                canvas.plot_series(&x32, &fwd, lo, hi, [0, 255, 140]);
                canvas.plot_series(&x32, &cpi, lo, hi, [255, 200, 60]);
            }
            ChartMode::RoughHestonAndFxSmiles => {
                let strikes: [f64; 25] = std::array::from_fn(|i| 85.0 + i as f64 * 30.0 / 24.0);
                let expiry = 1.0;
                let rate = curves.curves[0].zero_rate(expiry).val();
                let discount = (-rate * expiry).exp();
                let forward = market.eq_spot * (rate * expiry).exp();
                let rough = LiftedHestonParams {
                    v0: market.heston_params.v0,
                    lambda: market.heston_params.kappa,
                    theta: market.heston_params.theta,
                    nu: market.heston_params.sigma_v,
                    rho: market.heston_params.rho,
                    hurst: 0.1,
                    n_factors: 8,
                    r_n: 2.5,
                };
                let prices = lifted_heston_cos_price_strip(
                    market.eq_spot,
                    &strikes,
                    expiry,
                    rate,
                    0.0,
                    &rough,
                    64,
                    8.0,
                    16,
                    true,
                );
                let heston: Vec<f64> = strikes
                    .iter()
                    .zip(prices)
                    .map(|(&k, price)| {
                        implied_black_vol(forward, k, expiry, price.val() / discount, true)
                            .map(|v| v.val())
                            .unwrap_or(0.0)
                    })
                    .collect();
                let fx = FxVannaVolgaSmile::new(
                    100.0,
                    0.03,
                    0.01,
                    expiry,
                    FxSmileQuote {
                        atm_vol: 0.1 + 0.1 * market.eq_vol,
                        rr_25d: 0.01,
                        bf_25d: 0.005,
                    },
                );
                let fx_vol: Vec<f64> = strikes.iter().map(|&k| fx.implied_vol(k).val()).collect();
                let (lo, hi) = range2(&heston, &fx_vol);
                canvas.plot_series(&strikes, &heston, lo, hi, [0, 220, 255]);
                canvas.plot_series(&strikes, &fx_vol, lo, hi, [255, 200, 60]);
            }
            ChartMode::XvaExposureProfile => {
                let cube = self.exposure_cube_for_snapshot(market);
                let epe = expected_positive_exposure(&cube);
                let pfe = potential_future_exposure(&cube, 0.975);
                let dim = {
                    let d = market.ref_date;
                    let active = market;
                    let curve = FlatForwardCurve::new(d, active.ois_quotes[0]);
                    let model = HullWhite1F {
                        a: 0.05,
                        sigma: 0.01 + 0.25 * active.eq_vol,
                    };
                    let swap = Self::workstation_netting_set_swap(active.ois_quotes[1]);
                    ql_xva::compute_chebyshev_dim_and_mva(
                        &model,
                        &curve,
                        &[swap],
                        &cube.times,
                        64,
                        6,
                        0.01,
                        29,
                    )
                    .eim_profile
                };
                let (lo, hi) = range3(&epe, &pfe, &dim);
                canvas.plot_series(&cube.times, &epe, lo, hi, [0, 255, 140]);
                canvas.plot_series(&cube.times, &pfe, lo, hi, [255, 90, 90]);
                canvas.plot_series(&cube.times, &dim, lo, hi, [180, 130, 255]);
            }
        }
        canvas
    }

    /// Compute a chart only when the scenario, mode, or market snapshot
    /// changes.  Rendering consumes this immutable canvas and never invokes a
    /// pricing engine.
    fn refresh_chart(&self, frame: &WorkstationFrameData) {
        let _ = self.cached_chart(frame);
    }

    fn cached_chart(&self, frame: &WorkstationFrameData) -> BrailleCanvas {
        let mode = frame.chart_mode;
        if let Some(canvas) = self
            .chart_cache
            .borrow()
            .iter()
            .rev()
            .find(|entry| {
                entry.scenario == frame.scenario
                    && entry.mode == mode
                    && ql_portfolio::same_market_snapshot(&entry.market, &frame.market)
            })
            .map(|entry| entry.canvas.clone())
        {
            return canvas;
        }

        // A frame can outlive the bounded chart ring.  Recompute its exact
        // market/mode canvas on demand rather than returning a blank plot.
        let canvas = self.chart_for_market(&frame.market, frame.scenario, mode);
        let mut cache = self.chart_cache.borrow_mut();
        if let Some(existing) = cache.iter().rev().find(|entry| {
            entry.scenario == frame.scenario
                && entry.mode == mode
                && ql_portfolio::same_market_snapshot(&entry.market, &frame.market)
        }) {
            return existing.canvas.clone();
        }
        if cache.len() >= 16 {
            cache.remove(0);
        }
        cache.push(ChartCacheEntry {
            scenario: frame.scenario,
            mode,
            market: frame.market.clone(),
            canvas: canvas.clone(),
        });
        canvas
    }

    pub fn render_dashboard(&self, frame: &WorkstationFrameData, ansi_color: bool) -> String {
        const LEFT: usize = 57;
        const RIGHT: usize = 58;
        let chart_lines = self.cached_chart(frame).render_lines(ansi_color);
        let mut left_top = Vec::with_capacity(10);
        left_top.push("1. BOOK SUMMARY, XVA & ISDA SIMM".to_string());
        left_top.push(format!(
            "Total NPV: {:>14.2} {}",
            frame.total_npv,
            render_sparkline(&self.npv_history, 16)
        ));
        left_top.push(format!("Intraday PnL: {:>11.2}", frame.intraday_pnl));
        left_top.push(format!(
            "Eq Delta: {:>12.2}  Eq Vega: {:>10.2}",
            frame.eq_delta, frame.eq_vega
        ));
        left_top.push(format!(
            "FX Delta: {:>12.5}  CPI Δ01: {:>10.2}",
            frame.fx_spot_delta, frame.inflation_par_delta_sum
        ));
        left_top.push(format!(
            "XVA CVA/DVA/FVA: {:>7.2}/{:>7.2}/{:>7.2}  MVA:{:>7.2}",
            frame.cva, frame.dva, frame.fva, frame.mva
        ));
        left_top.push(format!("ISDA SIMM IM: {:>14.2}", frame.simm_initial_margin));
        left_top.push(format!("Jump-to-default: {:>12.2}", frame.jump_to_default));
        let cached = frame
            .dag_total_trades
            .saturating_sub(frame.dag_recomputed_trades);
        left_top.push(format!(
            "DAG cache hit: {cached}/{}",
            frame.dag_total_trades
        ));
        left_top.push(format!(
            "Eval: {:>8.0} µs  Mode: {}",
            frame.eval_micros,
            frame.scenario.label()
        ));
        let right_top = chart_lines;

        let max_ir = max_abs_bucket(&frame.ir_dv01_buckets);
        let max_cs = max_abs_bucket(&frame.credit_cs01_buckets);
        let mut left_bottom =
            Vec::with_capacity(frame.ir_dv01_buckets.len() + frame.credit_cs01_buckets.len());
        for (label, value) in &frame.ir_dv01_buckets {
            left_bottom.push(format_ladder_row(
                "IRS DV01", label, *value, max_ir, ansi_color,
            ));
        }
        for (label, value) in &frame.credit_cs01_buckets {
            left_bottom.push(format_ladder_row(
                "CDS CS01", label, *value, max_cs, ansi_color,
            ));
        }
        if let Some(snapshot) = frame.convertible_desk_snapshot() {
            left_bottom.push(format!(
                "CB {} ({}) clean/dirty: {:>8.4}/{:>8.4} AI:{:>7.4} per-100",
                snapshot.model,
                snapshot.risk_method,
                snapshot.clean_price_per_100,
                snapshot.dirty_price_per_100,
                snapshot.accrued_interest_per_100
            ));
            left_bottom.push(format!(
                "CB Hazard CS01/1bp: {:>10.4}  CDS Quote CS01/1bp: {:>10}",
                snapshot.hazard_cs01_per_bp,
                format_optional_metric(snapshot.cds_quote_cs01_per_bp, 4)
            ));
            let calibration = match (snapshot.calibration_rank, snapshot.calibration_converged) {
                (Some(rank), Some(converged)) => format!("rank={rank} converged={converged}"),
                (Some(rank), None) => format!("rank={rank} converged=unavailable"),
                _ => "rank/convergence unavailable".to_string(),
            };
            left_bottom.push(format!("CB calibration: {calibration}"));
            left_bottom.push(format!(
                "CB governance: {}  structural basis: {}",
                snapshot
                    .governance_action
                    .as_deref()
                    .unwrap_or("unavailable"),
                snapshot
                    .structural_comparison_basis
                    .as_deref()
                    .unwrap_or("unavailable")
            ));
            left_bottom.push(format!(
                "CB LSMC SE: {}",
                format_optional_metric(snapshot.lsmc_standard_error, 6)
            ));
        }

        // TabId::ALL is the single source of truth for the telemetry list.
        // Keep labels and values together so every tab has telemetry.
        let mut right_bottom = Vec::with_capacity(frame.blotter_rows.len() + TabId::TAB_COUNT);
        right_bottom.extend(
            frame
                .blotter_rows
                .iter()
                .map(|(name, value, tag)| format!("{name:<20} {:>12.2} {tag:<10}", value)),
        );
        for tab in TabId::ALL {
            let value = frame
                .tab_live_metric(tab)
                .map(|value| format!("{value:.4}"))
                .unwrap_or_else(|| "n/a".to_string());
            right_bottom.push(format!("{}: {value}", tab.label()));
        }
        let bottom_rows = left_bottom.len().max(right_bottom.len());

        let mut out = String::with_capacity((14 + bottom_rows) * (LEFT + RIGHT + 16));
        let top_left = pad_visible(
            &format!("─ ql-rs QUANT RISK WORKSTATION  Tick #{:04} ", frame.tick),
            LEFT,
        );
        let top_right = pad_visible(
            &format!("─ 2. BRAILLE CANVAS: {} ", frame.chart_mode.label()),
            RIGHT,
        );
        let _ = writeln!(out, "╭{}┬{}╮", top_left, top_right);
        for i in 0..10 {
            let l = left_top.get(i).map_or("", String::as_str);
            let r = right_top.get(i).map_or("", String::as_str);
            write_boxed_row(&mut out, l, r, LEFT, RIGHT);
        }
        let _ = writeln!(
            out,
            "├{}┼{}┤",
            pad_visible(" 3. IFT BUCKETED DV01 & CREDIT CS01 LADDERS", LEFT),
            pad_visible(" 4. CROSS-ASSET LIVE BLOTTER & SOTA TELEMETRY", RIGHT)
        );
        for i in 0..bottom_rows {
            write_boxed_row(
                &mut out,
                left_bottom.get(i).map_or("", String::as_str),
                right_bottom.get(i).map_or("", String::as_str),
                LEFT,
                RIGHT,
            );
        }
        out.push('╰');
        out.extend(std::iter::repeat_n('─', LEFT));
        out.push('┴');
        out.extend(std::iter::repeat_n('─', RIGHT));
        out.push_str("╯\n");
        out
    }
}
