use crate::harness::{
    BenchConfig, ComparisonRow, batched_config, configured_counts, run_comparison,
    run_dual_fd_comparison,
};
use ql_ad::{Dual, Real};

fn light_bench_cfg(scale: usize) -> BenchConfig {
    let (warmup_iters, samples) = configured_counts(1, scale.clamp(1, 5));
    BenchConfig {
        warmup_iters,
        samples,
        iters_per_sample: scale.max(1),
    }
}

pub fn benchmark_mvncdf_plackett_expm_frechet_aaa(scale: usize) -> ComparisonRow {
    let zs: Vec<f64> = (0..33).map(|i| -2.0 + 4.0 * i as f64 / 32.0).collect();
    let fs: Vec<f64> = zs.iter().map(|&z| 1.0 / (1.0 + z * z)).collect();
    let aaa = ql_math::mvn_expm_aaa::AaaRationalApproximant::fit(&zs, &fs, 1e-11, 12).unwrap();
    let eval = |x: [f64; 6]| -> [f64; 4] {
        let p1 = ql_math::mvn_expm_aaa::bivariate_student_t_cdf(x[0], x[1], x[2], 5.0).unwrap();
        let p2 = ql_math::mvn_expm_aaa::bivariate_student_t_cdf(x[3], x[4], x[5], 7.0).unwrap();
        let u = ql_math::mvn_expm_aaa::student_t_cdf(x[0] + 0.3 * x[3], 6.0).unwrap();
        let r = aaa.evaluate(x[0] + 0.5 * x[2] - 0.25 * x[5]);
        [p1, p2, u, r]
    };
    let eval_ad = |x: [Dual<6>; 6]| -> [Dual<6>; 4] {
        let p1 = ql_math::mvn_expm_aaa::bivariate_student_t_cdf(x[0], x[1], x[2], 5.0).unwrap();
        let p2 = ql_math::mvn_expm_aaa::bivariate_student_t_cdf(x[3], x[4], x[5], 7.0).unwrap();
        let u = ql_math::mvn_expm_aaa::student_t_cdf(x[0] + x[3] * 0.3, 6.0).unwrap();
        let r = aaa.evaluate(x[0] + x[2] * 0.5 - x[5] * 0.25);
        [p1, p2, u, r]
    };
    let x0 = [0.6, 0.8, 0.35, -0.4, 0.5, -0.25];
    let h = [1e-5; 6];
    run_dual_fd_comparison(
        "184_mvncdf_plackett_expm_frechet_aaa",
        "Bivariate Student-t Plackett CDF & AAA rational eval 6-param central FD vs Dual<6> AD",
        batched_config(scale),
        1e-6,
        x0,
        h,
        eval,
        eval_ad,
    )
}

pub fn benchmark_hhw3d_adi_and_american_sv_lcp_ift(scale: usize) -> ComparisonRow {
    fn eval<T: Real>(x: [T; 4]) -> [T; 1] {
        let c = T::from_f64;
        // Keep r0 - r_for constant so the primal spatial mesh stays fixed across FD bumps
        // while differentiating full 3D Heston-Hull-White ADI sensitivities w.r.t.
        // parallel rate level and all three cross-correlations (rho_sv, rho_sr, rho_vr).
        let params = ql_pde::Hhw3dAdiParams {
            spot: c(100.0),
            strike: c(100.0),
            expiry: c(0.75),
            v0: c(0.04),
            kappa_v: c(1.5),
            theta_v: c(0.04),
            eta_v: c(0.30),
            sigma_v: c(0.30),
            r0: x[0],
            a_r: c(0.1),
            sigma_r: c(0.01),
            r_for: x[0] - c(0.02),
            rho_sv: x[1],
            rho_sr: x[2],
            rho_vr: x[3],
            is_call: true,
            nx: 13,
            nv: 5,
            nr: 5,
            nt: 6,
        };
        [ql_pde::try_price_hhw3d_adi(&params).unwrap().price]
    }
    let x0 = [0.03, -0.50, 0.20, 0.05];
    let h = [1e-5; 4];
    let (warmup_iters, samples) = configured_counts(1, scale.clamp(1, 3));
    let cfg = BenchConfig {
        warmup_iters,
        samples,
        iters_per_sample: 1,
    };
    run_dual_fd_comparison(
        "185_hhw3d_adi_and_american_sv_lcp_ift",
        "Generic <T: Real> 3D Heston-Hull-White HV ADI 4-param central FD vs single-pass Dual<4> AD",
        cfg,
        1e-6,
        x0,
        h,
        eval::<f64>,
        eval::<Dual<4>>,
    )
}

pub fn benchmark_compiled_soa_amc_script_aad(scale: usize) -> ComparisonRow {
    use ql_scripting::{
        AmcAadMode, ScriptLoweringConfig, lower_to_compiled_multi_asset, parse_script_dsl,
    };
    let src = r#"
        event 0.25 {
            exercise(max(105.0 - spot(0), 0.0), 0.25, 0.0 | 1.0, spot(0) / 100.0, (spot(0) / 100.0) * (spot(0) / 100.0));
        }
        event 0.50 {
            exercise(max(105.0 - spot(0), 0.0), 0.50, 0.0 | 1.0, spot(0) / 100.0, (spot(0) / 100.0) * (spot(0) / 100.0));
        }
        event 0.75 {
            exercise(max(105.0 - spot(0), 0.0), 0.75, 0.0 | 1.0, spot(0) / 100.0, (spot(0) / 100.0) * (spot(0) / 100.0));
        }
        event 1.00 {
            pay(max(105.0 - spot(0), 0.0), 1.00);
        }
    "#;
    let prog = parse_script_dsl(src).unwrap();
    let r = 0.03_f64;
    let script = lower_to_compiled_multi_asset(&prog, &ScriptLoweringConfig::new(4.0, r)).unwrap();
    let n_tr = 64usize;
    let n_ev = 128usize;
    let rng = ql_math::PhiloxRng::new(0x186_C0DE_u64);
    let gen_z = |n: usize, off: u64| -> Vec<f64> {
        let mut out = Vec::with_capacity(n * 4);
        for p in 0..n {
            out.extend_from_slice(&rng.normal4(off + p as u64, 0));
        }
        out
    };
    let z_tr = gen_z(n_tr, 0);
    let z_ev = gen_z(n_ev, 10_000);
    let dt = 0.25_f64;
    let sq = dt.sqrt();
    let build_paths = |s0: f64, vols: [f64; 4], zs: &[f64], n: usize| -> Vec<Vec<f64>> {
        let mut s = vec![vec![0.0; n]; 4];
        for p in 0..n {
            let mut log_g = 0.0;
            for step in 0..4 {
                let v = vols[step];
                log_g += (r - 0.5 * v * v) * dt + v * sq * zs[p * 4 + step];
                s[step][p] = s0 * log_g.exp();
            }
        }
        s
    };
    type AmcPathsWithTangents = (Vec<Vec<f64>>, Vec<Vec<f64>>, Vec<Vec<[f64; 4]>>);
    let build_paths_with_tangents =
        |s0: f64, vols: [f64; 4], zs: &[f64], n: usize| -> AmcPathsWithTangents {
            let mut s = vec![vec![0.0; n]; 4];
            let mut ds = vec![vec![0.0; n]; 4];
            let mut dv = vec![vec![[0.0; 4]; n]; 4];
            for p in 0..n {
                let mut log_g = 0.0;
                let mut dlog_dv = [0.0; 4];
                for step in 0..4 {
                    let v = vols[step];
                    let z = zs[p * 4 + step];
                    log_g += (r - 0.5 * v * v) * dt + v * sq * z;
                    dlog_dv[step] = -v * dt + sq * z;
                    let g = log_g.exp();
                    let sp = s0 * g;
                    s[step][p] = sp;
                    ds[step][p] = g;
                    for k in 0..=step {
                        dv[step][p][k] = sp * dlog_dv[k];
                    }
                }
            }
            (s, ds, dv)
        };
    let (s0, vols0, h_s, h_v, ridge) = (98.0, [0.24, 0.25, 0.23, 0.26], 1e-3, 1e-4, 1e-6);
    let price_only = |s_in: f64, v_in: [f64; 4]| -> f64 {
        let tr = build_paths(s_in, v_in, &z_tr, n_tr);
        let ev = build_paths(s_in, v_in, &z_ev, n_ev);
        let tr_r: Vec<&[f64]> = tr.iter().map(Vec::as_slice).collect();
        let ev_r: Vec<&[f64]> = ev.iter().map(Vec::as_slice).collect();
        let betas = script.fit_amc_cg(&tr_r, ridge).unwrap();
        let pvs = script.eval_amc_cg_with_betas(&ev_r, &betas).unwrap();
        pvs.iter().sum::<f64>() / n_ev as f64
    };
    let mut fd_bundle = || {
        let p0 = price_only(s0, vols0);
        let ds = (price_only(s0 + h_s, vols0) - price_only(s0 - h_s, vols0)) / (2.0 * h_s);
        let mut dv_sum = 0.0;
        for k in 0..4 {
            let mut vp = vols0;
            let mut vm = vols0;
            vp[k] += h_v;
            vm[k] -= h_v;
            dv_sum += (price_only(s0, vp) - price_only(s0, vm)) / (2.0 * h_v);
        }
        p0 + ds + 0.1 * dv_sum
    };
    let mut aad_bundle = || {
        let (tr, tr_ds, tr_dv) = build_paths_with_tangents(s0, vols0, &z_tr, n_tr);
        let (ev, ev_ds, ev_dv) = build_paths_with_tangents(s0, vols0, &z_ev, n_ev);
        let tr_r: Vec<&[f64]> = tr.iter().map(Vec::as_slice).collect();
        let ev_r: Vec<&[f64]> = ev.iter().map(Vec::as_slice).collect();
        let res = script
            .eval_amc_cg_aad(&tr_r, &ev_r, ridge, AmcAadMode::FullRegressionVjp)
            .unwrap();
        let mut ds = 0.0;
        let mut dv_sum = 0.0;
        for step in 0..4 {
            for p in 0..n_tr {
                let adj = res.d_train_slots[step][p];
                ds += adj * tr_ds[step][p];
                for &dv_k in tr_dv[step][p].iter().take(step + 1) {
                    dv_sum += adj * dv_k;
                }
            }
            for p in 0..n_ev {
                let adj = res.d_eval_slots[step][p];
                ds += adj * ev_ds[step][p];
                for &dv_k in ev_dv[step][p].iter().take(step + 1) {
                    dv_sum += adj * dv_k;
                }
            }
        }
        res.mean_pv + ds + 0.1 * dv_sum
    };
    run_comparison(
        "186_compiled_soa_amc_script_aad",
        "Compiled F64x8 AMC-CG Bermudan DSL 5-param FD vs 8-lane SIMD FullRegressionVjp AAD",
        light_bench_cfg(scale),
        1e-4,
        &mut fd_bundle,
        &mut aad_bundle,
    )
}

pub fn benchmark_fx_lsv_tarf_adi_and_cross_smile(scale: usize) -> ComparisonRow {
    fn eval<T: Real>(x: [T; 5]) -> [T; 2] {
        let c = T::from_f64;
        // Differentiate across (r_dom, r_for, rho, local_vol, strike) where the
        // Fokker-Planck & backward ADI grids remain strictly fixed under FD bumps.
        let params = ql_fx::FxSlvHestonParams {
            spot: c(1.10),
            r_dom: x[0],
            r_for: x[1],
            v0: c(0.015),
            kappa: c(1.5),
            theta: c(0.015),
            vol_of_vol: c(0.30),
            rho: x[2],
            mixing_factor: c(0.8),
        };
        let cal_cfg = ql_fx::FxSlvAdiCalibrationConfig {
            nx: 17,
            nv: 7,
            nt: 6,
            rannacher_steps: 2,
            predictor_corrector_steps: 1,
            leverage_prob_eps: 1e-4,
        };
        let lv_sigma = x[3];
        let lv = |_: f64, _: T| Ok(lv_sigma);
        let cal = ql_fx::try_calibrate_fx_slv_adi(&params, 0.5, &lv, &cal_cfg).unwrap();
        let van_cfg = ql_fx::FxSlvVanillaAdiConfig {
            nx: 17,
            nv: 7,
            nt: 6,
        };
        let van = ql_fx::try_price_fx_slv_vanilla_adi(&cal, x[4], 0.5, true, &van_cfg).unwrap();
        [van.price, *cal.slice_masses.last().unwrap()]
    }
    let x0 = [0.03, 0.01, -0.35, 0.11, 1.10];
    let h = [1e-5, 1e-5, 1e-5, 1e-5, 1e-4];
    let (warmup_iters, samples) = configured_counts(1, scale.clamp(1, 3));
    let cfg = BenchConfig {
        warmup_iters,
        samples,
        iters_per_sample: 1,
    };
    run_dual_fd_comparison(
        "187_fx_lsv_tarf_adi_and_cross_smile",
        "2D ADI Fokker-Planck FX Heston-SLV calibration & vanilla 5-param central FD vs Dual<5> AD",
        cfg,
        1e-5,
        x0,
        h,
        eval::<f64>,
        eval::<Dual<5>>,
    )
}

pub fn benchmark_inflation_spline_seasonality_ift_lpi(scale: usize) -> ComparisonRow {
    fn eval<T: Real>(x: [T; 5]) -> [T; 3] {
        let c = T::from_f64;
        let as_of = ql_time::Date::from_ymd(2025, 4, 15).unwrap();
        let dc = ql_time::DayCounter::Act365Fixed;
        let idx = ql_inflation::MonthlyCpiIndex::eu_hicpxt();
        let base_m = ql_inflation::cpi_month_offset(as_of, -3).unwrap();
        let avail_m = idx.availability_month(as_of).unwrap();
        let mut rows = Vec::new();
        let mut base_cpi = 100.0;
        for k in -24..=0 {
            let m = ql_inflation::cpi_month_offset(avail_m, k).unwrap();
            let lvl = 100.0 * (1.022_f64).powf((k + 24) as f64 / 12.0);
            if m == base_m {
                base_cpi = lvl;
            }
            rows.push((m, lvl));
        }
        let history = ql_inflation::MonthlyCpiHistory::try_new(&idx, rows).unwrap();
        let pillars = [0, 12, 36, 60]
            .into_iter()
            .map(|k| ql_inflation::cpi_month_offset(base_m, k).unwrap())
            .collect();
        let rates = vec![x[0], x[0] + c(0.001), x[0] + c(0.002), x[0] + c(0.003)];
        let zc = ql_inflation::MonthlyZeroCurve::new(
            ql_inflation::MonthlyZeroTerms {
                reference_date: as_of,
                base_month: base_m,
                base_cpi,
                clock: dc.clone(),
                seasonality: None,
                extrapolation: ql_inflation::MonthlyZeroExtrapolation::Flat,
            },
            pillars,
            rates,
        )
        .unwrap();
        let disc = ql_curves::FlatForwardCurve::new(as_of, x[1]);
        let mkt = ql_inflation::Jy3fMarket {
            as_of,
            zero_curve: &zc,
            seasonality: None,
            discount: &disc,
            discount_clock: &dc,
            dates: ql_curves::SwapValuationDates::at(as_of),
        };
        let model = ql_inflation::DatedJy3fModel::new(ql_inflation::Jy3fParams::from_constant(
            as_of,
            dc.clone(),
            ql_inflation::JarrowYildirimParams {
                a_nom: x[2],
                a_real: c(0.05),
                sigma_nom: c(0.008),
                sigma_real: c(0.006),
                sigma_cpi: x[3],
                rho_nom_real: c(0.50),
                rho_nom_cpi: c(-0.20),
                rho_real_cpi: x[4],
            },
        ))
        .unwrap();
        let eng = ql_inflation::AnalyticJy3fEngine::new(&model);
        let cal = std::sync::Arc::new(ql_time::BitsetCalendar::target());
        let sched = ql_time::ScheduleBuilder::new(
            ql_time::Date::from_ymd(2025, 4, 1).unwrap(),
            ql_time::Date::from_ymd(2028, 4, 1).unwrap(),
            ql_time::Period::Years(1),
            cal.clone(),
        )
        .convention(ql_time::BusinessDayConvention::Unadjusted)
        .termination_convention(ql_time::BusinessDayConvention::Unadjusted)
        .rule(ql_time::DateGenerationRule::Forward)
        .try_build()
        .unwrap();
        let pay = ql_curves::SwapPayment {
            calendar: &cal,
            convention: ql_time::BusinessDayConvention::Unadjusted,
            lag_business_days: 0,
        };
        let lpi = ql_inflation::DatedLpiSwap::from_schedule(
            &sched,
            ql_inflation::DatedLpiSwapTerms {
                index: idx.clone(),
                side: ql_inflation::InflationSwapSide::PayFixed,
                kind: ql_inflation::DatedLpiSwapKind::ZeroCoupon,
                notional: c(1_000.0),
                tenor: ql_time::Period::Years(1),
                day_counter: dc.clone(),
                lpi_payment: pay,
                fixed_payment: pay,
                observation_lag_months: 3,
                interpolation: ql_inflation::CpiInterpolation::Flat,
                floor_rate: T::zero(),
                cap_rate: c(0.05),
            },
        )
        .unwrap();
        let lpi_v = eng
            .price_lpi_swap_analytic(&lpi, &history, &mkt, c(0.025))
            .unwrap();
        let bond = ql_inflation::DatedFlooredInflationBond::from_schedule(
            &sched,
            ql_inflation::DatedCpiLegTerms {
                index: idx,
                tenor: ql_time::Period::Years(1),
                day_counter: dc.clone(),
                payment: pay,
                ex_coupon: None,
                observation_lag_months: 3,
                interpolation: ql_inflation::CpiInterpolation::Flat,
                base: ql_inflation::CpiCouponBase::ContractBaseDate(
                    ql_time::Date::from_ymd(2025, 4, 1).unwrap(),
                ),
                notionals: vec![c(100.0)],
                real_rates: vec![c(0.01)],
                gearings: vec![T::one()],
                spreads: vec![T::zero()],
                caps: vec![None],
                floors: vec![None],
                strike_mode: ql_inflation::CpiCouponStrikeMode::IndexRatio,
                redemption: ql_inflation::CpiLegRedemption::Full,
            },
            T::one(),
        )
        .unwrap();
        let bond_v = eng
            .price_floored_inflation_bond(&bond, &history, &mkt)
            .unwrap();
        [
            lpi_v.npv,
            bond_v.floored_bond_npv,
            bond_v.deflation_floor_npv,
        ]
    }
    let x0 = [0.023, 0.032, 0.04, 0.024, 0.30];
    let h = [1e-6; 5];
    run_dual_fd_comparison(
        "188_inflation_spline_seasonality_ift_lpi",
        "Dated 3F Jarrow-Yildirim floored linker & LPI swap 5-param central FD vs Dual<5> AD",
        batched_config(scale),
        1e-5,
        x0,
        h,
        eval::<f64>,
        eval::<Dual<5>>,
    )
}
