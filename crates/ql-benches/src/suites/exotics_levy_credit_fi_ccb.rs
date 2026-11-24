//! Quantitative benchmark suites 173–177 covering CTMC Parisian Schur reduction,
//! Lévy `BPROJ` circulant FFT occupation derivatives, inhomogeneous Double-$t$
//! arbitrage-free `ETL` base-correlation manifolds, Longstaff `DSR` Palmowski–Rolski
//! `CocoCat` bonds, and multi-venue Chinese convertible nonlinear HJB-PIDE valuation.

use crate::harness::{BenchConfig, ComparisonRow, configured_counts, run_comparison_ordered};
use ccb::{
    CcbJumpModel, ChinaVenueRegime, CreditSuitabilitySpec, CreditSuitabilityTier,
    DelistingCascadeSpec, NonlinearHjbSolverMode, RegimeDelistingLendingPideSpec,
    SecuritiesLendingFrictionSpec, ShortMarginTier, TargetedCbLockupRatchetSpec,
    solve_regime_delisting_lending_pide,
};
use ql_ad::{Dual, Dual2, Real};
use ql_credit::{
    BaseCorrelationCopulaKind, BaseTrancheMarketQuote, BespokeCdoTrancheSpec, CopulaCdoTrancheSpec,
    FactorCopulaFamily, InhomogeneousIssuerSpec, LossAggregationMethod, ProtectionSide,
    SurvivalProbabilityCurve, calibrate_arbitrage_free_etl_surface, price_bespoke_cdo_tranche,
    price_copula_cdo_tranche,
};
use ql_curves::DiscountCurve;
use ql_exotics::{
    CtmcEulerConfig, CtmcMarkovDynamics, CtmcParisianSide, CtmcParisianSpec, CtmcSolverMode,
    price_ctmc_parisian,
};
use ql_fixed_income::{
    CatIntensitySchedule, CatSeverityLaw, CocoCatCouponSchedule, ConversionPriceRule,
    IlCocoCatSpec, SeverityConvolutionMethod, price_il_cococat_bond,
};
use ql_instruments::OptionType;
use ql_levy::{
    KouJumpDiffusion, OccupationContractKind, ProjBarrierSide, ProjOccupationSpec, ProjSplineOrder,
    price_proj_occupation, price_proj_occupation_direct_toeplitz,
};
use ql_time::Date;
use std::f64::consts::TAU;
use std::hint::black_box;

// ============================================================================
// Suite 173: CTMC Parisian O(mn) Tridiagonal 2x2 Schur Reduction vs Dense LU
// ============================================================================

fn eval_ctmc_parisian_cev<T: Real>(
    shifts: [T; 4],
    grid_states: usize,
    solver_mode: CtmcSolverMode,
    euler: CtmcEulerConfig,
) -> T {
    let spec = CtmcParisianSpec {
        option_type: OptionType::Call,
        side: CtmcParisianSide::DownAndOut,
        spot: T::from_f64(96.0) + shifts[0],
        strike: T::from_f64(95.0),
        barrier: T::from_f64(88.0),
        rebate: T::from_f64(1.5),
        window_duration: T::from_f64(1.0 / 12.0),
        rate: T::from_f64(0.05) + shifts[3] * 0.01,
        div_yield: T::from_f64(0.01),
        expiry: T::one(),
        dynamics: CtmcMarkovDynamics::Cev {
            alpha: T::from_f64(1.15) + shifts[1] * 0.05,
            beta: T::from_f64(0.75) + shifts[2] * 0.05,
        },
        grid_states,
        solver_mode,
        euler,
    };
    price_ctmc_parisian(&spec)
        .expect("CTMC Parisian valuation")
        .price
}

pub fn benchmark_ctmc_parisian_schur(scale: usize) -> ComparisonRow {
    benchmark_ctmc_parisian_schur_ordered(scale, false)
}

pub fn benchmark_ctmc_parisian_schur_ordered(scale: usize, reversed: bool) -> ComparisonRow {
    let (grid_states, resolvent_steps, euler) = if scale >= 5 {
        (
            56,
            32,
            CtmcEulerConfig {
                damping_a: 16.5,
                euler_k1: 16,
                euler_k2: 16,
            },
        )
    } else {
        (
            16,
            16,
            CtmcEulerConfig {
                damping_a: 16.5,
                euler_k1: 6,
                euler_k2: 6,
            },
        )
    };
    let x0 = [0.0_f64; 4];
    let h = 1.0e-4;
    let (warmup_iters, samples) = configured_counts(2, 7);

    run_comparison_ordered(
        "173_ctmc_parisian_schur",
        "Dense Padé + complex LU CTMC Parisian central-FD Greeks vs O(mn) 2x2 tridiagonal Schur Dual4",
        BenchConfig {
            warmup_iters,
            samples,
            iters_per_sample: 1,
        },
        1.0e-4,
        reversed,
        || {
            let base = black_box(x0);
            let mut acc = eval_ctmc_parisian_cev(
                base,
                grid_states,
                CtmcSolverMode::DenseJumpDiffusion,
                euler,
            );
            for i in 0..4 {
                let mut up = base;
                let mut dn = base;
                up[i] += h;
                dn[i] -= h;
                let vp = eval_ctmc_parisian_cev(
                    up,
                    grid_states,
                    CtmcSolverMode::DenseJumpDiffusion,
                    euler,
                );
                let vm = eval_ctmc_parisian_cev(
                    dn,
                    grid_states,
                    CtmcSolverMode::DenseJumpDiffusion,
                    euler,
                );
                acc += (vp - vm) / (2.0 * h);
            }
            acc
        },
        || {
            let base = black_box(x0);
            let shifts: [Dual<4>; 4] = std::array::from_fn(|i| Dual::variable(base[i], i));
            let price = eval_ctmc_parisian_cev(
                shifts,
                grid_states,
                CtmcSolverMode::TridiagonalSchur { resolvent_steps },
                euler,
            );
            price.val + price.d.iter().sum::<f64>()
        },
    )
}

// ============================================================================
// Suite 174: Lévy BPROJ Circulant Radix-2 FFT vs Direct O(M Gamma K^2) Toeplitz
// ============================================================================

fn build_kou_parasian<T: Real>(
    shifts: [T; 4],
    grid_power: usize,
    monitoring_dates: usize,
    max_breach_steps: usize,
) -> (KouJumpDiffusion<T>, ProjOccupationSpec<T>) {
    let model = KouJumpDiffusion {
        sigma: T::from_f64(0.18) + shifts[1] * 0.02,
        lambda_j: T::from_f64(0.35) + shifts[2] * 0.05,
        p_up: T::from_f64(0.42),
        eta1: T::from_f64(7.5),
        eta2: T::from_f64(8.5),
    };
    let spec = ProjOccupationSpec {
        spot: T::from_f64(100.0) + shifts[0],
        strike: T::from_f64(102.0),
        barrier: T::from_f64(91.0),
        rate: T::from_f64(0.04) + shifts[3] * 0.01,
        div_yield: T::from_f64(0.01),
        expiry: T::from_f64(0.75),
        option_type: OptionType::Call,
        barrier_side: ProjBarrierSide::Down,
        contract_kind: OccupationContractKind::CumulativeParasian { max_breach_steps },
        knock_in: false,
        monitoring_dates,
        grid_power,
        spline_order: ProjSplineOrder::Cubic,
    };
    (model, spec)
}

pub fn benchmark_levy_bproj_aproj_exotics(scale: usize) -> ComparisonRow {
    benchmark_levy_bproj_aproj_exotics_ordered(scale, false)
}

pub fn benchmark_levy_bproj_aproj_exotics_ordered(scale: usize, reversed: bool) -> ComparisonRow {
    let (grid_power, monitoring_dates, max_breach_steps) =
        if scale >= 5 { (9, 5, 3) } else { (7, 2, 2) };
    let x0 = [0.0_f64; 4];
    let h = 1.0e-4;
    let (warmup_iters, samples) = configured_counts(2, 7);

    run_comparison_ordered(
        "174_levy_bproj_aproj_exotics",
        "Direct O(M Gamma K^2) Toeplitz BPROJ central-FD Greeks vs O(M Gamma K log K) circulant FFT Dual4",
        BenchConfig {
            warmup_iters,
            samples,
            iters_per_sample: 1,
        },
        1.0e-4,
        reversed,
        || {
            let base = black_box(x0);
            let (m0, s0) = build_kou_parasian(base, grid_power, monitoring_dates, max_breach_steps);
            let mut acc = price_proj_occupation_direct_toeplitz(&m0, &s0)
                .expect("direct Toeplitz BPROJ")
                .price;
            for i in 0..4 {
                let mut up = base;
                let mut dn = base;
                up[i] += h;
                dn[i] -= h;
                let (mp, sp) =
                    build_kou_parasian(up, grid_power, monitoring_dates, max_breach_steps);
                let (mm, sm) =
                    build_kou_parasian(dn, grid_power, monitoring_dates, max_breach_steps);
                let vp = price_proj_occupation_direct_toeplitz(&mp, &sp)
                    .expect("direct Toeplitz BPROJ up")
                    .price;
                let vm = price_proj_occupation_direct_toeplitz(&mm, &sm)
                    .expect("direct Toeplitz BPROJ down")
                    .price;
                acc += (vp - vm) / (2.0 * h);
            }
            acc
        },
        || {
            let base = black_box(x0);
            let shifts: [Dual<4>; 4] = std::array::from_fn(|i| Dual::variable(base[i], i));
            let (model, spec) =
                build_kou_parasian(shifts, grid_power, monitoring_dates, max_breach_steps);
            let out = price_proj_occupation(&model, &spec)
                .expect("circulant FFT BPROJ")
                .price;
            out.val + out.d.iter().sum::<f64>()
        },
    )
}

// ============================================================================
// Suite 175: Bespoke Double-t Copula Concave Hermite ETL IFT vs Bumped FD
// ============================================================================

struct BespokeEtlFixture {
    ref_date: Date,
    payment_times: Vec<f64>,
    discount_pillars: Vec<f64>,
    discount_dfs: Vec<f64>,
    index_weights: Vec<f64>,
    index_recoveries: Vec<f64>,
    index_hazards: Vec<f64>,
    bespoke_weights: Vec<f64>,
    bespoke_recoveries: Vec<f64>,
    bespoke_hazards: Vec<f64>,
    market_quotes: Vec<BaseTrancheMarketQuote<f64>>,
    copula_kind: BaseCorrelationCopulaKind,
    method: LossAggregationMethod,
}

impl BespokeEtlFixture {
    fn new(wide: bool) -> Self {
        let ref_date = Date::from_ymd(2025, 1, 15).expect("valid date");
        let (n_issuers, buckets, payment_times, detachments, target_rhos) = if wide {
            (
                2_usize,
                16_usize,
                vec![5.0],
                vec![0.05, 0.14],
                vec![0.16, 0.30],
            )
        } else {
            (2_usize, 4_usize, vec![5.0], vec![0.06], vec![0.20])
        };
        let discount_pillars = vec![0.5, 1.0, 2.5, 5.0];
        let discount_dfs: Vec<f64> = discount_pillars
            .iter()
            .map(|&t| (-0.03 * t).exp())
            .collect();
        let discount_f64 =
            DiscountCurve::new(ref_date, discount_pillars.clone(), discount_dfs.clone());

        let index_weights: Vec<f64> = (0..n_issuers)
            .map(|i| 0.85 + 0.30 * (i as f64) / (n_issuers.saturating_sub(1).max(1) as f64))
            .collect();
        let index_recoveries: Vec<f64> = (0..n_issuers)
            .map(|i| 0.34 + 0.08 * ((i * 3 + 1) % n_issuers) as f64 / (n_issuers as f64))
            .collect();
        let index_hazards: Vec<f64> = (0..n_issuers)
            .map(|i| 0.011 + 0.018 * ((i * 5 + 2) % n_issuers) as f64 / (n_issuers as f64))
            .collect();

        let bespoke_weights: Vec<f64> = (0..n_issuers)
            .map(|i| 0.80 + 0.40 * ((i * 7 + 1) % n_issuers) as f64 / (n_issuers as f64))
            .collect();
        let bespoke_recoveries: Vec<f64> = (0..n_issuers)
            .map(|i| 0.30 + 0.10 * ((i * 2 + 1) % n_issuers) as f64 / (n_issuers as f64))
            .collect();
        let bespoke_hazards: Vec<f64> = (0..n_issuers)
            .map(|i| 0.015 + 0.022 * ((i * 3 + 1) % n_issuers) as f64 / (n_issuers as f64))
            .collect();

        let idx_f64: Vec<InhomogeneousIssuerSpec<f64>> = (0..n_issuers)
            .map(|i| {
                InhomogeneousIssuerSpec::from_survival_curve(
                    index_weights[i],
                    index_recoveries[i],
                    SurvivalProbabilityCurve::new(ref_date, vec![5.0], vec![index_hazards[i]]),
                )
            })
            .collect();

        let (copula_kind, factor_copula_for_rho): (
            BaseCorrelationCopulaKind,
            fn(f64) -> FactorCopulaFamily<f64>,
        ) = if wide {
            (
                BaseCorrelationCopulaKind::DoubleT {
                    df_market: 5.0,
                    df_idiosyncratic: 6.0,
                },
                |rho| FactorCopulaFamily::DoubleT {
                    loadings: vec![rho.sqrt()],
                    df_market: 5.0,
                    df_idiosyncratic: 6.0,
                },
            )
        } else {
            (BaseCorrelationCopulaKind::Gaussian, |rho| {
                FactorCopulaFamily::Gaussian {
                    loadings: vec![rho.sqrt()],
                }
            })
        };
        let method = LossAggregationMethod::MeanPreservingBucketing { buckets };

        let mut market_quotes = Vec::with_capacity(detachments.len());
        let mut prev_prot = 0.0;
        let mut prev_ann = 0.0;
        let mut prev_k = 0.0;
        for (&k, &rho) in detachments.iter().zip(target_rhos.iter()) {
            let spec = CopulaCdoTrancheSpec {
                side: ProtectionSide::Buyer,
                notional: k,
                attachment: 0.0,
                detachment: k,
                running_spread: 0.01,
                upfront: 0.0,
                payment_times: payment_times.clone(),
                accrual_fractions: Vec::new(),
                settles_accrual: true,
            };
            let val = price_copula_cdo_tranche(
                &spec,
                &idx_f64,
                &factor_copula_for_rho(rho),
                method,
                &discount_f64,
            )
            .expect("synthesize arbitrage-free base tranche quote");
            let fair_s = (val.protection_leg_npv - prev_prot) / (val.risky_annuity - prev_ann);
            market_quotes.push(BaseTrancheMarketQuote {
                attachment: prev_k,
                detachment: k,
                running_spread: fair_s,
                upfront: 0.0,
            });
            prev_prot = val.protection_leg_npv;
            prev_ann = val.risky_annuity;
            prev_k = k;
        }

        Self {
            ref_date,
            payment_times,
            discount_pillars,
            discount_dfs,
            index_weights,
            index_recoveries,
            index_hazards,
            bespoke_weights,
            bespoke_recoveries,
            bespoke_hazards,
            market_quotes,
            copula_kind,
            method,
        }
    }

    fn eval_bespoke<T: Real>(&self, shifts: [T; 6]) -> T {
        let discount = DiscountCurve::new(
            self.ref_date,
            self.discount_pillars.clone(),
            self.discount_dfs.iter().map(|&d| T::from_f64(d)).collect(),
        );
        let n = self.index_hazards.len();
        let index_issuers: Vec<InhomogeneousIssuerSpec<T>> = (0..n)
            .map(|i| {
                let h_shift = if i % 2 == 0 {
                    shifts[2] * 0.002
                } else {
                    shifts[3] * 0.002
                };
                InhomogeneousIssuerSpec::from_survival_curve(
                    T::from_f64(self.index_weights[i]),
                    T::from_f64(self.index_recoveries[i]),
                    SurvivalProbabilityCurve::new(
                        self.ref_date,
                        vec![5.0],
                        vec![T::from_f64(self.index_hazards[i]) + h_shift],
                    ),
                )
            })
            .collect();

        let bespoke_issuers: Vec<InhomogeneousIssuerSpec<T>> = (0..n)
            .map(|i| {
                InhomogeneousIssuerSpec::from_survival_curve(
                    T::from_f64(self.bespoke_weights[i]),
                    T::from_f64(self.bespoke_recoveries[i]) + shifts[5] * 0.01,
                    SurvivalProbabilityCurve::new(
                        self.ref_date,
                        vec![5.0],
                        vec![T::from_f64(self.bespoke_hazards[i]) + shifts[4] * 0.002],
                    ),
                )
            })
            .collect();

        let mut quotes: Vec<BaseTrancheMarketQuote<T>> = self
            .market_quotes
            .iter()
            .map(|q| BaseTrancheMarketQuote {
                attachment: q.attachment,
                detachment: q.detachment,
                running_spread: T::from_f64(q.running_spread),
                upfront: T::from_f64(q.upfront),
            })
            .collect();
        quotes[0].running_spread += shifts[0] * 0.001;
        if let Some(q1) = quotes.get_mut(1) {
            q1.running_spread += shifts[1] * 0.001;
        } else {
            quotes[0].upfront += shifts[1] * 0.001;
        }

        let surface = calibrate_arbitrage_free_etl_surface(
            &quotes,
            &index_issuers,
            self.copula_kind,
            self.method,
            &discount,
            &self.payment_times,
            &[],
            true,
        )
        .expect("arbitrage-free ETL calibration");

        let tranche = BespokeCdoTrancheSpec {
            side: ProtectionSide::Buyer,
            notional: T::from_f64(100.0),
            attachment: 0.045,
            detachment: 0.095,
            running_spread: T::from_f64(0.02),
            upfront: T::zero(),
            el_ratio_exponent_gamma: T::one(),
            payment_times: self.payment_times.clone(),
            accrual_fractions: Vec::new(),
            settles_accrual: true,
        };
        price_bespoke_cdo_tranche(&tranche, &bespoke_issuers, &surface, &discount)
            .expect("bespoke CDO tranche valuation")
            .npv
    }
}

pub fn benchmark_bespoke_copula_concave_etl(scale: usize) -> ComparisonRow {
    benchmark_bespoke_copula_concave_etl_ordered(scale, false)
}

pub fn benchmark_bespoke_copula_concave_etl_ordered(scale: usize, reversed: bool) -> ComparisonRow {
    let fixture = BespokeEtlFixture::new(scale >= 5);
    let x0 = [0.0_f64; 6];
    let h = 1.0e-4;
    let (warmup_iters, samples) = configured_counts(2, 7);

    run_comparison_ordered(
        "175_bespoke_copula_concave_etl",
        "Bumped-recalibration Double-t bespoke CDO tranche sensitivities vs IFT concave Hermite ETL Dual6",
        BenchConfig {
            warmup_iters,
            samples,
            iters_per_sample: 1,
        },
        5.0e-3,
        reversed,
        || {
            let base = black_box(x0);
            let mut acc = fixture.eval_bespoke(base);
            for i in 0..6 {
                let mut up = base;
                let mut dn = base;
                up[i] += h;
                dn[i] -= h;
                let vp = fixture.eval_bespoke(up);
                let vm = fixture.eval_bespoke(dn);
                acc += (vp - vm) / (2.0 * h);
            }
            acc
        },
        || {
            let base = black_box(x0);
            let shifts: [Dual<6>; 6] = std::array::from_fn(|i| Dual::variable(base[i], i));
            let npv = fixture.eval_bespoke(shifts);
            npv.val + npv.d.iter().sum::<f64>()
        },
    )
}

// ============================================================================
// Suite 176: Index-Linked CocoCat DSR + Damped-FFT Palmowski–Rolski Dual2<6>
// ============================================================================

fn eval_cococat_dsr<T: Real>(
    shifts: [T; 6],
    convolution_method: SeverityConvolutionMethod,
    time_quadrature_nodes: usize,
) -> T {
    let spec = IlCocoCatSpec {
        face_value: T::from_f64(100.0),
        maturity: T::from_f64(3.0),
        coupons: CocoCatCouponSchedule::DiscreteFloatingSpread {
            spread: T::from_f64(0.045),
            payment_times: vec![0.5, 1.0, 1.5, 2.0, 2.5, 3.0],
        },
        r0: T::from_f64(0.030) + shifts[0] * 0.01,
        theta_r: T::from_f64(0.085),
        sigma_r: T::from_f64(0.055) + shifts[2] * 0.01,
        spot: T::from_f64(12.0) + shifts[1],
        sigma_s: T::from_f64(0.22) + shifts[3] * 0.02,
        rho: T::from_f64(-0.35),
        alpha_dilution: T::from_f64(0.10) + shifts[5] * 0.01,
        intensity: CatIntensitySchedule::SeasonalTrend {
            base: T::from_f64(1.30) + shifts[4] * 0.10,
            trend: T::from_f64(0.04),
            amplitude: T::from_f64(0.30),
            phase: T::from_f64(0.35),
            frequency: T::from_f64(TAU),
        },
        severity: CatSeverityLaw::Gamma {
            shape: T::from_f64(2.4),
            rate: T::from_f64(1.2),
        },
        trigger_threshold: T::from_f64(4.5),
        conversion_fraction: T::from_f64(0.65),
        write_down_recovery: T::from_f64(0.10),
        conversion_rule: ConversionPriceRule::SpotPower {
            strike_coeff: T::from_f64(2.2),
            nu: T::from_f64(0.55),
        },
        convolution_method,
        time_quadrature_nodes,
    };
    price_il_cococat_bond(&spec)
        .expect("CocoCat valuation")
        .total_price
}

pub fn benchmark_il_cococat_dsr_fft(scale: usize) -> ComparisonRow {
    benchmark_il_cococat_dsr_fft_ordered(scale, false)
}

pub fn benchmark_il_cococat_dsr_fft_ordered(scale: usize, reversed: bool) -> ComparisonRow {
    let (grid_power, time_quadrature_nodes) = if scale >= 5 { (11, 48) } else { (8, 16) };
    let fft_method = SeverityConvolutionMethod::DampedFft { grid_power };
    let x0 = [0.0_f64; 6];
    let h = 5.0e-4;
    let (warmup_iters, samples) = configured_counts(2, 7);

    run_comparison_ordered(
        "176_il_cococat_dsr_fft",
        "13 bumped Damped-FFT Longstaff DSR CocoCat evaluations vs single-pass Palmowski–Rolski Dual2<6>",
        BenchConfig {
            warmup_iters,
            samples,
            iters_per_sample: 1,
        },
        1.0e-4,
        reversed,
        || {
            let base = black_box(x0);
            let v0 = eval_cococat_dsr(base, fft_method, time_quadrature_nodes);
            let mut acc = v0;
            for i in 0..6 {
                let mut up = base;
                let mut dn = base;
                up[i] += h;
                dn[i] -= h;
                let vp = eval_cococat_dsr(up, fft_method, time_quadrature_nodes);
                let vm = eval_cococat_dsr(dn, fft_method, time_quadrature_nodes);
                acc += (vp - vm) / (2.0 * h) + (vp - 2.0 * v0 + vm) / (h * h);
            }
            acc
        },
        || {
            let base = black_box(x0);
            let shifts: [Dual2<6>; 6] = std::array::from_fn(|i| Dual2::variable(base[i], i));
            let p = eval_cococat_dsr(
                shifts,
                SeverityConvolutionMethod::Auto,
                time_quadrature_nodes,
            );
            p.val + p.d1.iter().sum::<f64>() + (0..6).map(|i| p.d2[i][i]).sum::<f64>()
        },
    )
}

// ============================================================================
// Suite 177: Multi-Venue CCB Regime-Delisting-Lending Nonlinear HJB-PIDE
// ============================================================================

fn build_ccb_regime_spec(
    wide: bool,
    solver_mode: NonlinearHjbSolverMode,
    compute_greeks: bool,
) -> RegimeDelistingLendingPideSpec {
    let (spot_grid_nodes, trading_days, max_consecutive_days, jump_quadrature_nodes, rannacher) =
        if wide {
            (45, 8, 3, 11, 2)
        } else {
            (31, 2, 2, 5, 1)
        };
    RegimeDelistingLendingPideSpec {
        spot: 10.35,
        maturity: 0.75,
        par_value: 100.0,
        redemption_value: 106.0,
        initial_conversion_price: 10.0,
        coupon_rate: 0.015,
        coupon_schedule: vec![(0.50, 1.2)],
        risk_free_rate: 0.022,
        rate_curve_knots: Vec::new(),
        dividend_yield: 0.008,
        base_volatility: 0.30,
        jump_model: Some(CcbJumpModel::Kou {
            lambda: 1.2,
            p_up: 0.45,
            eta_up: 8.0,
            eta_down: 6.0,
        }),
        jump_quadrature_nodes,
        initial_venue: ChinaVenueRegime::Bse,
        initial_rating: CreditSuitabilityTier::Aa,
        initial_parisian_days: 0,
        enable_all_ratings: false,
        soft_call_price: Some(100.5),
        soft_call_trigger_ratio: 1.30,
        soft_call_start_time: 0.25,
        conditional_put_price: Some(100.2),
        conditional_put_trigger_ratio: 0.70,
        conditional_put_start_time: 0.25,
        credit_reference_spot: Some(10.0),
        credit: CreditSuitabilitySpec {
            spot_hazard_elasticity: 0.0,
            ..CreditSuitabilitySpec::default()
        },
        lending: SecuritiesLendingFrictionSpec {
            base_borrow_fee: 0.030,
            borrow_fee_knots: Vec::new(),
            venue_borrow_multipliers: [1.0, 1.1, 1.25, 1.5, 1.0],
            margin_tier: ShortMarginTier::PrivateStrategy120Pct,
            enforce_post_july_2024_margin: true,
            funding_rebate_spread: 0.018,
            recall_hazard: 0.25,
            venue_buyin_slippage: [0.025, 0.030, 0.040, 0.050, 0.0],
            gap_risk_aversion: 6.0,
            settlement_lag_years: 1.0 / 252.0,
            unhedged_equity_risk_premium: 0.22,
        },
        lockup_ratchet: TargetedCbLockupRatchetSpec {
            lockup_end_time: 0.25,
            ..TargetedCbLockupRatchetSpec::default()
        },
        delisting: DelistingCascadeSpec {
            face_value_threshold: 1.00,
            market_cap_threshold: None,
            total_shares_outstanding: None,
            max_consecutive_days,
            st_transition_spot: Some(2.60),
            st_daily_transition_prob: 0.25,
            neeq_recovery_rate: 0.25,
            neeq_equity_beta: 0.30,
        },
        solver_mode,
        spot_grid_nodes,
        trading_days,
        rannacher_steps: rannacher,
        policy_tolerance: 1.0e-11,
        max_nonlinear_iterations: 450,
        compute_greeks,
    }
}

pub fn benchmark_ccb_regime_delisting_lending_pide(scale: usize) -> ComparisonRow {
    benchmark_ccb_regime_delisting_lending_pide_ordered(scale, false)
}

pub fn benchmark_ccb_regime_delisting_lending_pide_ordered(
    scale: usize,
    reversed: bool,
) -> ComparisonRow {
    let wide = scale >= 5;
    let base_picard = build_ccb_regime_spec(wide, NonlinearHjbSolverMode::PicardFixedPoint, false);
    let howard_spec =
        build_ccb_regime_spec(wide, NonlinearHjbSolverMode::HowardPolicyIteration, true);
    let (warmup_iters, samples) = configured_counts(2, 7);

    run_comparison_ordered(
        "177_ccb_regime_delisting_lending_pide",
        "Picard fixed-point + bumped-FD CCB regime/delisting/lending PIDE vs Howard policy iteration + active-policy tangent Greeks",
        BenchConfig {
            warmup_iters,
            samples,
            iters_per_sample: 1,
        },
        5.0e-3,
        reversed,
        || {
            let mut spec = black_box(base_picard.clone());
            let v0 = solve_regime_delisting_lending_pide(&spec)
                .expect("Picard base solve")
                .value;

            let eps_s = 1.0e-4 * spec.spot;
            spec.spot = base_picard.spot + eps_s;
            let v_s_up = solve_regime_delisting_lending_pide(&spec)
                .expect("Picard spot up")
                .value;
            spec.spot = base_picard.spot - eps_s;
            let v_s_dn = solve_regime_delisting_lending_pide(&spec)
                .expect("Picard spot down")
                .value;
            spec.spot = base_picard.spot;
            let fd_delta = (v_s_up - v_s_dn) / (2.0 * eps_s);
            let fd_gamma = (v_s_up - 2.0 * v0 + v_s_dn) / (eps_s * eps_s);

            let eps_q = 1.0e-5;
            spec.lending.base_borrow_fee = base_picard.lending.base_borrow_fee + eps_q;
            let v_q_up = solve_regime_delisting_lending_pide(&spec)
                .expect("Picard borrow up")
                .value;
            spec.lending.base_borrow_fee = base_picard.lending.base_borrow_fee - eps_q;
            let v_q_dn = solve_regime_delisting_lending_pide(&spec)
                .expect("Picard borrow down")
                .value;
            spec.lending.base_borrow_fee = base_picard.lending.base_borrow_fee;
            let fd_borrow_dv01 = (v_q_up - v_q_dn) / (2.0 * eps_q) * 1.0e-4;

            let eps_rec = 1.0e-5;
            spec.lending.recall_hazard = base_picard.lending.recall_hazard + eps_rec;
            let v_r_up = solve_regime_delisting_lending_pide(&spec)
                .expect("Picard recall up")
                .value;
            spec.lending.recall_hazard = base_picard.lending.recall_hazard - eps_rec;
            let v_r_dn = solve_regime_delisting_lending_pide(&spec)
                .expect("Picard recall down")
                .value;
            spec.lending.recall_hazard = base_picard.lending.recall_hazard;
            let fd_recall = (v_r_up - v_r_dn) / (2.0 * eps_rec);

            let eps_h = 1.0e-5;
            for h_slot in &mut spec.credit.tier_hazard_rates {
                *h_slot += eps_h;
            }
            let v_h_up = solve_regime_delisting_lending_pide(&spec)
                .expect("Picard hazard up")
                .value;
            spec.credit.tier_hazard_rates = base_picard.credit.tier_hazard_rates;
            for h_slot in &mut spec.credit.tier_hazard_rates {
                *h_slot -= eps_h;
            }
            let v_h_dn = solve_regime_delisting_lending_pide(&spec)
                .expect("Picard hazard down")
                .value;
            let fd_cs01 = (v_h_up - v_h_dn) / (2.0 * eps_h) * 1.0e-4;

            v0 + fd_delta + fd_gamma + fd_borrow_dv01 + fd_recall + fd_cs01
        },
        || {
            let spec = black_box(&howard_spec);
            let rep = solve_regime_delisting_lending_pide(spec).expect("Howard + tangent solve");
            let g = rep.greeks;
            rep.value
                + g.delta
                + g.gamma
                + g.borrow_fee_dv01
                + g.recall_hazard_sensitivity
                + g.credit_spread_cs01
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::harness::with_config_override;

    #[test]
    fn compact_suites_173_to_177_pass_symmetric_parity() {
        for reversed in [false, true] {
            let r173 =
                with_config_override(0, 1, || benchmark_ctmc_parisian_schur_ordered(1, reversed));
            assert_eq!(r173.id, "173_ctmc_parisian_schur");
            assert!(r173.parity_ok && r173.parity_diff <= 1.0e-4);

            let r174 = with_config_override(0, 1, || {
                benchmark_levy_bproj_aproj_exotics_ordered(1, reversed)
            });
            assert_eq!(r174.id, "174_levy_bproj_aproj_exotics");
            assert!(r174.parity_ok && r174.parity_diff <= 1.0e-4);

            let r175 = with_config_override(0, 1, || {
                benchmark_bespoke_copula_concave_etl_ordered(1, reversed)
            });
            assert_eq!(r175.id, "175_bespoke_copula_concave_etl");
            assert!(r175.parity_ok && r175.parity_diff <= 5.0e-3);

            let r176 =
                with_config_override(0, 1, || benchmark_il_cococat_dsr_fft_ordered(1, reversed));
            assert_eq!(r176.id, "176_il_cococat_dsr_fft");
            assert!(r176.parity_ok && r176.parity_diff <= 1.0e-4);

            let r177 = with_config_override(0, 1, || {
                benchmark_ccb_regime_delisting_lending_pide_ordered(1, reversed)
            });
            assert_eq!(r177.id, "177_ccb_regime_delisting_lending_pide");
            assert!(r177.parity_ok && r177.parity_diff <= 5.0e-3);
        }
    }
}
