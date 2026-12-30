use super::macros_and_helpers::{config, date, def_dual4_benchmark, dual4_variables};
use crate::harness::{
    ComparisonRow, max_abs_diff, patch_row_parity, run_comparison, run_components_ordered,
};
use ql_ad::{Dual, Dual2, Real, TapeVar};
use ql_credit::{
    BaseCorrelationTrancheQuote, CalibratedCreditCurve, CdsQuote, CreditDefaultSwap, IsdaCdsEngine,
    ProtectionSide, SurvivalProbabilityCurve, asb_recursive_expected_tranche_loss,
    price_mezzanine_tranche_base_correlation, try_bootstrap_base_correlation_curve,
};
use ql_curves::{
    CalibratedCurveSystem, DiscountCurve, FlatForwardCurve, MonotoneConvexZeroCurve,
    SingleCurveHelper, YieldTermStructure,
};
use ql_dml::{cholesky_lower, price_correlated_basket_call_aad};
use ql_exotics::{
    BarrierOptionSpec, BarrierType, ExcursionClockKind, MonitoringFrequency,
    ParisianBarrierOptionSpec, price_barrier_option, price_parisian_option_mc_ad,
};
use ql_fixed_income::{
    CmoTrancheSpec, CmoWaterfallSpec, SpecifiedPoolMbsSpec, TbaDollarRollSpec,
    analyze_tba_dollar_roll, price_cmo_waterfall, price_specified_pool_mbs,
};
use ql_fx::{CalibratedXccsCurve, ConstNotionalXccs, FxSmileQuote, FxVannaVolgaSmile, XccsQuote};
use ql_inflation::{
    JarrowYildirimParams, YoYInflationCapFloor, YoYInflationCapFloorType, ZeroInflationCurve,
    price_yoy_capfloor_jarrow_yildirim,
};
use ql_instruments::{FixedRateLeg, OptionType, ResolvedCouponLeg};
use ql_levy::{VarianceGamma, cos_levy_price_strip};
use ql_mc::{GbmSoaSimulator, PhiloxRng, price_asian_arithmetic_rqmc};
use ql_models::{
    Bergomi2FParams, HestonParams, HullWhite1F, QuadraticRoughHestonParams,
    bergomi_2f_implied_vol_bg, heston_cos_price, qrh_implied_vol_expansion,
};
use ql_portfolio::{
    BoxConstrainedMarkowitzSpec, MarketSnapshot, NestedClusteredOptimizationSpec, PortfolioDag,
    PortfolioTrade, box_constrained_markowitz_weights, conditional_drawdown_at_risk,
    entropic_value_at_risk, factor_risk_attribution, gerber_covariance_matrix,
    nested_clustered_optimization_weights, risk_budgeting_weights,
};
use ql_rates::{
    CheyetteSwaptionSpec, RfrCapletSpec, RfrRateType, price_cheyette_swaption_markov_projection,
    willems_backward_sabr_caplet_price, willems_backward_sabr_caplet_strip,
};
use ql_scripting::{BytecodeProgram, ScriptMcEngine, ScriptedProduct};
use ql_time::{BitsetCalendar, Date, DayCounter, Frequency};
use ql_vol::{
    AdSabrSmile, CalibratedSabrSmile, SmileStrikeQuote, black76_undiscounted, implied_black_vol,
    implied_black_vol_dual2,
};
use ql_xva::{NettingSetSwap, compute_bruteforce_dim_and_mva, compute_chebyshev_dim_and_mva};
use std::sync::Arc;

type ScalarBasketPricer = Arc<dyn Fn(&[Vec<f64>]) -> f64 + Send + Sync>;

pub(super) fn benchmark_calendar(scale: usize) -> ComparisonRow {
    let cal = BitsetCalendar::us_nyse();
    let anchor = date(2020, 1, 1);
    let ranges = (0..64)
        .map(|i| {
            let start = anchor.add_days(i * 90);
            let end = start.add_days(365 * (1 + i % 30));
            (start, end)
        })
        .collect::<Vec<_>>();
    run_components_ordered(
        "01_calendar_popcnt",
        "day-by-day holidays vs. packed POPCNT calendar",
        config(scale),
        0.0,
        false,
        |marks| {
            let mut total = 0i64;
            for &(a, b) in &ranges {
                let mut count = 0;
                for serial in a.days()..b.days() {
                    if cal.is_business_day(Date::from_days(serial)) {
                        count += 1;
                    }
                }
                marks.push(count as f64);
                total += count;
            }
            total as f64
        },
        |marks| {
            ranges
                .iter()
                .map(|&(a, b)| cal.business_days_between(a, b) as i64)
                .inspect(|&count| marks.push(count as f64))
                .sum::<i64>() as f64
        },
    )
}

#[derive(Clone)]
struct BoxedCashflow {
    notional: f64,
    year_fraction: f64,
    rate: f64,
    time: f64,
}
trait BoxedCf {
    fn pv(&self, yield_rate: f64) -> f64;
}
impl BoxedCf for BoxedCashflow {
    fn pv(&self, yield_rate: f64) -> f64 {
        self.notional * self.year_fraction * self.rate * (-yield_rate * self.time).exp()
    }
}

fn make_fixed_leg() -> ResolvedCouponLeg {
    let ref_date = date(2024, 1, 1);
    let mut leg = ResolvedCouponLeg {
        day_counter: Some(DayCounter::Act365Fixed),
        ..Default::default()
    };
    for i in 0..200 {
        let start = ref_date.add_days(i * 91);
        let end = ref_date.add_days((i + 1) * 91);
        // The kernel compares synthetic quarter-year cash flows on both paths.
        let yf = 0.25;
        let t = (i + 1) as f64 * 0.25;
        leg.payment_times.push(t);
        leg.year_fractions.push(yf);
        leg.notionals.push(1_000_000.0);
        leg.rates_or_spreads.push(0.035);
        leg.gearings.push(1.0);
        leg.payment_dates.push(end);
        leg.accrual_start_dates.push(start);
        leg.accrual_end_dates.push(end);
        leg.fixing_dates.push(start);
        leg.accrual_start_times.push(i as f64 * 0.25);
        leg.accrual_end_times.push(t);
    }
    leg
}

pub(super) fn benchmark_leg_simd(scale: usize) -> ComparisonRow {
    let leg = make_fixed_leg();
    let boxed: Vec<Box<dyn BoxedCf>> = (0..leg.len())
        .map(|i| {
            Box::new(BoxedCashflow {
                notional: leg.notionals[i],
                rate: leg.rates_or_spreads[i],
                year_fraction: leg.year_fractions[i],
                time: leg.payment_times[i],
            }) as Box<dyn BoxedCf>
        })
        .collect();
    let rates = (0..64)
        .map(|i| 0.02 + 0.0001 * (i % 11) as f64)
        .collect::<Vec<_>>();
    let sota_leg = FixedRateLeg::from_resolved(&leg);
    run_components_ordered(
        "02_leg_simd_soa",
        "boxed AoS virtual dispatch vs. contiguous SIMD SoA",
        config(scale),
        1e-6,
        false,
        |marks| {
            rates
                .iter()
                .map(|&r| {
                    boxed
                        .iter()
                        .map(|x| std::hint::black_box(x.as_ref()).pv(r))
                        .sum::<f64>()
                })
                .inspect(|&pv| marks.push(pv))
                .sum::<f64>()
        },
        |marks| {
            let values = sota_leg.npv_simd_flat_batch(&rates);
            marks.extend_from_slice(&values);
            values.into_iter().sum::<f64>()
        },
    )
}

fn make_curve_system(
    reference_date: Date,
    ois_quotes: [f64; 3],
    fwd_quotes: [f64; 3],
) -> CalibratedCurveSystem {
    let pillars = [1_i32, 2, 5];
    let ois = pillars
        .into_iter()
        .zip(ois_quotes)
        .map(|(years, quote)| ql_curves::OisSwapInstrument {
            start: reference_date,
            end: reference_date.add_days(365 * years),
            fixed_rate: quote,
            frequency: Frequency::Annual,
            day_counter: DayCounter::Act365Fixed,
        })
        .collect::<Vec<_>>();
    let fwd = pillars
        .into_iter()
        .zip(fwd_quotes)
        .map(|(years, quote)| ql_curves::IrsSwapInstrument {
            start: reference_date,
            end: reference_date.add_days(365 * years),
            fixed_rate: quote,
            frequency: Frequency::Annual,
            day_counter: DayCounter::Act365Fixed,
        })
        .collect::<Vec<_>>();
    let ois_refs = ois
        .iter()
        .map(|x| x as &dyn SingleCurveHelper)
        .collect::<Vec<_>>();
    CalibratedCurveSystem::from_multicurve_helpers(reference_date, &ois_refs, &fwd)
        .expect("benchmark curve calibration")
}

fn swap_book_value_f64(system: &CalibratedCurveSystem, count: usize) -> f64 {
    let ois = &system.curves[0];
    let fwd = &system.curves[1];
    (0..count)
        .map(|i| {
            let maturity: f64 = [1.0, 2.0, 5.0][i % 3];
            let fixed = 0.02 + 0.00025 * (i % 7) as f64;
            (1..=(maturity.round() as usize))
                .map(|m| {
                    let t = m as f64;
                    let fr = fwd.discount_factor(t - 1.0) / fwd.discount_factor(t) - 1.0;
                    (fr - fixed) * ois.discount_factor(t) * 1_000_000.0
                })
                .sum::<f64>()
        })
        .sum()
}

fn swap_book_value_ad(
    params: &[TapeVar<f64>],
    system: &CalibratedCurveSystem,
    count: usize,
) -> TapeVar<f64> {
    let ois = DiscountCurve::new(
        system.curves[0].reference_date,
        system.curves[0].times.clone(),
        params[..3].to_vec(),
    );
    let fwd = DiscountCurve::new(
        system.curves[1].reference_date,
        system.curves[1].times.clone(),
        params[3..].to_vec(),
    );
    let mut value = TapeVar::from_f64(0.0);
    for i in 0..count {
        let maturity: f64 = [1.0, 2.0, 5.0][i % 3];
        let fixed = 0.02 + 0.00025 * (i % 7) as f64;
        for m in 1..=maturity.round() as usize {
            let t = m as f64;
            let fr = fwd.discount_factor(t - 1.0) / fwd.discount_factor(t) - TapeVar::from_f64(1.0);
            value += (fr - fixed) * ois.discount_factor(t) * 1_000_000.0;
        }
    }
    value
}

pub(super) fn benchmark_multicurve(scale: usize) -> ComparisonRow {
    let reference_date = date(2024, 1, 1);
    let ois_quotes = [0.02, 0.021, 0.022];
    let fwd_quotes = [0.025, 0.026, 0.027];
    let system = Arc::new(make_curve_system(reference_date, ois_quotes, fwd_quotes));
    let h = 1e-5;
    let sota_system = system.clone();
    run_components_ordered(
        "03_multicurve_ift_dv01",
        "12 bump-and-rebootstrap valuations vs. cached IFT VJP",
        config(scale),
        5e-2,
        false,
        move |marks| {
            let mut out = 0.0;
            for j in 0..6 {
                let mut up_o = ois_quotes;
                let mut dn_o = ois_quotes;
                let mut up_f = fwd_quotes;
                let mut dn_f = fwd_quotes;
                if j < 3 {
                    up_o[j] += h;
                    dn_o[j] -= h;
                } else {
                    up_f[j - 3] += h;
                    dn_f[j - 3] -= h;
                }
                let up = make_curve_system(reference_date, up_o, up_f);
                let dn = make_curve_system(reference_date, dn_o, dn_f);
                let delta =
                    (swap_book_value_f64(&up, 10) - swap_book_value_f64(&dn, 10)) / (2.0 * h);
                marks.push(delta);
                out += delta;
            }
            out
        },
        move |marks| {
            let (_, dv) = sota_system
                .value_and_par_dv01(|params| swap_book_value_ad(params, &sota_system, 10));
            marks.extend_from_slice(&dv);
            dv.into_iter().sum()
        },
    )
}

fn implied_quotes() -> Vec<(f64, f64, f64, f64, bool)> {
    (0..32)
        .map(|i| {
            let forward = 100.0 + 0.25 * (i % 8) as f64;
            let strike = forward * (0.96 + 0.004 * (i % 11) as f64);
            let expiry = 0.75 + 0.125 * (i % 5) as f64;
            let vol = 0.18 + 0.002 * (i % 13) as f64;
            let call = i % 2 == 0;
            let price = black76_undiscounted(forward, strike, vol, expiry, call);
            (forward, strike, expiry, price, call)
        })
        .collect()
}

pub(super) fn benchmark_implied_vol(scale: usize) -> ComparisonRow {
    let quotes = implied_quotes();
    run_components_ordered(
        "04_implied_vol_ift_dual2",
        "nine Jäckel finite-difference solves vs. one Dual2 IFT solve",
        config(scale),
        1e-3,
        false,
        {
            let quotes = quotes.clone();
            move |marks| {
                quotes
                    .iter()
                    .map(|&(f, k, t, p, call)| {
                        let h = 1e-5;
                        let base = implied_black_vol(f, k, t, p, call).expect("implied vol");
                        let fp = implied_black_vol(f + h, k, t, p, call).unwrap();
                        let fm = implied_black_vol(f - h, k, t, p, call).unwrap();
                        let kp = implied_black_vol(f, k + h, t, p, call).unwrap();
                        let km = implied_black_vol(f, k - h, t, p, call).unwrap();
                        let tp = implied_black_vol(f, k, t + h, p, call).unwrap();
                        let tm = implied_black_vol(f, k, t - h, p, call).unwrap();
                        let pp = implied_black_vol(f, k, t, p + h, call).unwrap();
                        let pm = implied_black_vol(f, k, t, p - h, call).unwrap();
                        let d = [
                            (fp - fm) / (2.0 * h),
                            (kp - km) / (2.0 * h),
                            (tp - tm) / (2.0 * h),
                            (pp - pm) / (2.0 * h),
                        ];
                        let d2 = [
                            (fp - 2.0 * base + fm) / (h * h),
                            (kp - 2.0 * base + km) / (h * h),
                            (tp - 2.0 * base + tm) / (h * h),
                            (pp - 2.0 * base + pm) / (h * h),
                        ];
                        marks.push(base);
                        marks.extend(d);
                        marks.extend(d2);
                        base + d.into_iter().sum::<f64>() + d2.into_iter().sum::<f64>()
                    })
                    .sum::<f64>()
            }
        },
        {
            let quotes = quotes.clone();
            move |marks| {
                quotes
                    .iter()
                    .map(|&(f, k, t, p, call)| {
                        let x = implied_black_vol_dual2(
                            Dual2::<4>::variable(f, 0),
                            Dual2::<4>::variable(k, 1),
                            Dual2::<4>::variable(t, 2),
                            Dual2::<4>::variable(p, 3),
                            call,
                        )
                        .expect("implied vol dual");
                        marks.push(x.val);
                        marks.extend(x.d1);
                        marks.extend((0..4).map(|i| x.d2[i][i]));
                        x.val + x.d1.iter().sum::<f64>() + (0..4).map(|i| x.d2[i][i]).sum::<f64>()
                    })
                    .sum::<f64>()
            }
        },
    )
}

pub(super) fn benchmark_heston(scale: usize) -> ComparisonRow {
    let base = HestonParams {
        v0: 0.04,
        kappa: 1.5,
        theta: 0.04,
        sigma_v: 0.05,
        rho: -0.7,
    };
    let strikes = (0..16).map(|i| 98.0 + i as f64 * 0.25).collect::<Vec<_>>();
    let spot = 100.0;
    let rate = 0.03;
    let div = 0.0;
    let expiry = 1.0;
    run_components_ordered(
        "05_heston_cos_dual5",
        "ten central COS valuations vs. one Dual5 COS valuation",
        config(scale),
        1e-3,
        false,
        {
            let strikes = strikes.clone();
            move |marks| {
                strikes
                    .iter()
                    .map(|&k| {
                        let h = 1e-4;
                        let mut sum = 0.0;
                        for j in 0..5 {
                            let mut up = base;
                            let mut dn = base;
                            let values = [base.v0, base.kappa, base.theta, base.sigma_v, base.rho];
                            let mut uv = values;
                            let mut dv = values;
                            uv[j] += h;
                            dv[j] -= h;
                            up.v0 = uv[0];
                            up.kappa = uv[1];
                            up.theta = uv[2];
                            up.sigma_v = uv[3];
                            up.rho = uv[4];
                            dn.v0 = dv[0];
                            dn.kappa = dv[1];
                            dn.theta = dv[2];
                            dn.sigma_v = dv[3];
                            dn.rho = dv[4];
                            let vp =
                                heston_cos_price(spot, k, expiry, rate, div, &up, 128, 10.0, true);
                            let vm =
                                heston_cos_price(spot, k, expiry, rate, div, &dn, 128, 10.0, true);
                            let d = (vp - vm) / (2. * h);
                            marks.push(d);
                            sum += d;
                        }
                        sum
                    })
                    .sum()
            }
        },
        {
            let strikes = strikes.clone();
            move |marks| {
                let mut sum = 0.0;
                for &k in &strikes {
                    let p = HestonParams {
                        v0: Dual::<5>::variable(base.v0, 0),
                        kappa: Dual::<5>::variable(base.kappa, 1),
                        theta: Dual::<5>::variable(base.theta, 2),
                        sigma_v: Dual::<5>::variable(base.sigma_v, 3),
                        rho: Dual::<5>::variable(base.rho, 4),
                    };
                    let v = heston_cos_price(
                        Dual::from_value(spot),
                        Dual::from_value(k),
                        Dual::from_value(expiry),
                        Dual::from_value(rate),
                        Dual::from_value(div),
                        &p,
                        128,
                        10.0,
                        true,
                    );
                    marks.extend(v.d);
                    sum += v.d.iter().sum::<f64>();
                }
                sum
            }
        },
    )
}

fn scalar_gbm_price(
    market: (f64, f64, f64, f64, f64, f64),
    n_paths: usize,
    n_steps: usize,
    seed: u64,
) -> f64 {
    let (spot, vol, rate, div, expiry, strike) = market;
    let rng = PhiloxRng::new(seed);
    let steps = n_steps.max(1);
    let dt = expiry / steps as f64;
    let drift = (rate - div - 0.5 * vol * vol) * dt;
    let vol_dt = vol * dt.sqrt();
    let discount = (-rate * expiry).exp();
    let batches = n_paths.max(16).div_ceil(16);
    let mut sum = 0.0;
    for batch in 0..batches {
        let mut log_pos = [0.0; 8];
        let mut log_neg = [0.0; 8];
        for step in 0..steps {
            let base_path = (batch * 2) as u64;
            let z0 = rng.normal4(base_path, step as u32);
            let z1 = rng.normal4(base_path + 1, step as u32);
            let z = [z0[0], z0[1], z0[2], z0[3], z1[0], z1[1], z1[2], z1[3]];
            for lane in 0..8 {
                log_pos[lane] += drift + vol_dt * z[lane];
                log_neg[lane] += drift - vol_dt * z[lane];
            }
        }
        for lane in 0..8 {
            let s_pos = spot * libm::exp(log_pos[lane]);
            let s_neg = spot * libm::exp(log_neg[lane]);
            sum += ((s_pos - strike).max(0.0) + (s_neg - strike).max(0.0)) * (0.5 * discount);
        }
    }
    sum / (batches * 8) as f64
}

pub(super) fn benchmark_gbm(scale: usize) -> ComparisonRow {
    let n_paths = 2_048;
    let n_steps = 32;
    let simulator = GbmSoaSimulator::new(100.0, 0.2, 0.03, 0.0, 1.0, n_paths, n_steps, 11);
    let baseline_sim = simulator;
    let sota_sim = simulator;
    run_comparison(
        "06_gbm_mc_simd8",
        "scalar Philox path loop vs. 8-lane antithetic GBM",
        config(scale),
        1e-9,
        move || {
            scalar_gbm_price(
                (
                    baseline_sim.spot,
                    baseline_sim.vol,
                    baseline_sim.rate,
                    baseline_sim.div,
                    baseline_sim.expiry,
                    100.0,
                ),
                baseline_sim.n_paths,
                baseline_sim.n_steps,
                baseline_sim.seed,
            )
        },
        move || sota_sim.price_european(100.0, true).0,
    )
}

pub(super) fn benchmark_scripted(scale: usize) -> ComparisonRow {
    let program = BytecodeProgram::compile(&ScriptedProduct::autocallable(
        vec![0.25, 0.5, 0.75, 1.0],
        105.0,
        95.0,
        0.04,
        100.0,
        85.0,
        2.0,
    ));
    let engine = ScriptMcEngine {
        n_paths: 256,
        seed: 19,
    };
    let base = [100.0, 0.2, 0.03, 0.0];
    run_components_ordered(
        "07_scripted_autocall_fuzzy_aad",
        "nine scalar scripted MC valuations vs. one fuzzy-payoff Dual4 valuation",
        config(scale),
        1e-2,
        false,
        {
            let program = program.clone();
            move |marks| {
                let h = 1e-4;
                let base_value = engine.price_gbm(&program, base[0], base[1], base[2], base[3]);
                marks.push(std::hint::black_box(base_value));
                let mut sum = 0.0;
                for j in 0..4 {
                    let mut up = base;
                    let mut dn = base;
                    up[j] += h;
                    dn[j] -= h;
                    let vp = engine.price_gbm(&program, up[0], up[1], up[2], up[3]);
                    let vm = engine.price_gbm(&program, dn[0], dn[1], dn[2], dn[3]);
                    let d = (vp - vm) / (2. * h);
                    marks.push(d);
                    sum += d;
                }
                sum
            }
        },
        {
            let program = program.clone();
            move |marks| {
                let x = engine.price_gbm(
                    &program,
                    Dual::<4>::variable(base[0], 0),
                    Dual::<4>::variable(base[1], 1),
                    Dual::<4>::variable(base[2], 2),
                    Dual::<4>::variable(base[3], 3),
                );
                marks.push(x.val);
                marks.extend(x.d);
                x.d.iter().sum()
            }
        },
    )
}

fn portfolio_snapshot() -> MarketSnapshot {
    MarketSnapshot {
        ref_date: date(2024, 1, 1),
        ois_quotes: [0.02, 0.021, 0.022],
        fwd_quotes: [0.025, 0.026, 0.027],
        inflation_quotes: vec![("CPI".to_string(), 0.023)],
        heston_params: HestonParams {
            v0: 0.04,
            kappa: 1.5,
            theta: 0.04,
            sigma_v: 0.3,
            rho: -0.7,
        },
        eq_spot: 100.0,
        eq_vol: 0.2,
    }
}

fn portfolio_trades() -> Vec<PortfolioTrade> {
    let mut trades = Vec::with_capacity(244);
    for id in 0..240 {
        trades.push(PortfolioTrade::IrsSwap {
            id,
            notional: 1_000_000.0,
            fixed_rate: 0.02 + id as f64 * 0.00005,
            maturity_years: [5, 10, 20, 30][id % 4],
        });
    }
    for id in 240..244 {
        trades.push(PortfolioTrade::HestonEuropeanOption {
            id,
            strike: 90.0 + (id - 240) as f64 * 5.0,
            expiry: 1.0 + (id - 240) as f64 * 0.25,
            is_call: id % 2 == 0,
            notional: 1.0,
        });
    }
    trades
}

pub(super) fn benchmark_portfolio(scale: usize) -> ComparisonRow {
    let base = portfolio_snapshot();
    let trades = Arc::new(portfolio_trades());
    let mut ticked = base.clone();
    ticked.eq_spot = 101.5;
    let baseline_trades = trades.clone();
    let baseline_tick = ticked.clone();
    let mut warmed = PortfolioDag::new();
    warmed.evaluate_portfolio(&base, &trades);
    let mut sota_tick = ticked;
    let mut baseline_index = 0usize;
    let mut sota_index = 0usize;
    // Every tick changes the equity spot. Compare each book and its actual risk
    // buckets, including warmup, independently of the final timed checksum.
    let (mut full, mut incremental) = (Vec::new(), Vec::new());
    let mut row = run_comparison(
        "08_portfolio_dag_incremental",
        "full bootstrap/revaluation vs. content-addressed incremental DAG",
        config(scale),
        1e-9,
        || {
            let mut snapshot = baseline_tick.clone();
            snapshot.eq_spot = 101.5 + baseline_index as f64 * 1e-7;
            baseline_index += 1;
            let mut dag = PortfolioDag::new();
            let result = dag.evaluate_portfolio(&snapshot, &baseline_trades);
            full.extend([result.total_npv, result.total_eq_delta]);
            full.extend_from_slice(&result.total_par_dv01);
            result.total_npv + result.total_eq_delta
        },
        || {
            // A fresh equity snapshot each iteration forces the four equity trades
            // through the dirty subgraph while retaining the cached curves and
            // 240 fixed-income valuations.
            sota_tick.eq_spot = 101.5 + sota_index as f64 * 1e-7;
            sota_index += 1;
            let result = warmed.evaluate_portfolio(&sota_tick, &trades);
            incremental.extend([result.total_npv, result.total_eq_delta]);
            incremental.extend_from_slice(&result.total_par_dv01);
            result.total_npv + result.total_eq_delta
        },
    );
    let diff = max_abs_diff(row.id, &full, &incremental);
    patch_row_parity(&mut row, diff);
    row
}

pub(super) fn benchmark_credit(scale: usize) -> ComparisonRow {
    let ref_date = date(2024, 1, 1);
    let maturities = [1.0, 2.0, 3.0, 5.0, 10.0];
    let spreads = [0.01, 0.012, 0.014, 0.016, 0.018];
    let quotes: Vec<_> = maturities
        .iter()
        .zip(spreads)
        .map(|(&maturity_years, par_spread)| CdsQuote {
            maturity_years,
            par_spread,
        })
        .collect();
    let discount = DiscountCurve::new(
        ref_date,
        maturities.to_vec(),
        maturities.iter().map(|t| (-0.02 * t).exp()).collect(),
    );
    let base = CalibratedCreditCurve::bootstrap(ref_date, discount.clone(), 0.4, &quotes)
        .expect("credit calibration");
    let cds_times: Vec<Vec<f64>> = (0..10)
        .map(|i| {
            let maturity_quarters = ((i % 12) + 1) * 4;
            (1..=maturity_quarters).map(|j| j as f64 / 4.0).collect()
        })
        .collect();
    let portfolio: Vec<CreditDefaultSwap> = cds_times
        .iter()
        .enumerate()
        .map(|(i, times)| CreditDefaultSwap {
            side: ProtectionSide::Buyer,
            notional: 1_000_000.0,
            running_spread: 0.01 + 0.0005 * (i % 5) as f64,
            recovery_rate: 0.4,
            payment_times: times.clone(),
            accrual_fractions: vec![0.25; times.len()],
        })
        .collect();
    let portfolio_sota = portfolio.clone();
    let portfolio_value = |curve: &SurvivalProbabilityCurve<f64>| {
        let flat = FlatForwardCurve::new(ref_date, 0.02);
        portfolio
            .iter()
            .map(|cds| IsdaCdsEngine::price(cds, &flat, curve).npv)
            .sum::<f64>()
    };
    run_components_ordered(
        "09_credit_cds_ift_cs01",
        "ten bump-and-rebootstrap CDS strips vs. cached hazard IFT CS01",
        config(scale),
        1e-2,
        false,
        {
            let discount = discount.clone();
            move |marks| {
                let h = 1e-6;
                let mut sum = 0.0;
                for j in 0..quotes.len() {
                    let mut up = quotes.clone();
                    let mut down = quotes.clone();
                    up[j].par_spread += h;
                    down[j].par_spread -= h;
                    let cp = SurvivalProbabilityCurve::bootstrap_quotes(
                        ref_date,
                        discount.clone(),
                        0.4,
                        &up,
                    )
                    .unwrap();
                    let cm = SurvivalProbabilityCurve::bootstrap_quotes(
                        ref_date,
                        discount.clone(),
                        0.4,
                        &down,
                    )
                    .unwrap();
                    let d = (portfolio_value(&cp) - portfolio_value(&cm)) / (2. * h);
                    marks.push(d / 1_000_000.);
                    sum += d;
                }
                sum / 1_000_000.0
            }
        },
        {
            let base = base.clone();
            let portfolio = portfolio_sota.clone();
            move |marks| {
                let flat = FlatForwardCurve::new(ref_date, 0.02);
                let (_, cs01) = base.value_and_par_cs01_portfolio(&portfolio, &flat);
                marks.extend(cs01.iter().map(|x| *x / 1_000_000.));
                cs01.into_iter().sum::<f64>() / 1_000_000.0
            }
        },
    )
}

pub(super) fn benchmark_fx(scale: usize) -> ComparisonRow {
    let strikes: Vec<f64> = (0..32).map(|i| 80.0 + i as f64 * 1.25).collect();
    let base = FxSmileQuote {
        atm_vol: 0.10,
        rr_25d: 0.01,
        bf_25d: 0.005,
    };
    run_components_ordered(
        "10_fx_vanna_volga_dual3",
        "seven scalar FX smile quote bumps vs. one Dual3 smile pass",
        config(scale),
        1e-3,
        false,
        {
            let strikes = strikes.clone();
            move |marks| {
                let h = 1e-6;
                strikes
                    .iter()
                    .map(|&k| {
                        let base_smile = FxVannaVolgaSmile::new(100.0, 0.03, 0.01, 1.0, base);
                        let prices = |smile: &FxVannaVolgaSmile<f64>| {
                            [smile.implied_vol(k), smile.price_vanna_volga(k, true)]
                        };
                        let [iv, pv] = prices(&base_smile);
                        marks.extend([iv, pv]);
                        let mut total = iv + pv;
                        for j in 0..3 {
                            let mut up = base;
                            let mut down = base;
                            if j == 0 {
                                up.atm_vol += h;
                                down.atm_vol -= h;
                            }
                            if j == 1 {
                                up.rr_25d += h;
                                down.rr_25d -= h;
                            }
                            if j == 2 {
                                up.bf_25d += h;
                                down.bf_25d -= h;
                            }
                            let vp_smile = FxVannaVolgaSmile::new(100.0, 0.03, 0.01, 1.0, up);
                            let vm_smile = FxVannaVolgaSmile::new(100.0, 0.03, 0.01, 1.0, down);
                            let [ivp, pvp] = prices(&vp_smile);
                            let [ivm, pvm] = prices(&vm_smile);
                            marks.extend([(ivp - ivm) / (2. * h), (pvp - pvm) / (2. * h)]);
                            total += ((ivp + pvp) - (ivm + pvm)) / (2.0 * h);
                        }
                        total
                    })
                    .sum::<f64>()
            }
        },
        {
            let strikes = strikes.clone();
            move |marks| {
                strikes
                    .iter()
                    .map(|&k| {
                        let q = FxSmileQuote {
                            atm_vol: Dual::<3>::variable(base.atm_vol, 0),
                            rr_25d: Dual::<3>::variable(base.rr_25d, 1),
                            bf_25d: Dual::<3>::variable(base.bf_25d, 2),
                        };
                        let smile = FxVannaVolgaSmile::new(
                            Dual::from_f64(100.0),
                            Dual::from_f64(0.03),
                            Dual::from_f64(0.01),
                            Dual::from_f64(1.0),
                            q,
                        );
                        let iv = smile.implied_vol(Dual::from_f64(k));
                        let pv = smile.price_vanna_volga(Dual::from_f64(k), true);
                        marks.extend([iv.val, pv.val]);
                        for j in 0..3 {
                            marks.extend([iv.d[j], pv.d[j]])
                        }
                        iv.val + iv.d.iter().sum::<f64>() + pv.val + pv.d.iter().sum::<f64>()
                    })
                    .sum()
            }
        },
    )
}
pub(super) fn benchmark_cholesky_corr(scale: usize) -> ComparisonRow {
    let n = 12;
    let spots = vec![100.0; n];
    let vols = vec![0.2; n];
    let weights = vec![1.0 / n as f64; n];
    let mut corr = vec![vec![0.0; n]; n];
    for (i, row) in corr.iter_mut().enumerate() {
        for (j, value) in row.iter_mut().enumerate() {
            *value = if i == j { 1.0 } else { 0.35 };
        }
    }
    let upper_pairs: Vec<(usize, usize)> = (0..n)
        .flat_map(|i| ((i + 1)..n).map(move |j| (i, j)))
        .collect();
    let baseline_corr = corr.clone();
    let sota_corr = corr.clone();
    let spots_s = spots.clone();
    let vols_s = vols.clone();
    let weights_s = weights.clone();
    let scalar_price: ScalarBasketPricer = Arc::new(move |cm: &[Vec<f64>]| -> f64 {
        let l = cholesky_lower(cm).unwrap();
        let rng = PhiloxRng::new(31);
        let mut total = 0.0;
        for p in 0..256 {
            let u: Vec<f64> = (0..n).map(|i| rng.normal4(p as u64, i as u32)[0]).collect();
            let mut basket = 0.0;
            for i in 0..n {
                let z: f64 = (0..=i).map(|j| l[i][j] * u[j]).sum();
                let st = spots[i] * ((0.02 - 0.5 * vols[i] * vols[i]) + vols[i] * z).exp();
                basket += weights[i] * st;
            }
            total += (basket - 100.0).max(0.0) * (-0.02f64).exp();
        }
        total / 256.0
    });
    let scalar_up = scalar_price.clone();
    let scalar_down = scalar_price.clone();
    let upper_pairs_baseline = upper_pairs.clone();
    run_components_ordered(
        "11_capriotti_giles_cholesky_corr_aad",
        "66 central correlation differences vs. one adjoint Cholesky pass",
        config(scale),
        1e-4,
        false,
        move |marks| {
            let mut total = 0.;
            for &(i, j) in &upper_pairs_baseline {
                let mut up = baseline_corr.clone();
                let mut dn = baseline_corr.clone();
                up[i][j] += 1e-4;
                up[j][i] += 1e-4;
                dn[i][j] -= 1e-4;
                dn[j][i] -= 1e-4;
                let p = scalar_up(&up);
                let m = scalar_down(&dn);
                let d = (p - m) / 2e-4;
                marks.push(d);
                total += d;
            }
            total
        },
        move |marks| {
            let r = price_correlated_basket_call_aad(
                &spots_s, &vols_s, &weights_s, &sota_corr, 0.02, 1., 100., 256, 4, 1e-8, 31,
            )
            .unwrap();
            let mut sum = 0.0;
            for &(i, j) in &upper_pairs {
                let d = r.corr_sensitivities[i][j];
                marks.push(d);
                sum += d;
            }
            sum
        },
    )
}
pub(super) fn benchmark_dim_mva(scale: usize) -> ComparisonRow {
    let d = date(2024, 1, 1);
    let curve = FlatForwardCurve::new(d, 0.02);
    let model = HullWhite1F {
        a: 0.05,
        sigma: 0.01,
    };
    let swaps = (0..5)
        .map(|i| NettingSetSwap {
            notional: 1e6,
            fixed_rate: 0.02 + i as f64 * 0.0001,
            payment_times: (1..=10).map(|x| x as f64).collect(),
            accruals: vec![1.; 10],
            is_payer: i % 2 == 0,
        })
        .collect::<Vec<_>>();
    let times = (1..=12).map(|i| i as f64 * 5. / 12.).collect::<Vec<_>>();
    let record = |marks: &mut Vec<f64>, report: ql_xva::DimMvaReport| {
        assert_eq!(report.times, times);
        assert_eq!(report.eim_profile.len(), times.len());
        assert_eq!(report.pfe_im_95.len(), times.len());
        marks.extend_from_slice(&report.eim_profile);
        marks.extend_from_slice(&report.pfe_im_95);
        report.mva
    };
    run_components_ordered(
        "12_chebyshev_dynamic_simm_mva",
        "brute-force dynamic margin vs. Chebyshev model-space margin",
        config(scale),
        1e-3,
        false,
        |marks| {
            record(
                marks,
                compute_bruteforce_dim_and_mva(&model, &curve, &swaps, &times, 128, 6, 0.01, 13),
            )
        },
        |marks| {
            record(
                marks,
                compute_chebyshev_dim_and_mva(&model, &curve, &swaps, &times, 128, 6, 0.01, 13),
            )
        },
    )
}

fn barrier_benchmark_specs() -> Vec<BarrierOptionSpec<f64>> {
    let mut out = Vec::with_capacity(64);
    for &bt in &[
        BarrierType::DownIn,
        BarrierType::DownOut,
        BarrierType::UpIn,
        BarrierType::UpOut,
    ] {
        for &call in &[true, false] {
            for &k in &[90.0, 100.0, 110.0, 120.0] {
                for &h in &[95.0, 105.0] {
                    out.push(BarrierOptionSpec {
                        option_type: if call {
                            OptionType::Call
                        } else {
                            OptionType::Put
                        },
                        barrier_type: bt,
                        spot: 100.0,
                        strike: k,
                        barrier: h,
                        rebate: 0.0,
                        rate: 0.03,
                        div_yield: 0.01,
                        vol: 0.25,
                        expiry: 1.0,
                        monitoring: MonitoringFrequency::Discrete { observations: 12 },
                    });
                }
            }
        }
    }
    out
}

pub(super) fn benchmark_barrier_dual5(scale: usize) -> ComparisonRow {
    let specs = barrier_benchmark_specs();
    run_components_ordered(
        "13_reiner_rubinstein_barrier_dual5",
        "ten bumped barrier valuations vs. one Dual5 analytical pass",
        config(scale),
        1e-6,
        false,
        {
            let specs = specs.clone();
            move |marks| {
                let h = 7e-6;
                let mut total = 0.0;
                for s in &specs {
                    for j in 0..5 {
                        let mut up = *s;
                        let mut down = *s;
                        match j {
                            0 => {
                                up.spot += h;
                                down.spot -= h;
                            }
                            1 => {
                                up.vol += h;
                                down.vol -= h;
                            }
                            2 => {
                                up.rate += h;
                                down.rate -= h;
                            }
                            3 => {
                                up.div_yield += h;
                                down.div_yield -= h;
                            }
                            _ => {
                                up.expiry += h;
                                down.expiry -= h;
                            }
                        }
                        let d =
                            (price_barrier_option(&up) - price_barrier_option(&down)) / (2.0 * h);
                        marks.push(d);
                        total += d;
                    }
                }
                total
            }
        },
        {
            let specs = specs.clone();
            move |marks| {
                let mut total = 0.0;
                for s in &specs {
                    let d = BarrierOptionSpec {
                        option_type: s.option_type,
                        barrier_type: s.barrier_type,
                        spot: Dual::<5>::variable(s.spot, 0),
                        strike: Dual::from_value(s.strike),
                        barrier: Dual::from_value(s.barrier),
                        rebate: Dual::from_value(s.rebate),
                        rate: Dual::variable(s.rate, 2),
                        div_yield: Dual::variable(s.div_yield, 3),
                        vol: Dual::variable(s.vol, 1),
                        expiry: Dual::variable(s.expiry, 4),
                        monitoring: s.monitoring,
                    };
                    let x = price_barrier_option(&d);
                    marks.extend(x.d);
                    total += x.d.iter().sum::<f64>();
                }
                total
            }
        },
    )
}

pub(super) fn benchmark_rqmc(scale: usize) -> ComparisonRow {
    let times = (1..=16).map(|i| i as f64 / 16.0).collect::<Vec<_>>();
    let times_rqmc = times.clone();
    let rqmc = move || {
        price_asian_arithmetic_rqmc(
            100.0,
            100.0,
            0.03,
            0.0,
            0.2,
            &times_rqmc,
            1.0,
            true,
            256,
            4,
            17,
        )
        .0
    };
    let times_base = times;
    let baseline = move || {
        let rng = PhiloxRng::new(17);
        let mut sum = 0.0;
        for p in 0..16384u64 {
            let mut log_s = 100.0f64.ln();
            let mut prev = 0.0;
            let mut average = 0.0;
            for (j, &tm) in times_base.iter().enumerate() {
                let dt = tm - prev;
                let z = rng.normal4(p, j as u32)[0];
                log_s += (0.03 - 0.5 * 0.2 * 0.2) * dt + 0.2 * dt.sqrt() * z;
                average += log_s.exp();
                prev = tm;
            }
            sum += ((average / 16.0) - 100.0).max(0.0) * (-0.03f64).exp();
        }
        sum / 16384.0
    };
    run_comparison(
        "14_burley_owen_rqmc_variance_reduction",
        "Asian option with 16,384 Philox paths vs. 1,024 Burley–Owen Sobol antithetic pairs and Brownian bridge",
        config(scale),
        1.5e-2,
        baseline,
        rqmc,
    )
}

pub(super) fn benchmark_levy_cos(scale: usize) -> ComparisonRow {
    let strikes: Vec<f64> = (0..32).map(|i| 80.0 + i as f64 * 1.25).collect();
    let strikes_dual: Vec<Dual<5>> = strikes.iter().map(|&k| Dual::<5>::from_f64(k)).collect();
    let base = VarianceGamma {
        sigma: 0.18,
        nu: 0.20,
        theta: -0.10,
    };
    run_components_ordered(
        "15_levy_cos_vg_dual5",
        "finite-difference VG COS strip Greeks vs. one Dual5 COS pass",
        config(scale),
        1e-4,
        false,
        {
            let strikes = strikes.clone();
            move |marks| {
                let h = 1e-5;
                let mut total = 0.0;
                let params = [100.0, base.sigma, base.nu, base.theta, 0.03];
                let base_prices = cos_levy_price_strip(
                    &base,
                    params[0],
                    &strikes,
                    params[4],
                    0.0,
                    1.0,
                    OptionType::Call,
                    128,
                );
                marks.extend_from_slice(&base_prices);
                total += base_prices.iter().sum::<f64>();
                for j in 0..5 {
                    let mut up = params;
                    let mut down = params;
                    up[j] += h;
                    down[j] -= h;
                    let mup = VarianceGamma {
                        sigma: up[1],
                        nu: up[2],
                        theta: up[3],
                    };
                    let mdn = VarianceGamma {
                        sigma: down[1],
                        nu: down[2],
                        theta: down[3],
                    };
                    let vp = cos_levy_price_strip(
                        &mup,
                        up[0],
                        &strikes,
                        up[4],
                        0.0,
                        1.0,
                        OptionType::Call,
                        128,
                    );
                    let vm = cos_levy_price_strip(
                        &mdn,
                        down[0],
                        &strikes,
                        down[4],
                        0.0,
                        1.0,
                        OptionType::Call,
                        128,
                    );
                    assert_eq!(vp.len(), strikes.len());
                    assert_eq!(vm.len(), strikes.len());
                    for (p, m) in vp.iter().zip(vm.iter()) {
                        let d = (p - m) / (2. * h);
                        marks.push(d);
                        total += d;
                    }
                }
                total
            }
        },
        {
            move |marks| {
                let p = VarianceGamma {
                    sigma: Dual::<5>::variable(base.sigma, 1),
                    nu: Dual::<5>::variable(base.nu, 2),
                    theta: Dual::<5>::variable(base.theta, 3),
                };
                let prices = cos_levy_price_strip(
                    &p,
                    Dual::<5>::variable(100.0, 0),
                    &strikes_dual,
                    Dual::<5>::variable(0.03, 4),
                    Dual::<5>::zero(),
                    Dual::<5>::one(),
                    OptionType::Call,
                    128,
                );
                marks.extend(prices.iter().map(|x| x.val));
                for j in 0..5 {
                    marks.extend(prices.iter().map(|x| x.d[j]));
                }
                prices
                    .iter()
                    .map(|x| x.val() + x.d.iter().sum::<f64>())
                    .sum()
            }
        },
    )
}

pub(super) fn benchmark_cdo_recursion(scale: usize) -> ComparisonRow {
    let probs = (0..20)
        .map(|i| 0.015 + 0.0005 * (i % 5) as f64)
        .collect::<Vec<_>>();
    let units = vec![1usize; probs.len()];
    let base_corr = 0.25;
    run_components_ordered(
        "16_asb_cdo_tranche_recursion_dual",
        "eleven ASB loss recursions vs. one Dual5 tranche pass",
        config(scale),
        1e-6,
        false,
        {
            let probs = probs.clone();
            let units = units.clone();
            move |marks| {
                let h = 1e-5;
                let mut out = asb_recursive_expected_tranche_loss(
                    &probs,
                    &units,
                    1.0 / 20.0,
                    base_corr,
                    0.03,
                    0.07,
                );
                marks.push(out);
                for j in 0..5 {
                    let mut up = probs.clone();
                    let mut down = probs.clone();
                    let (corr_up, corr_down) = if j < 4 {
                        (base_corr, base_corr)
                    } else {
                        (base_corr + h, base_corr - h)
                    };
                    if j < 4 {
                        up[j] += h;
                        down[j] -= h;
                    }
                    let cp = asb_recursive_expected_tranche_loss(
                        &up,
                        &units,
                        1.0 / 20.0,
                        corr_up,
                        0.03,
                        0.07,
                    );
                    let cm = asb_recursive_expected_tranche_loss(
                        &down,
                        &units,
                        1.0 / 20.0,
                        corr_down,
                        0.03,
                        0.07,
                    );
                    let d = (cp - cm) / (2. * h);
                    marks.push(d);
                    out += d;
                }
                out
            }
        },
        {
            let probs = probs.clone();
            let units = units.clone();
            move |marks| {
                let mut p = Vec::with_capacity(probs.len());
                for (i, &q) in probs.iter().enumerate() {
                    p.push(if i < 4 {
                        Dual::<5>::variable(q, i)
                    } else {
                        Dual::<5>::from_f64(q)
                    });
                }
                let x = asb_recursive_expected_tranche_loss(
                    &p,
                    &units,
                    Dual::<5>::from_f64(1.0 / 20.0),
                    Dual::<5>::variable(base_corr, 4),
                    Dual::<5>::from_f64(0.03),
                    Dual::<5>::from_f64(0.07),
                );
                marks.push(x.val);
                marks.extend(x.d);
                x.val + x.d.iter().sum::<f64>()
            }
        },
    )
}

// Keep the scalar order of values followed by one complete strip per input.
fn record_dual_rows<const N: usize>(marks: &mut Vec<f64>, rows: &[Dual<N>]) {
    marks.extend(rows.iter().map(|x| x.val));
    for lane in 0..N {
        marks.extend(rows.iter().map(|x| x.d[lane]));
    }
}

pub(super) fn benchmark_rfr_sabr(scale: usize) -> ComparisonRow {
    fn caplet<T: Real>(forward_rate: T, strike: T) -> RfrCapletSpec<T> {
        RfrCapletSpec {
            notional: T::one(),
            forward_rate,
            strike,
            tau_0: T::from_f64(0.5),
            tau_1: T::one(),
            accrual_fraction: T::from_f64(0.5),
            discount_tau_1: T::from_f64(0.98),
            is_caplet: true,
            rate_type: RfrRateType::BackwardLooking,
        }
    }
    let strikes: [f64; 32] = std::array::from_fn(|i| 0.02 + 0.06 * i as f64 / 31.);
    let strikes_dual = strikes.map(Dual::<4>::from_value);
    let params = [0.045, 0.08, -0.35, 0.45];
    let price = |[forward, alpha, rho, nu]: [f64; 4]| {
        strikes.map(|k| {
            willems_backward_sabr_caplet_price(&caplet(forward, k), alpha, 0.5, rho, nu, 1.)
        })
    };
    run_components_ordered(
        "17_rfr_sabr_caplet_strip_dual4",
        "scalar RFR SABR strip bumps vs Dual4 effective-SABR strip",
        config(scale),
        1e-4,
        false,
        |marks| {
            let h = 1e-5;
            let base = price(params);
            marks.extend_from_slice(&base);
            let mut out = base.iter().sum::<f64>();
            for j in 0..4 {
                let mut up = params;
                let mut dn = params;
                up[j] += h;
                dn[j] -= h;
                let (u, d) = (price(up), price(dn));
                marks.extend(u.iter().zip(&d).map(|(p, m)| (p - m) / (2. * h)));
                out += (u.iter().sum::<f64>() - d.iter().sum::<f64>()) / (2. * h);
            }
            out
        },
        |marks| {
            let [forward, alpha, rho, nu] = std::array::from_fn(|i| Dual::variable(params[i], i));
            let prices = willems_backward_sabr_caplet_strip(
                &caplet(forward, Dual::from_value(0.04)),
                &strikes_dual,
                alpha,
                Dual::from_value(0.5),
                rho,
                nu,
                Dual::one(),
            );
            record_dual_rows(marks, &prices);
            prices.iter().map(|x| x.val + x.d.iter().sum::<f64>()).sum()
        },
    )
}

pub(super) fn benchmark_xccs(scale: usize) -> ComparisonRow {
    let d = date(2024, 1, 1);
    let times = (1..=10).map(|x| x as f64).collect::<Vec<_>>();
    let dom = DiscountCurve::new(
        d,
        times.clone(),
        times.iter().map(|t| (-0.02 * t).exp()).collect(),
    );
    let frc = DiscountCurve::new(
        d,
        times.clone(),
        times.iter().map(|t| (-0.03 * t).exp()).collect(),
    );
    let quotes = times
        .iter()
        .map(|&t| XccsQuote {
            maturity_years: t,
            basis_spread: 0.001,
        })
        .collect::<Vec<_>>();
    let cal = CalibratedXccsCurve::bootstrap(d, 1.1, dom.clone(), frc.clone(), &quotes).unwrap();
    let portfolio: Vec<_> = (1..=10)
        .map(|n| ConstNotionalXccs {
            dom_notional: 1_000_000.0,
            for_notional: 900_000.0,
            spot_fx: 1.1,
            payment_times: (1..=n).map(|i| i as f64).collect(),
            accrual_fractions: vec![1.0; n],
            for_basis_spread: 0.0015 + n as f64 * 1e-5,
            dom_spread: 0.0002,
            receive_foreign: true,
        })
        .collect();
    let portfolio_sota = portfolio.clone();
    run_components_ordered(
        "18_xccs_multicurrency_ift_dv01",
        "XCCS bump/bootstrap versus cached IFT basis risk",
        config(scale),
        1e-4,
        false,
        {
            let quotes = quotes.clone();
            move |marks| {
                let h = 1e-5;
                let mut z = 0.;
                for j in 0..quotes.len() {
                    let mut u = quotes.clone();
                    let mut v = quotes.clone();
                    u[j].basis_spread += h;
                    v[j].basis_spread -= h;
                    let cu = CalibratedXccsCurve::bootstrap(d, 1.1, dom.clone(), frc.clone(), &u)
                        .unwrap();
                    let cv = CalibratedXccsCurve::bootstrap(d, 1.1, dom.clone(), frc.clone(), &v)
                        .unwrap();
                    let mut bucket = 0.;
                    for trade in &portfolio {
                        let vp = trade.npv(&cu.dom_ois, &cu.for_ois, &cu.for_csa_curve);
                        let vm = trade.npv(&cv.dom_ois, &cv.for_ois, &cv.for_csa_curve);
                        let d = (vp - vm) / (2. * h);
                        z += d;
                        bucket += d;
                    }
                    marks.push(bucket / 1_000_000.);
                }
                z / 1_000_000.0
            }
        },
        move |marks| {
            let (_, z) = cal.value_and_par_basis_dv01(|curve| {
                let dom_ad = cal.dom_ois.to_ad_curve(
                    &cal.dom_ois
                        .discounts
                        .iter()
                        .map(|&x| TapeVar::from_f64(x))
                        .collect::<Vec<_>>(),
                );
                let for_ad = cal.for_ois.to_ad_curve(
                    &cal.for_ois
                        .discounts
                        .iter()
                        .map(|&x| TapeVar::from_f64(x))
                        .collect::<Vec<_>>(),
                );
                let mut value = TapeVar::from_f64(0.0);
                for trade in &portfolio_sota {
                    value += trade.npv(&dom_ad, &for_ad, curve);
                }
                value
            });
            marks.extend(z.iter().map(|d| *d / 1_000_000.));
            z.into_iter().sum::<f64>() / 1_000_000.0
        },
    )
}

pub(super) fn benchmark_american_baw(scale: usize) -> ComparisonRow {
    let strikes: Vec<f64> = (0..32).map(|i| 80.0 + i as f64 * 1.25).collect();
    run_components_ordered(
        "19_american_baw_ju_ift_dual5",
        "Ju/BAW scalar bumps versus one IFT Dual5 American pass",
        config(scale),
        1e-7,
        false,
        {
            let strikes = strikes.clone();
            move |marks| {
                strikes
                    .iter()
                    .map(|&k| {
                        let mut total = ql_instruments::JuQuadraticEngine::price(
                            100.0, k, 0.03, 0.01, 0.2, 1.0, true,
                        );
                        marks.push(total);
                        let h = 1e-6;
                        for j in 0..5 {
                            let mut up = [100.0, k, 0.03, 0.01, 0.2];
                            let mut dn = up;
                            up[j] += h;
                            dn[j] -= h;
                            let d = (ql_instruments::JuQuadraticEngine::price(
                                up[0], up[1], up[2], up[3], up[4], 1.0, true,
                            ) - ql_instruments::JuQuadraticEngine::price(
                                dn[0], dn[1], dn[2], dn[3], dn[4], 1.0, true,
                            )) / (2.0 * h);
                            marks.push(d);
                            total += d;
                        }
                        total
                    })
                    .sum::<f64>()
            }
        },
        move |marks| {
            strikes
                .iter()
                .map(|&k| {
                    let s = Dual::<5>::variable(100.0, 0);
                    let kk = Dual::<5>::variable(k, 1);
                    let r = Dual::<5>::variable(0.03, 2);
                    let q = Dual::<5>::variable(0.01, 3);
                    let v = Dual::<5>::variable(0.2, 4);
                    let x = ql_instruments::JuQuadraticEngine::price(
                        s,
                        kk,
                        r,
                        q,
                        v,
                        Dual::from_f64(1.0),
                        true,
                    );
                    marks.push(x.val);
                    marks.extend(x.d);
                    x.val + x.d.iter().sum::<f64>()
                })
                .sum::<f64>()
        },
    )
}

pub(super) fn benchmark_risk_parity(scale: usize) -> ComparisonRow {
    let n = 12;
    let cov = (0..n)
        .map(|i| {
            (0..n)
                .map(|j| {
                    if i == j {
                        0.04 + i as f64 * 0.001
                    } else {
                        0.005
                    }
                })
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    let budgets = vec![1.0 / n as f64; n];
    run_components_ordered(
        "20_risk_parity_ift_allocation_aad",
        "ninety central covariance/budget differences versus one IFT risk-parity solve",
        config(scale),
        1e-5,
        false,
        {
            let cov = cov.clone();
            let budgets = budgets.clone();
            move |marks| {
                let h = 1e-6;
                let weighted = |w: &[f64]| {
                    w.iter()
                        .enumerate()
                        .map(|(k, x)| (k + 1) as f64 * x)
                        .sum::<f64>()
                };
                let base = risk_budgeting_weights(&cov, &budgets);
                marks.extend_from_slice(&base);
                let mut checksum = weighted(&base);
                let mut record = |up: Vec<f64>, down: Vec<f64>| {
                    assert_eq!((up.len(), down.len()), (n, n));
                    marks.extend(up.iter().zip(&down).map(|(p, m)| (p - m) / (2. * h)));
                    (weighted(&up) - weighted(&down)) / (2. * h)
                };
                // 12 budget bumps followed by the 78 unique symmetric
                // covariance bumps: exactly the 90-input Jacobian workload.
                for i in 0..n {
                    let mut up = budgets.clone();
                    let mut down = budgets.clone();
                    up[i] += h;
                    down[i] -= h;
                    checksum += record(
                        risk_budgeting_weights(&cov, &up),
                        risk_budgeting_weights(&cov, &down),
                    );
                }
                for i in 0..n {
                    for j in i..n {
                        let mut up = cov.clone();
                        let mut down = cov.clone();
                        up[i][j] += h;
                        down[i][j] -= h;
                        up[j][i] = up[i][j];
                        down[j][i] = down[i][j];
                        checksum += record(
                            risk_budgeting_weights(&up, &budgets),
                            risk_budgeting_weights(&down, &budgets),
                        );
                    }
                }
                std::hint::black_box(checksum)
            }
        },
        move |marks| {
            use ql_ad::Dual;
            const LANES: usize = 90;
            let mut cov_ad = vec![vec![Dual::<LANES>::from_value(0.0); n]; n];
            let mut lane = 0;
            for i in 0..n {
                for j in i..n {
                    let x = Dual::<LANES>::variable(cov[i][j], lane);
                    cov_ad[i][j] = x;
                    cov_ad[j][i] = x;
                    lane += 1;
                }
            }
            let bud_ad = (0..n)
                .map(|i| Dual::<LANES>::variable(budgets[i], 78 + i))
                .collect::<Vec<_>>();
            let w = risk_budgeting_weights(&cov_ad, &bud_ad);
            marks.extend(w.iter().map(|x| x.val));
            // FD visits budgets first. Leave the timed AD reduction in lane order.
            for k in (78..LANES).chain(0..78) {
                marks.extend(w.iter().map(|x| x.d[k]));
            }
            let mut checksum = w
                .iter()
                .enumerate()
                .map(|(k, x)| (k + 1) as f64 * x.val)
                .sum::<f64>();
            for lane in 0..LANES {
                checksum += w
                    .iter()
                    .enumerate()
                    .map(|(k, x)| (k + 1) as f64 * x.d[lane])
                    .sum::<f64>();
            }
            std::hint::black_box(checksum)
        },
    )
}

pub(super) fn benchmark_bermudan_hw(scale: usize) -> ComparisonRow {
    let curve = ql_curves::FlatForwardCurve::new(ql_time::Date(0), 0.02);
    let model = ql_models::HullWhite1F {
        a: 0.05,
        sigma: 0.01,
    };
    let sw = ql_rates::BermudanSwaption {
        notional: 1e6,
        strike: 0.02,
        exercise_times: vec![1.0, 2.0, 3.0, 4.0, 5.0],
        swap_times: (0..=10).map(|x| x as f64).collect(),
        is_payer: true,
        settlement: ql_rates::SwaptionSettlement::Physical,
    };
    let eng = ql_rates::HullWhiteBermudanTreeEngine { steps: 40 };
    run_components_ordered(
        "21_bermudan_hw1f_tree_ift_dv01",
        "Bermudan Hull--White tree quote and parameter finite differences versus AD",
        config(scale),
        1e-3,
        false,
        {
            let s = sw.clone();
            move |marks| {
                let h = 1e-5;
                let base = eng.price_single_curve(&model, &curve, &s) / s.notional;
                let dr = {
                    let up = ql_curves::FlatForwardCurve::new(ql_time::Date(0), 0.02 + h);
                    let dn = ql_curves::FlatForwardCurve::new(ql_time::Date(0), 0.02 - h);
                    (eng.price_single_curve(&model, &up, &s)
                        - eng.price_single_curve(&model, &dn, &s))
                        / (2.0 * h * s.notional)
                };
                let da = {
                    let up = ql_models::HullWhite1F {
                        a: model.a + h,
                        sigma: model.sigma,
                    };
                    let dn = ql_models::HullWhite1F {
                        a: model.a - h,
                        sigma: model.sigma,
                    };
                    (eng.price_single_curve(&up, &curve, &s)
                        - eng.price_single_curve(&dn, &curve, &s))
                        / (2.0 * h * s.notional)
                };
                let ds = {
                    let up = ql_models::HullWhite1F {
                        a: model.a,
                        sigma: model.sigma + h,
                    };
                    let dn = ql_models::HullWhite1F {
                        a: model.a,
                        sigma: model.sigma - h,
                    };
                    (eng.price_single_curve(&up, &curve, &s)
                        - eng.price_single_curve(&dn, &curve, &s))
                        / (2.0 * h * s.notional)
                };
                marks.extend([base, dr, da, ds]);
                base + dr + da + ds
            }
        },
        {
            let s = sw.clone();
            move |marks| {
                let rate = Dual::<3>::variable(0.02, 0);
                let c = ql_curves::FlatForwardCurve::new(ql_time::Date(0), rate);
                let m = ql_models::HullWhite1F {
                    a: Dual::<3>::variable(model.a, 1),
                    sigma: Dual::<3>::variable(model.sigma, 2),
                };
                let x = eng.price_single_curve(&m, &c, &s) / s.notional;
                marks.push(x.val);
                marks.extend(x.d);
                x.val + x.d.iter().sum::<f64>()
            }
        },
    )
}

// A parallel shift to all expected returns leaves fully invested weights
// unchanged. The checksum alone cannot see a missing return Jacobian.
fn weight_bumps<const N: usize>(
    marks: &mut Vec<f64>,
    mut checksum: f64,
    returns: [f64; N],
    upper: [f64; N],
    weights: impl Fn([f64; N], [f64; N]) -> Vec<f64>,
) -> f64 {
    let h = 1e-5;
    let weighted = |w: &[f64]| {
        assert_eq!(w.len(), N);
        w.iter()
            .enumerate()
            .map(|(i, x)| (i + 1) as f64 * x)
            .sum::<f64>()
    };
    let base = weights(returns, upper);
    checksum += weighted(&base);
    marks.extend_from_slice(&base);
    for input in 0..2 {
        for i in 0..N {
            let mut up = [returns, upper];
            let mut dn = [returns, upper];
            up[input][i] += h;
            dn[input][i] -= h;
            let plus = weights(up[0], up[1]);
            let minus = weights(dn[0], dn[1]);
            checksum += (weighted(&plus) - weighted(&minus)) / (2. * h);
            marks.extend(plus.iter().zip(&minus).map(|(p, m)| (p - m) / (2. * h)));
        }
    }
    checksum
}

pub(super) fn benchmark_sabr_qp(scale: usize) -> ComparisonRow {
    let forward = 0.03;
    let expiry = 2.0;
    let beta = 0.5;
    let true_smile = AdSabrSmile::new(forward, expiry, 0.012, beta, -0.25, 0.45);
    let quotes = (0..7)
        .map(|i| {
            let k = 0.022 + i as f64 * 0.0025;
            SmileStrikeQuote {
                strike: k,
                market_vol: true_smile.vol(k),
                weight: 0.5 + i as f64 * 0.25,
            }
        })
        .collect::<Vec<_>>();
    let strike = quotes[3].strike;
    let base_sabr =
        CalibratedSabrSmile::calibrate(forward, expiry, beta, (0.011, -0.2, 0.4), &quotes)
            .expect("SABR calibration");
    let sabr_params = (
        base_sabr.smile.alpha,
        base_sabr.smile.rho,
        base_sabr.smile.nu,
    );
    let implied = |quotes: &[SmileStrikeQuote]| {
        CalibratedSabrSmile::calibrate(forward, expiry, beta, sabr_params, quotes)
            .expect("bumped SABR calibration")
            .smile
            .vol(strike)
    };
    let cov: Vec<Vec<f64>> = (0..8)
        .map(|i| (0..8).map(|j| if i == j { 0.04 } else { 0.002 }).collect())
        .collect();
    let mu = std::array::from_fn(|i| 0.02 + 0.012 * i as f64);
    let upper = [0.22; 8];
    run_components_ordered(
        "22_sabr_svi_ift_and_qp_kkt_aad",
        "SABR quote recalibration and constrained Markowitz finite differences versus IFT/KKT AD",
        config(scale),
        1e-5,
        false,
        |marks| {
            let mut sum = base_sabr.smile.vol(strike);
            marks.push(sum);
            let h = 1e-5;
            for i in 0..quotes.len() {
                let mut up = quotes.clone();
                let mut dn = quotes.clone();
                up[i].market_vol += h;
                dn[i].market_vol -= h;
                let vega = (implied(&up) - implied(&dn)) / (2. * h);
                marks.push(vega);
                sum += vega;
            }
            weight_bumps(marks, sum, mu, upper, |returns, bounds| {
                box_constrained_markowitz_weights(&BoxConstrainedMarkowitzSpec {
                    covariance: cov.clone(),
                    expected_returns: returns.to_vec(),
                    risk_aversion: 3.,
                    lower_bounds: vec![0.02; 8],
                    upper_bounds: bounds.to_vec(),
                })
            })
        },
        |marks| {
            type D = Dual<16>;
            let (vol, vegas) = base_sabr.vol_and_quote_vega(strike);
            marks.push(vol);
            marks.extend_from_slice(&vegas);
            let mut sum = vol + vegas.iter().sum::<f64>();
            let w = box_constrained_markowitz_weights(&BoxConstrainedMarkowitzSpec {
                covariance: cov
                    .iter()
                    .map(|r| r.iter().copied().map(D::from_value).collect())
                    .collect(),
                expected_returns: mu
                    .iter()
                    .enumerate()
                    .map(|(i, &x)| D::variable(x, i))
                    .collect(),
                risk_aversion: D::from_value(3.),
                lower_bounds: vec![D::from_value(0.02); 8],
                upper_bounds: upper
                    .iter()
                    .enumerate()
                    .map(|(i, &x)| D::variable(x, 8 + i))
                    .collect(),
            });
            record_dual_rows(marks, &w);
            sum += w
                .iter()
                .enumerate()
                .map(|(i, x)| (i + 1) as f64 * x.val)
                .sum::<f64>();
            for lane in 0..16 {
                sum += w
                    .iter()
                    .enumerate()
                    .map(|(i, x)| (i + 1) as f64 * x.d[lane])
                    .sum::<f64>();
            }
            sum
        },
    )
}

pub(super) fn benchmark_slv_autocall(scale: usize) -> ComparisonRow {
    let spec = ql_exotics::WorstOfAutocallableSpec {
        notional: 1.0,
        spots: vec![100.0; 4],
        vols: vec![0.2; 4],
        divs: vec![0.0; 4],
        rate: 0.02,
        correlation: vec![
            vec![1., 0.2, 0.2, 0.2],
            vec![0.2, 1., 0.2, 0.2],
            vec![0.2, 0.2, 1., 0.2],
            vec![0.2, 0.2, 0.2, 1.],
        ],
        observation_times: vec![0.5, 1.0, 1.5],
        autocall_barriers: vec![1.05; 3],
        redemption_bonuses: vec![0.; 3],
        coupon_barriers: vec![0.8; 3],
        coupon_rates: vec![0.02; 3],
        memory_coupon: true,
        knock_in_barrier: 0.6,
        put_strike: 1.0,
        observe_ki_all_dates: true,
        smoothing_half_width: 0.01,
        smooth_min_temp: 0.001,
    };
    run_components_ordered(
        "23_slv_rbergomi_and_autocallable_cega_aad",
        "rBergomi and worst-of autocallable sensitivities",
        config(scale),
        1e-4,
        false,
        {
            let s = spec.clone();
            move |marks| {
                let h = 1e-5;
                let p0 = ql_exotics::price_worst_of_autocallable(&s, 64, 7).unwrap();
                marks.push(p0);
                let mut m = p0;
                for i in 0..s.spots.len() {
                    let mut u = s.clone();
                    let mut d = s.clone();
                    u.spots[i] += h;
                    d.spots[i] -= h;
                    let reprice = |x| {
                        ql_exotics::try_price_worst_of_autocallable_with_reference(
                            x, &s.spots, 64, 7,
                        )
                        .unwrap()
                    };
                    let dv = (reprice(&u) - reprice(&d)) / (2.0 * h);
                    marks.push(dv);
                    m += dv;
                }
                for i in 0..s.vols.len() {
                    let mut u = s.clone();
                    let mut d = s.clone();
                    u.vols[i] += h;
                    d.vols[i] -= h;
                    let dv = (ql_exotics::price_worst_of_autocallable(&u, 64, 7).unwrap()
                        - ql_exotics::price_worst_of_autocallable(&d, 64, 7).unwrap())
                        / (2.0 * h);
                    marks.push(dv);
                    m += dv;
                }
                {
                    let mut u = s.clone();
                    let mut d = s.clone();
                    u.rate += h;
                    d.rate -= h;
                    let dv = (ql_exotics::price_worst_of_autocallable(&u, 64, 7).unwrap()
                        - ql_exotics::price_worst_of_autocallable(&d, 64, 7).unwrap())
                        / (2.0 * h);
                    marks.push(dv);
                    m += dv;
                }
                for i in 0..4 {
                    for j in 0..i {
                        let mut u = s.clone();
                        let mut d = s.clone();
                        u.correlation[i][j] += h;
                        u.correlation[j][i] += h;
                        d.correlation[i][j] -= h;
                        d.correlation[j][i] -= h;
                        let dv = (ql_exotics::price_worst_of_autocallable(&u, 64, 7).unwrap()
                            - ql_exotics::price_worst_of_autocallable(&d, 64, 7).unwrap())
                            / (2.0 * h);
                        marks.push(dv);
                        m += dv;
                    }
                }
                let rb = |spot: f64, xi0: f64, eta: f64| {
                    ql_models::rough::rbergomi_hybrid_mc_price(
                        spot,
                        100.0,
                        1.0,
                        0.02,
                        0.0,
                        &ql_models::rough::RoughBergomiParams {
                            xi0,
                            eta,
                            rho: -0.7,
                            hurst: 0.1,
                        },
                        8,
                        32,
                        true,
                        7,
                    )
                };
                let rb0 = rb(100.0, 0.04, 1.2);
                marks.push(rb0);
                m += rb0;
                for (spot, xi0, eta) in [
                    (100.0 + h, 0.04, 1.2),
                    (100.0, 0.04 + h, 1.2),
                    (100.0, 0.04, 1.2 + h),
                ] {
                    let up = rb(spot, xi0, eta);
                    let dn = if spot != 100.0 {
                        rb(100.0 - h, 0.04, 1.2)
                    } else if xi0 != 0.04 {
                        rb(100.0, 0.04 - h, 1.2)
                    } else {
                        rb(100.0, 0.04, 1.2 - h)
                    };
                    let d = (up - dn) / (2. * h);
                    marks.push(d);
                    m += d;
                }
                m
            }
        },
        {
            let s = spec.clone();
            move |marks| {
                let r = ql_exotics::price_worst_of_autocallable_aad(&s, 64, 4, 7).unwrap();
                let rb = ql_models::rough::rbergomi_hybrid_mc_price(
                    Dual::<3>::variable(100.0, 0),
                    Dual::<3>::from_value(100.0),
                    Dual::<3>::from_value(1.0),
                    Dual::<3>::from_value(0.02),
                    Dual::<3>::from_value(0.0),
                    &ql_models::rough::RoughBergomiParams {
                        xi0: Dual::<3>::variable(0.04, 1),
                        eta: Dual::<3>::variable(1.2, 2),
                        rho: Dual::<3>::from_value(-0.7),
                        hurst: 0.1,
                    },
                    8,
                    32,
                    true,
                    7,
                );
                marks.push(r.price);
                marks.extend_from_slice(&r.spot_deltas);
                marks.extend_from_slice(&r.vegas);
                marks.push(r.rate_rho);
                for (i, row) in r.corr_cega.iter().enumerate() {
                    marks.extend_from_slice(&row[..i]);
                }
                marks.push(rb.val);
                marks.extend(rb.d);
                r.price
                    + r.spot_deltas.iter().sum::<f64>()
                    + r.vegas.iter().sum::<f64>()
                    + r.rate_rho
                    + r.corr_cega
                        .iter()
                        .enumerate()
                        .map(|(i, row)| row.iter().take(i).sum::<f64>())
                        .sum::<f64>()
                    + rb.val
                    + rb.d.iter().sum::<f64>()
            }
        },
    )
}
fn benchmark_frtb_spec<T: Real>(d1: T, d2: T, v1: T, v2: T) -> ql_xva::FrtbSaSpec<T> {
    ql_xva::FrtbSaSpec {
        buckets: vec![ql_xva::FrtbSensitivityBucket {
            risk_class: ql_xva::FrtbRiskClass::Girr,
            bucket_id: 0,
            delta_sensitivities: vec![d1, d2],
            delta_risk_weights: vec![0.015, 0.015],
            vega_sensitivities: vec![v1, v2],
            vega_risk_weights: vec![0.55, 0.55],
            curvature_up_pnl: vec![T::zero(), T::zero()],
            curvature_down_pnl: vec![T::zero(), T::zero()],
            curvature_shock_weights: vec![0.015, 0.015],
            intra_bucket_corr: vec![vec![1.0, 0.9], vec![0.9, 1.0]],
        }],
        inter_bucket_corr: vec![],
        drc_obligors: vec![],
        exotic_residual_notionals: vec![],
        other_residual_notionals: vec![],
    }
}

pub(super) fn benchmark_frtb_cvar_execution(scale: usize) -> ComparisonRow {
    let execution = [0.2, 0.01, 0.001, 0.1];
    let girr = [120_000., -80_000., 45_000., 30_000.];
    fn utility<T: Real>(
        [
            volatility,
            temporary_impact,
            permanent_impact,
            risk_aversion,
        ]: [T; 4],
    ) -> T {
        ql_portfolio::almgren_chriss_execution(&ql_portfolio::AlmgrenChrissSpec {
            initial_inventory: T::from_f64(100.),
            horizon: T::one(),
            num_steps: 16,
            volatility,
            temporary_impact,
            permanent_impact,
            risk_aversion,
        })
        .mean_variance_utility
    }
    fn margin<T: Real>([d1, d2, v1, v2]: [T; 4]) -> T {
        ql_xva::compute_frtb_sa(&benchmark_frtb_spec(d1, d2, v1, v2)).sbm_med * T::from_f64(1e-4)
    }
    run_components_ordered(
        "24_frtb_sbm_ima_and_cvar_execution_aad",
        "FRTB GIRR medium-scenario and Almgren–Chriss execution sensitivities",
        config(scale),
        1e-5,
        false,
        |marks| {
            let base = utility(execution);
            let charge = margin(girr);
            marks.extend([base, charge]);
            let mut derivatives = |point: [f64; 4], h: f64, eval: fn([f64; 4]) -> f64| {
                let mut sum = 0.;
                for i in 0..4 {
                    let mut up = point;
                    let mut down = point;
                    up[i] += h;
                    down[i] -= h;
                    let p = eval(up);
                    let m = eval(down);
                    marks.push((p - m) / (2. * h));
                    sum += p;
                    sum -= m;
                }
                sum / (2. * h)
            };
            base + charge + derivatives(girr, 1e-3, margin) + derivatives(execution, 1e-6, utility)
        },
        |marks| {
            let active =
                |point: [f64; 4]| std::array::from_fn(|i| Dual::<4>::variable(point[i], i));
            let u = utility(active(execution));
            let charge = margin(active(girr));
            marks.extend([u.val, charge.val]);
            marks.extend(charge.d);
            marks.extend(u.d);
            u.val + u.d.iter().sum::<f64>() + charge.val + charge.d.iter().sum::<f64>()
        },
    )
}

pub(super) fn benchmark_vix_parisian_robust(scale: usize) -> ComparisonRow {
    fn vix<T: Real>([v0, kappa, theta, sigma_v]: [T; 4]) -> [T; 3] {
        let p = ql_models::BatesParams {
            heston: HestonParams {
                v0,
                kappa,
                theta,
                sigma_v,
                rho: T::from_f64(-0.6),
            },
            lambda: T::from_f64(0.1),
            mu_j: T::from_f64(-0.05),
            sigma_j: T::from_f64(0.2),
        };
        let v = ql_models::heston_bates_vix_future_and_option_price(
            &p,
            T::one(),
            30. / 365.,
            T::from_f64(0.2),
            T::from_f64(0.98),
        );
        assert!(v.vix_future.val() > 0., "missing VIX future");
        [v.vix_future, v.call_price, v.put_price]
    }
    fn parisian<T: Real>([spot, vol, rate, window_duration]: [T; 4]) -> T {
        price_parisian_option_mc_ad(
            &ParisianBarrierOptionSpec {
                option_type: OptionType::Call,
                barrier_type: BarrierType::DownOut,
                clock_kind: ExcursionClockKind::ParisianConsecutive,
                spot,
                strike: T::from_f64(100.),
                barrier: T::from_f64(90.),
                rebate: T::zero(),
                window_duration,
                rate,
                div_yield: T::zero(),
                vol,
                expiry: T::one(),
            },
            64,
            16,
            0.01,
            23,
        )
    }
    fn robust<T: Real>(returns: [T; 2], bounds: [T; 2]) -> Vec<T> {
        let c = T::from_f64;
        ql_portfolio::robust_markowitz_weights(&ql_portfolio::RobustMarkowitzSpec {
            covariance: vec![vec![c(0.04), c(0.01)], vec![c(0.01), c(0.09)]],
            return_uncertainty_cov: vec![vec![c(0.01), c(0.)], vec![c(0.), c(0.02)]],
            expected_returns: returns.to_vec(),
            risk_aversion: c(3.),
            uncertainty_radius: c(0.1),
            lower_bounds: vec![c(0.); 2],
            upper_bounds: bounds.to_vec(),
        })
    }
    let mono = |marks: &mut Vec<f64>| {
        let curve = MonotoneConvexZeroCurve::new(
            date(2024, 1, 1),
            vec![1., 2., 5.],
            vec![0.02, 0.023, 0.028],
        );
        [0.5, 1.5, 3.]
            .iter()
            .map(|&t| curve.zero_rate(t))
            .inspect(|&z| marks.push(z))
            .sum::<f64>()
    };
    let vix_inputs = [0.04, 1.5, 0.04, 0.3];
    let parisian_inputs = [100., 0.20, 0.02, 0.20];
    let mu = [0.06, 0.04];
    let upper = [0.8, 0.8];
    run_components_ordered(
        "25_monotone_convex_vix_parisian_robust_aad",
        "monotone-convex curve plus VIX/Parisian and robust Markowitz AD",
        config(scale),
        1e-4,
        false,
        |marks| {
            let mono_score = mono(marks);
            let base = vix(vix_inputs);
            marks.extend_from_slice(&base);
            let mut sum = mono_score + base[0] + base[1] + base[2];
            let h = 1e-5;
            for j in 0..4 {
                let mut up = vix_inputs;
                let mut dn = vix_inputs;
                up[j] += h;
                dn[j] -= h;
                let (a, b) = (vix(up), vix(dn));
                marks.extend(a.iter().zip(&b).map(|(p, m)| (p - m) / (2. * h)));
                sum += (a[0] + a[1] + a[2] - b[0] - b[1] - b[2]) / (2. * h);
            }
            for j in 0..4 {
                let mut up = parisian_inputs;
                let mut dn = parisian_inputs;
                up[j] += h;
                dn[j] -= h;
                let fd = (parisian(up) - parisian(dn)) / (2. * h);
                marks.push(fd);
                sum += fd;
            }
            let p = parisian(parisian_inputs);
            marks.push(p);
            sum += p;
            sum + weight_bumps(marks, 0., mu, upper, robust)
        },
        |marks| {
            type D = Dual<4>;
            let mono_score = mono(marks);
            let values = vix(std::array::from_fn(|i| D::variable(vix_inputs[i], i)));
            record_dual_rows(marks, &values);
            let [future, call, put] = values;
            // Keep the historical AD sum in spot/window/rate/vol order,
            // but compare each partial in the FD order spot/vol/rate/window.
            let p = parisian(std::array::from_fn(|i| D::variable(parisian_inputs[i], i)));
            marks.extend(p.d);
            marks.push(p.val);
            let w = robust(
                std::array::from_fn(|i| D::variable(mu[i], i)),
                std::array::from_fn(|i| D::variable(upper[i], i + 2)),
            );
            record_dual_rows(marks, &w);
            let robust_score = w
                .iter()
                .enumerate()
                .map(|(i, x)| (i + 1) as f64 * (x.val + x.d.iter().sum::<f64>()))
                .sum::<f64>();
            mono_score
                + future.val
                + call.val
                + put.val
                + future.d.iter().sum::<f64>()
                + call.d.iter().sum::<f64>()
                + put.d.iter().sum::<f64>()
                + p.val
                + [p.d[0], p.d[3], p.d[2], p.d[1]].iter().sum::<f64>()
                + robust_score
        },
    )
}

// Each group has four independent inputs. Retain its unweighted prices and
// partials while leaving the original sequence of up/down calls and sums intact.
type ScalarGroup = fn([f64; 4], &mut Vec<f64>) -> f64;

fn compare_four_factor_groups(
    label: (&'static str, &'static str),
    scale: usize,
    points: [[f64; 4]; 4],
    steps: [[f64; 4]; 4],
    groups: [ScalarGroup; 4],
    dual: impl Fn([[Dual<4>; 4]; 4], &mut Vec<Dual<4>>) -> f64,
) -> ComparisonRow {
    let (mut plus, mut minus, mut rows) = (Vec::new(), Vec::new(), Vec::new());
    run_components_ordered(
        label.0,
        label.1,
        config(scale),
        1e-4,
        false,
        |marks| {
            let mut checksum = groups[0](points[0], marks);
            for k in 1..4 {
                checksum += groups[k](points[k], marks);
            }
            let n = marks.len();
            for lane in 0..4 {
                for k in 0..4 {
                    let h = steps[k][lane];
                    let mut up = points[k];
                    let mut dn = points[k];
                    up[lane] += h;
                    dn[lane] -= h;
                    plus.clear();
                    minus.clear();
                    let p = groups[k](up, &mut plus);
                    let m = groups[k](dn, &mut minus);
                    assert_eq!(plus.len(), minus.len());
                    marks.extend(plus.iter().zip(&minus).map(|(a, b)| (a - b) / (2. * h)));
                    checksum += (p - m) / (2. * h);
                }
                assert_eq!(marks.len(), n * (lane + 2));
            }
            checksum
        },
        |marks| {
            rows.clear();
            let checksum = dual(points.map(dual4_variables), &mut rows);
            record_dual_rows(marks, &rows);
            checksum
        },
    )
}

pub(super) fn benchmark_double_heston_tarf_coco_hrp(scale: usize) -> ComparisonRow {
    fn double_heston<T: Real>(x: [T; 4], marks: &mut Vec<T>) -> T {
        let c = T::from_f64;
        let p = ql_models::DoubleHestonParams {
            factor1: HestonParams {
                v0: x[0],
                kappa: c(1.4),
                theta: x[1],
                sigma_v: c(0.3),
                rho: c(-0.7),
            },
            factor2: HestonParams {
                v0: x[2],
                kappa: c(2.0),
                theta: c(0.01),
                sigma_v: x[3],
                rho: c(-0.3),
            },
        };
        let pv = ql_models::double_heston_cos_price(
            c(100.),
            c(100.),
            c(1.),
            c(0.03),
            c(0.),
            &p,
            64,
            10.,
            true,
        );
        marks.push(pv);
        pv
    }
    fn tarf<T: Real>(x: [T; 4], marks: &mut Vec<T>) -> T {
        let c = T::from_f64;
        let pv = ql_fx::price_fx_tarf_mc_ad(
            &ql_fx::FxTarfSpec {
                notional: T::one(),
                spot: x[0],
                strike: T::one(),
                r_dom: x[1],
                r_for: c(0.01),
                vol: x[2],
                fixing_times: vec![0.25, 0.5, 0.75, 1.0, 1.25, 1.5],
                target_profit: x[3],
                downside_leverage: c(1.5),
                is_exporter_call: true,
                cap_convention: ql_fx::FxTarfCapConvention::ExactCap,
                smoothing_eps: 1e-3,
            },
            64,
            7,
        )
        .npv;
        marks.push(pv);
        pv
    }
    fn coco<T: Real>(x: [T; 4], marks: &mut Vec<T>) -> T {
        let c = T::from_f64;
        let pv = ql_fixed_income::price_coco_bond_ds(&ql_fixed_income::CocoBondSpec {
            face_value: c(100.),
            coupon_rate: c(0.05),
            coupon_times: vec![0.5, 1.0, 1.5, 2.0],
            maturity: 2.,
            rate: x[0],
            credit_spread: x[1],
            spot: x[2],
            trigger_barrier: c(60.),
            div_yield: c(0.01),
            eq_vol: x[3],
            trigger_payoff: ql_fixed_income::CocoTriggerPayoff::WriteDown {
                recovery_fraction: c(0.4),
            },
        })
        .dirty_price;
        marks.push(pv);
        pv
    }
    fn portfolio<T: Real>(x: [T; 4], marks: &mut Vec<T>) -> T {
        let c = T::from_f64;
        let cov = vec![vec![x[0], x[1]], vec![x[1], x[2]]];
        let w = ql_portfolio::hierarchical_risk_parity_weights(&cov);
        let exec = ql_portfolio::multi_asset_almgren_chriss_execution(
            &ql_portfolio::MultiAssetAlmgrenChrissSpec {
                initial_inventory: vec![c(1000.), c(600.)],
                horizon: T::one(),
                num_steps: 6,
                covariance: cov,
                temporary_impact: vec![vec![c(1e-4), c(2e-5)], vec![c(2e-5), c(1.5e-4)]],
                permanent_impact: vec![vec![c(5e-5), c(0.)], vec![c(0.), c(5e-5)]],
                risk_aversion: x[3],
            },
        );
        marks.extend([w[0], w[1], exec.mean_variance_utility]);
        w[0] + w[1] * 2. + exec.mean_variance_utility * 1e-4
    }

    let points = [
        [0.04, 0.04, 0.01, 0.20],
        [1.05, 0.02, 0.12, 0.15],
        [0.03, 0.015, 100., 0.25],
        [0.04, 0.01, 0.09, 1e-5],
    ];
    let mut steps = [[1e-5; 4]; 4];
    // Resolve the TARF smoothing transition of width 1e-3.
    steps[1] = [1e-6; 4];
    // Bump risk aversion by 1% of its level for the unscaled utility derivative.
    steps[3][3] = 1e-7;
    compare_four_factor_groups(
        (
            "26_double_heston_tarf_coco_hrp_aad",
            "Double Heston/TARF/CoCo/HRP single-pass AD",
        ),
        scale,
        points,
        steps,
        [double_heston, tarf, coco, portfolio],
        |x, marks| {
            let score = |v: Dual<4>| v.val + v.d.iter().sum::<f64>();
            score(double_heston(x[0], marks))
                + score(tarf(x[1], marks))
                + score(coco(x[2], marks))
                + score(portfolio(x[3], marks))
        },
    )
}

pub fn benchmark_jy_tba_bergomi_nco(scale: usize) -> ComparisonRow {
    fn inflation<T: Real>(x: [T; 4], marks: &mut Vec<T>) -> T {
        let c = T::from_f64;
        let d = date(2024, 1, 1);
        let dc = FlatForwardCurve::new(d, c(0.025));
        let ic = ZeroInflationCurve::new(d, 100., vec![1., 2., 5., 10.], vec![c(0.02); 4], None);
        let cap = YoYInflationCapFloor {
            notional: T::one(),
            maturity_years: 10,
            cap_rate: Some(c(0.025)),
            floor_rate: None,
            gearing: T::one(),
            spread: T::zero(),
            cap_floor_type: YoYInflationCapFloorType::Cap,
        };
        let params = JarrowYildirimParams {
            a_nom: c(0.1),
            sigma_nom: x[0],
            a_real: c(0.08),
            sigma_real: x[1],
            sigma_cpi: x[2],
            rho_nom_real: c(0.2),
            rho_nom_cpi: c(0.1),
            rho_real_cpi: x[3],
        };
        let pv = price_yoy_capfloor_jarrow_yildirim(&cap, &dc, &ic, &params).0;
        marks.push(pv);
        pv
    }
    fn mortgages<T: Real>(x: [T; 4], marks: &mut Vec<T>) -> [T; 2] {
        let c = T::from_f64;
        let roll = analyze_tba_dollar_roll(&TbaDollarRollSpec {
            front_clean_price: x[0],
            back_clean_price: x[1],
            wac: c(0.04),
            pass_through_rate: c(0.035),
            remaining_months: 120,
            front_accrued_fraction: 0.5,
            back_accrued_fraction: 0.5,
            roll_period_years: 1.0,
            assumed_cpr: x[2],
            repo_rate: x[3],
        });
        let pool = price_specified_pool_mbs(
            &SpecifiedPoolMbsSpec {
                original_balance: c(100.),
                wac: c(0.04),
                pass_through_rate: c(0.035),
                term_months: 120,
                seasoning_months: 30,
                cpr_min: c(0.02),
                cpr_max: x[2],
                refi_slope: c(2.),
                refi_inflection: T::zero(),
                primary_secondary_spread: c(0.01),
                cdr: c(0.002),
                loss_severity: c(0.4),
            },
            &FlatForwardCurve::new(date(2024, 1, 1), c(0.03)),
            x[3],
        );
        let values = [roll.net_roll_advantage, pool.pv];
        marks.extend(values);
        values
    }
    fn bergomi_fx<T: Real>(x: [T; 4], marks: &mut Vec<T>) -> [T; 3] {
        let c = T::from_f64;
        let params = Bergomi2FParams {
            xi0: x[0],
            omega: x[1],
            theta: c(0.5),
            k1: c(1.),
            k2: c(2.),
            rho12: c(0.25),
            rho_s1: x[2],
            rho_s2: c(-0.3),
        };
        let mut strip = T::zero();
        for i in 0..16 {
            let k = c(100. * (0.7 + 0.04 * i as f64));
            let vol = bergomi_2f_implied_vol_bg(&params, c(100.), k, T::one());
            marks.push(vol);
            strip += vol;
        }
        let fx = FxVannaVolgaSmile::new(
            c(100.),
            c(0.02),
            c(0.01),
            T::one(),
            FxSmileQuote {
                atm_vol: x[3],
                rr_25d: T::zero(),
                bf_25d: T::zero(),
            },
        );
        let dnt = fx.price_double_no_touch(c(90.), c(110.));
        let digital = fx.price_digital_cash_dom(c(100.), true);
        marks.extend([dnt, digital]);
        [strip, dnt, digital]
    }
    fn allocation<T: Real>(x: [T; 4], marks: &mut Vec<T>) -> T {
        let c = T::from_f64;
        let ret = (0..16)
            .map(|i| {
                vec![
                    c(0.01 * ((i % 4) as f64 + 1.)) * x[3],
                    c(0.02 * ((i % 3) as f64 - 1.)),
                    c(0.01 * ((i % 5) as f64 - 2.)),
                    c(0.03 * ((i % 2) as f64 - 0.5)),
                ]
            })
            .collect::<Vec<_>>();
        let g = gerber_covariance_matrix(&ret, 0.5, 1e-3).unwrap();
        let w = nested_clustered_optimization_weights(&NestedClusteredOptimizationSpec {
            covariance: vec![
                vec![x[0], x[1], c(0.), c(0.)],
                vec![x[1], c(0.09), c(0.), c(0.)],
                vec![c(0.), c(0.), x[2], c(0.01)],
                vec![c(0.), c(0.), c(0.01), c(0.16)],
            ],
            expected_returns: None,
            risk_aversion: T::one(),
            num_clusters: 2,
        });
        marks.extend([w[0], w[1], w[2], w[3], g[0][0], g[0][1]]);
        w[0] + w[1] * 2. + w[2] * 3. + w[3] * 4. + g[0][0] + g[0][1]
    }

    compare_four_factor_groups(
        (
            "27_jy_inflation_tba_bergomi_nco_aad",
            "JY-Inflation/TBA-Roll/Bergomi2F/NCO single-pass AD",
        ),
        scale,
        [
            [0.01, 0.015, 0.012, -0.2],
            [99.0, 98.5, 0.06, 0.02],
            [0.04, 0.4, -0.5, 0.2],
            [0.04, 0.01, 0.09, 0.01],
        ],
        [[1e-5; 4]; 4],
        [
            inflation,
            |x, marks| {
                let [roll, pool] = mortgages(x, marks);
                roll + pool * 1e-3
            },
            |x, marks| {
                let [strip, dnt, digital] = bergomi_fx(x, marks);
                strip + dnt + digital
            },
            allocation,
        ],
        |x, marks| {
            let jy = inflation(x[0], marks);
            let [roll, pool] = mortgages(x[1], marks);
            let [strip, dnt, digital] = bergomi_fx(x[2], marks);
            let bg = strip + (dnt + digital);
            let nco = allocation(x[3], marks);
            let out = jy + roll + pool * 1e-3 + bg + nco;
            out.val + out.d.iter().sum::<f64>()
        },
    )
}

fn cheyette_cmo_qrh_basecorr_cdar_workloads<T: Real>(x: [T; 4]) -> [T; 4] {
    let d = date(2024, 1, 1);
    let curve = FlatForwardCurve::new(d, T::from_f64(0.03) + x[0] * 0.001);
    let chey = price_cheyette_swaption_markov_projection(
        &CheyetteSwaptionSpec {
            notional: T::from_f64(100.0),
            strike: T::from_f64(0.032) + x[1] * 0.0001,
            option_expiry: 1.0,
            payment_times: vec![2.0, 3.0, 4.0, 5.0],
            mean_reversion: T::from_f64(0.05) + x[2] * 0.001,
            sigma0: T::from_f64(0.008) + x[3] * 0.0001,
            skew_b: T::from_f64(-1.5),
            is_payer: true,
        },
        &curve,
    )
    .npv;
    let ctd = ql_fixed_income::analyze_treasury_futures_ctd(
        &ql_fixed_income::TreasuryFuturesBasketSpec {
            futures_price: T::from_f64(98.5) + x[0] * 0.05,
            delivery_time: 0.25,
            repo_rate: T::from_f64(0.03) + x[1] * 0.0005,
            notional_standard_yield: 0.06,
            deliverables: vec![
                ql_fixed_income::TreasuryFutureDeliverable {
                    clean_price: T::from_f64(99.2),
                    coupon_rate: T::from_f64(0.06),
                    remaining_semiannual_periods: 16,
                    accrued_interest_spot: T::from_f64(0.5),
                    accrued_interest_delivery: T::from_f64(1.0),
                    interim_coupon: T::zero(),
                    yield_vol: T::from_f64(0.008) + x[2] * 0.0001,
                    modified_duration: T::from_f64(6.5),
                },
                ql_fixed_income::TreasuryFutureDeliverable {
                    clean_price: T::from_f64(89.0),
                    coupon_rate: T::from_f64(0.045),
                    remaining_semiannual_periods: 18,
                    accrued_interest_spot: T::from_f64(0.4),
                    accrued_interest_delivery: T::from_f64(0.8),
                    interim_coupon: T::zero(),
                    yield_vol: T::from_f64(0.008),
                    modified_duration: T::from_f64(7.2),
                },
            ],
        },
    )
    .option_adjusted_futures_price;
    let cmo = price_cmo_waterfall(
        &CmoWaterfallSpec {
            original_balance: T::from_f64(100.0),
            wac: T::from_f64(0.05),
            pass_through_rate: T::from_f64(0.045),
            term_months: 24,
            psa_speed: T::from_f64(150.0) + x[0] * 1.0,
            pac_collar_psa: Some((T::from_f64(100.0), T::from_f64(300.0))),
            tranches: vec![
                CmoTrancheSpec {
                    initial_balance: T::from_f64(60.0),
                    coupon_rate: T::from_f64(0.04),
                    is_pac: true,
                },
                CmoTrancheSpec {
                    initial_balance: T::from_f64(40.0),
                    coupon_rate: T::from_f64(0.045),
                    is_pac: false,
                },
            ],
        },
        &curve,
        T::from_f64(0.005) + x[1] * 0.0001,
    )
    .total_structure_pv;
    let qrh = qrh_implied_vol_expansion(
        &QuadraticRoughHestonParams {
            hurst: 0.1,
            nu: T::from_f64(0.35) + x[0] * 0.001,
            lambda: T::from_f64(1.2),
            a: T::from_f64(0.45) + x[1] * 0.001,
            b: T::from_f64(0.2) + x[2] * 0.001,
            c: T::from_f64(0.04) + x[3] * 0.001,
            z0: T::zero(),
        },
        T::from_f64(100.0),
        T::from_f64(95.0),
        T::from_f64(1.0),
    );
    let prdc = ql_fx::price_prdc_note_hybrid(&ql_fx::PrdcNoteSpec {
        notional: T::from_f64(100.0),
        spot_fx: T::from_f64(150.0) + x[0] * 0.1,
        r_dom: T::from_f64(0.01),
        r_for: T::from_f64(0.04),
        a_dom: T::from_f64(0.05),
        sigma_dom: T::from_f64(0.008),
        a_for: T::from_f64(0.08),
        sigma_for: T::from_f64(0.01),
        sigma_fx: T::from_f64(0.12) + x[2] * 0.001,
        rho_fx_dom: T::from_f64(0.3),
        rho_fx_for: T::from_f64(-0.2),
        rho_dom_for: T::from_f64(0.25),
        coupon_times: vec![1.0, 2.0],
        foreign_gearing: T::from_f64(0.15),
        domestic_gearing: T::from_f64(0.10),
        coupon_cap: T::from_f64(0.08),
        fx_knockout_barrier: Some(T::from_f64(180.0)),
    })
    .npv;
    let times = [1.0, 2.0, 3.0, 4.0, 5.0];
    // Mortensen Table 2, DJ CDX five-year mids on our annual grid.
    let q1 = BaseCorrelationTrancheQuote {
        attachment: 0.0,
        detachment: 0.03,
        running_spread: T::from_f64(0.05) + x[0] * 0.0001,
        upfront: T::from_f64(0.40),
    };
    let q2 = BaseCorrelationTrancheQuote {
        attachment: 0.03,
        detachment: 0.07,
        running_spread: T::from_f64(0.03125) + x[1] * 0.0001,
        upfront: T::zero(),
    };
    let bc = try_bootstrap_base_correlation_curve(
        &[q1, q2],
        T::from_f64(0.02) + x[2] * 0.0001,
        T::from_f64(0.4),
        T::from_f64(0.03) + x[3] * 0.0001,
        &times,
    )
    .expect("five-year DJ CDX scenario must reprice");
    let (_, fair, _) = price_mezzanine_tranche_base_correlation(
        &bc,
        0.02,
        0.05,
        T::from_f64(0.02),
        T::from_f64(100.0),
    );
    let rets = (0..16)
        .map(|i| T::from_f64(-0.045 + 0.006 * i as f64) + x[3] * (0.0001 * ((i % 3) as f64 - 1.0)))
        .collect::<Vec<_>>();
    let cdar = conditional_drawdown_at_risk(&rets, 0.75).cdar;
    let evar = entropic_value_at_risk(&rets, 0.90);
    let attr = factor_risk_attribution(
        &[
            T::from_f64(0.4) + x[0] * 0.001,
            T::from_f64(0.6) - x[0] * 0.001,
        ],
        &[
            vec![T::from_f64(1.1), T::from_f64(0.3)],
            vec![T::from_f64(0.8), T::from_f64(0.9)],
        ],
        &[
            vec![T::from_f64(0.04), T::from_f64(0.005)],
            vec![T::from_f64(0.005), T::from_f64(0.02)],
        ],
        &[T::from_f64(0.01), T::from_f64(0.015)],
    )
    .total_volatility;
    [chey + ctd, cmo, qrh + prdc, fair + cdar + evar + attr]
}

def_dual4_benchmark! { [4] benchmark_cheyette_cmo_qrh_basecorr_cdar_aad => "28_cheyette_cmo_qrh_basecorr_cdar_aad", "Cheyette/CMO/QRH/BaseCorr/EVaR single-pass AD", 1e-4, cheyette_cmo_qrh_basecorr_cdar_workloads }

fn asw_mf1f_ah_bess_ep_workloads<T: Real>(x: [T; 4]) -> [T; 4] {
    let d = date(2024, 1, 1);
    let curve = FlatForwardCurve::new(d, T::from_f64(0.03) + x[0] * 0.001);
    let asw = ql_fixed_income::analyze_bond_asset_swap_and_z_spread(
        &ql_fixed_income::BondAssetSwapSpec {
            clean_price: T::from_f64(0.97) + x[1] * 0.001,
            accrued_interest: T::from_f64(0.01),
            coupon_rate: T::from_f64(0.04) + x[2] * 0.0005,
            payment_times: vec![1.0, 2.0, 3.0, 4.0, 5.0],
            accrual_fractions: vec![1.0; 5],
        },
        &curve,
    );
    let mf = ql_rates::price_markov_functional_1f(
        &ql_rates::MarkovFunctionalSwaptionSpec {
            expiry: 1.0,
            payment_times: vec![2.0, 3.0, 4.0, 5.0],
            mean_reversion: T::from_f64(0.05) + x[2] * 0.001,
            atm_normal_vol: T::from_f64(0.008) + x[3] * 0.0001,
            sabr_rho: T::from_f64(-0.25),
            sabr_nu: T::from_f64(0.35),
            strike: T::from_f64(0.031) + x[1] * 0.0001,
            notional: T::from_f64(100.0),
            is_payer: true,
        },
        &curve,
        12,
    );

    let bacva = ql_xva::compute_ba_cva_capital(&ql_xva::BaCvaPortfolioSpec {
        counterparties: vec![ql_xva::BaCvaCounterpartySpec {
            risk_weight: T::from_f64(0.05),
            effective_maturity: T::from_f64(3.0),
            ead: T::from_f64(100.0) + x[0] * 0.5,
            single_name_hedges: vec![ql_xva::BaCvaSingleNameHedge {
                notional: T::from_f64(35.0) + x[1] * 0.2,
                maturity: T::from_f64(3.0),
                hedge_correlation: 0.8,
            }],
        }],
        index_hedges: vec![],
        hurdle_rate: T::from_f64(0.10),
        risk_free_rate: T::from_f64(0.03) + x[0] * 0.001,
    })
    .capital_charge;
    let bcox = ql_credit::analyze_structural_credit_black_cox(&ql_credit::BlackCoxStructuralSpec {
        asset_value: T::from_f64(140.0) + x[2] * 0.5,
        debt_face_value: T::from_f64(100.0),
        default_barrier: T::from_f64(85.0),
        barrier_growth_rate: T::from_f64(0.02),
        asset_vol: T::from_f64(0.25) + x[3] * 0.001,
        risk_free_rate: T::from_f64(0.03) + x[0] * 0.001,
        asset_payout_rate: T::from_f64(0.01),
        maturity: T::from_f64(3.0),
        recovery_rate: T::from_f64(0.40),
    })
    .black_cox_cds_spread;

    let ah_slice = ql_models::solve_andreasen_huge_step(
        &ql_models::AndreasenHugeGridSpec {
            forward: T::from_f64(100.0) + x[0] * 0.1,
            rate: T::from_f64(0.02),
            dt: T::from_f64(0.5),
            strike_min: T::from_f64(70.0),
            strike_max: T::from_f64(130.0),
            n_grid: 25,
            local_vol_atm: T::from_f64(0.20) + x[1] * 0.001,
            local_vol_skew: T::from_f64(-0.15) + x[2] * 0.001,
            local_vol_smile: T::from_f64(0.10) + x[3] * 0.001,
        },
        None,
    );
    let ah_call = ql_models::interpolate_andreasen_huge_call(&ah_slice, T::from_f64(100.0));
    let fx_acc = ql_fx::price_fx_accumulator_strip_no_ko(&ql_fx::FxAccumulatorSpec {
        base_notional_per_fixing: T::from_f64(10.0),
        spot: T::from_f64(1.10) + x[0] * 0.001,
        strike: T::from_f64(1.06),
        knockout_barrier: T::from_f64(1.20),
        r_dom: T::from_f64(0.03),
        r_for: T::from_f64(0.01),
        vol: T::from_f64(0.12) + x[1] * 0.001,
        fixing_times: vec![0.25, 0.50, 0.75, 1.0],
        guaranteed_fixings: 1,
        downside_gearing: T::from_f64(2.0),
        is_accumulator: true,
        smoothing_eps: 1e-2,
    });

    let p_curve = ql_commodities::CommodityFuturesCurve::new(
        vec![0.25, 0.50, 0.75, 1.0],
        vec![
            T::from_f64(45.0) + x[0] * 0.1,
            T::from_f64(58.0) + x[1] * 0.1,
            T::from_f64(42.0),
            T::from_f64(62.0),
        ],
    )
    .unwrap();
    let bess = ql_commodities::price_bess_arbitrage_dp(
        &ql_commodities::BessSpec {
            decision_times: vec![0.25, 0.50, 0.75, 1.0],
            energy_capacity_mwh: 4.0,
            initial_soc_mwh: 2.0,
            max_charge_mw: 8.0,
            max_discharge_mw: 8.0,
            charge_efficiency: T::from_f64(0.92) + x[2] * 0.001,
            discharge_efficiency: T::from_f64(0.92) + x[3] * 0.001,
            cycle_degradation_cost: T::from_f64(1.5),
            ancillary_reserve_rate: T::from_f64(2.0),
            soc_grid_points: 3,
        },
        &p_curve,
        T::from_f64(1.5),
        T::from_f64(0.35),
        T::from_f64(0.03),
    )
    .total_npv;
    let idz =
        ql_portfolio::idzorek_black_litterman_posterior(&ql_portfolio::IdzorekBlackLittermanSpec {
            covariance: vec![
                vec![T::from_f64(0.04), T::from_f64(0.01)],
                vec![T::from_f64(0.01), T::from_f64(0.09)],
            ],
            market_weights: vec![T::from_f64(0.6), T::from_f64(0.4)],
            risk_aversion: T::from_f64(2.5),
            tau: T::from_f64(0.05),
            view_matrix: vec![vec![T::one(), -T::one()]],
            view_returns: vec![T::from_f64(0.03) + x[2] * 0.0005],
            view_confidences: vec![T::from_f64(0.65) + x[3] * 0.005],
        })
        .weights[0];
    let dp_exec = ql_portfolio::optimal_dark_lit_execution(&ql_portfolio::DarkLitRoutingSpec {
        initial_inventory: T::from_f64(100.0),
        horizon: T::one(),
        num_steps: 4,
        volatility: T::from_f64(0.20) + x[1] * 0.001,
        lit_temporary_impact: T::from_f64(1e-3),
        lit_permanent_impact: T::from_f64(2e-4),
        dark_fill_intensity: T::from_f64(1.5) + x[3] * 0.01,
        risk_aversion: T::from_f64(0.25),
    })
    .expected_total_cost;

    [
        asw.z_spread + asw.par_asset_swap_spread + mf.swaption_npv + mf.cms_swaplet_rate,
        bacva + bcox,
        ah_call + fx_acc,
        bess + idz + dp_exec,
    ]
}

def_dual4_benchmark! { [4] benchmark_asw_mf1f_ah_bess_ep_aad => "29_asw_mf1f_ah_bess_ep_aad", "ASW-Z/MF1F/AH-LV/BESS/Idzorek-DP single-pass AD", 1e-4, asw_mf1f_ah_bess_ep_workloads }
