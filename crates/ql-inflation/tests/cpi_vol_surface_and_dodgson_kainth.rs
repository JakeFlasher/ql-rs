use nalgebra::{DMatrix, SymmetricEigen};
use ql_ad::{Dual, Dual2, Real, TapeScope, TapeVar};
use ql_curves::{FlatForwardCurve, SwapPayment, SwapValuationDates};
use ql_inflation::{
    AnalyticDkCpiCapFloorEngine, AnalyticDkYoyCapFloorEngine, CappedFlooredCpiCoupon,
    CpiCapFloorTermVolSurface, CpiCouponBase, CpiCouponStrikeMode, CpiForwardBase,
    CpiInterpolation, CpiLegRedemption, CpiObservation, CpiOptionBase, CpiPremiumBasis,
    CpiPremiumQuote, CpiPremiumSlice, CpiPremiumSurface, CpiPremiumTerm, CpiPremiumWings,
    CpiRatioStrike, CpiVolBasis, CpiVolSmileInterpolation, CpiVolSurfaceConfig, CpiVolSurfaceError,
    CpiVolType, DatedCpiCoupon, DatedCpiCouponTerms, DatedCpiLeg, DatedCpiLegTerms, DatedCpiOption,
    DatedCpiOptionTerms, DatedForwardCpiCapFloor, DatedForwardCpiCapFloorTerms,
    DatedMultiplicativeSeasonality, DatedYoyCapFloor, DatedYoyCapFloorTerms, DatedYoyStrike,
    DatedYoySwap, DatedYoySwapTerms, DkCpiCalibrationInstrument, DkCpiMarketQuote, DkError,
    DkNominalParam, DodgsonKainthModel, DodgsonKainthParams, InflationSwapSide, MonthlyCpiHistory,
    MonthlyCpiIndex, MonthlyZeroExtrapolation, MonthlyZeroInflationCurve, MonthlyZeroTerms,
    QuotedCpiVolPoint, SurfaceCpiCapFloorEngine, YoyHistory, YoySwapIndex, cpi_month_offset,
};
use ql_math::quadrature::gauss_legendre;
use ql_time::{
    BitsetCalendar,
    BusinessDayConvention::{ModifiedFollowing, Unadjusted},
    Date, DateGenerationRule, DayCounter, Period, ScheduleBuilder,
};
use std::sync::Arc;

fn d(y: i32, m: u8, day: u8) -> Date {
    Date::from_ymd(y, m, day).unwrap()
}

fn near(got: f64, want: f64, tol: f64) {
    assert!(
        (got - want).abs() <= tol,
        "got {got:.16e} vs want {want:.16e} (diff {:.3e} > tol {tol:.3e})",
        (got - want).abs()
    );
}

/// Probabilists' Gauss-Hermite quadrature nodes and weights for $Z \sim \mathcal{N}(0, 1)$
/// via Golub-Welsch symmetric Jacobi eigendecomposition.
fn gauss_hermite_standard_normal(n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut jacobi = DMatrix::<f64>::zeros(n, n);
    for k in 0..n - 1 {
        let beta = ((k + 1) as f64).sqrt();
        jacobi[(k, k + 1)] = beta;
        jacobi[(k + 1, k)] = beta;
    }
    let eig = SymmetricEigen::new(jacobi);
    let mut pairs: Vec<(f64, f64)> = (0..n)
        .map(|i| {
            let x = eig.eigenvalues[i];
            let v0 = eig.eigenvectors[(0, i)];
            (x, v0 * v0)
        })
        .collect();
    pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
    (
        pairs.iter().map(|p| p.0).collect(),
        pairs.iter().map(|p| p.1).collect(),
    )
}

/// Pure 2D numerical integration over $(z_I, z_n) \sim \mathcal{N}(0, I_2)$ under $\mathbb{Q}^{\text{LGM}}$
/// for option payoffs $\max(\pm(g(z_I, z_n) - K), 0) \cdot \text{RN}(z_n)$, locating the kink $z_I^*(z_n)$
/// per outer Gauss-Hermite node and integrating smooth half-lines with Gauss-Legendre.
fn integrate_2d_lgm_option(
    is_call: bool,
    strike: f64,
    eval_ratio_and_rn: impl Fn(f64, f64) -> (f64, f64),
) -> f64 {
    let (gh_x, gh_w) = gauss_hermite_standard_normal(32);
    let gl = gauss_legendre(32);
    let gl_x = gl.nodes();
    let gl_w = gl.weights();
    let inv_sqrt_2pi = 1.0 / std::f64::consts::TAU.sqrt();

    let integrate_interval = |a: f64, b: f64, z_n: f64| -> f64 {
        if b <= a {
            return 0.0;
        }
        let mid = 0.5 * (a + b);
        let half = 0.5 * (b - a);
        let mut s = 0.0;
        for (&xi, &wi) in gl_x.iter().zip(gl_w) {
            let z_i = mid + half * xi;
            let (r, _) = eval_ratio_and_rn(z_i, z_n);
            let payoff = if is_call {
                (r - strike).max(0.0)
            } else {
                (strike - r).max(0.0)
            };
            let phi_i = (-0.5 * z_i * z_i).exp() * inv_sqrt_2pi;
            s += wi * payoff * phi_i;
        }
        s * half
    };

    let mut total = 0.0;
    for (&z_n, &w_n) in gh_x.iter().zip(&gh_w) {
        let (r0, rn) = eval_ratio_and_rn(0.0, z_n);
        let (r1, _) = eval_ratio_and_rn(1.0, z_n);
        let log_r0 = r0.ln();
        let b_slope = r1.ln() - log_r0;
        let inner = if b_slope.abs() <= 1e-14 {
            if is_call {
                (r0 - strike).max(0.0)
            } else {
                (strike - r0).max(0.0)
            }
        } else {
            let z_star = (strike.ln() - log_r0) / b_slope;
            if is_call {
                let lo = z_star.max(-14.0);
                let mid = (lo + 5.0).min(14.0);
                integrate_interval(lo, mid, z_n) + integrate_interval(mid, 14.0, z_n)
            } else {
                let hi = z_star.min(14.0);
                let mid = (hi - 5.0).max(-14.0);
                integrate_interval(-14.0, mid, z_n) + integrate_interval(mid, hi, z_n)
            }
        };
        total += w_n * rn * inner;
    }
    total
}

fn sample_fixture<T: Real>(
    as_of: Date,
    z_shift: T,
    r_nom: T,
) -> (
    MonthlyCpiIndex,
    MonthlyCpiHistory,
    MonthlyZeroInflationCurve<T>,
    DatedMultiplicativeSeasonality,
    FlatForwardCurve<T>,
    DayCounter,
) {
    let dc = DayCounter::Act365Fixed;
    let idx = MonthlyCpiIndex::eu_hicpxt();
    let base_month = d(2024, 4, 1);
    let base_cpi = 125.0;

    let mut hist_rows = Vec::new();
    for m_off in -24..=0 {
        let m_date = cpi_month_offset(base_month, m_off).unwrap();
        let lvl = base_cpi * (1.022_f64).powf(f64::from(m_off) / 12.0);
        hist_rows.push((m_date, lvl));
    }
    let history = MonthlyCpiHistory::try_new(&idx, hist_rows).unwrap();

    let knot_dates = vec![
        base_month,
        d(2025, 4, 1),
        d(2026, 4, 1),
        d(2027, 4, 1),
        d(2029, 4, 1),
        d(2034, 4, 1),
        d(2039, 4, 1),
    ];
    let base_rates = [0.021, 0.0215, 0.0225, 0.0232, 0.0240, 0.0248, 0.0252];
    let rates: Vec<T> = base_rates
        .iter()
        .map(|&r| T::from_f64(r) + z_shift)
        .collect();

    let terms = MonthlyZeroTerms {
        reference_date: as_of,
        base_month,
        base_cpi,
        clock: dc.clone(),
        seasonality: None,
        extrapolation: MonthlyZeroExtrapolation::Flat,
    };
    let zero_curve = MonthlyZeroInflationCurve::new(terms, knot_dates, rates).unwrap();

    let raw_season = [
        0.996, 0.998, 1.001, 1.003, 1.004, 1.002, 0.999, 0.998, 1.001, 1.002, 0.999, 0.997,
    ];
    let seasonality =
        DatedMultiplicativeSeasonality::from_unnormalized(base_month, raw_season).unwrap();
    let discount = FlatForwardCurve::with_day_counter(as_of, r_nom, dc.clone());

    (idx, history, zero_curve, seasonality, discount, dc)
}

#[allow(clippy::too_many_arguments)]
fn build_synthetic_premium_surface<T: Real>(
    as_of: Date,
    idx: &MonthlyCpiIndex,
    history: &MonthlyCpiHistory,
    zero_curve: &MonthlyZeroInflationCurve<T>,
    seasonality: &DatedMultiplicativeSeasonality,
    discount: &FlatForwardCurve<T>,
    dc: &DayCounter,
    vol_bump: T,
    vol_type: CpiVolType,
) -> (CpiPremiumSurface<T>, Vec<(Date, Vec<f64>)>) {
    let basis = CpiPremiumBasis {
        reference_date: as_of,
        start_date: as_of,
        index: idx.clone(),
        lag_months: 2,
        interpolation: CpiInterpolation::Flat,
        strike_clock: dc.clone(),
    };
    let start_obs = CpiObservation::resolve(as_of, 2, CpiInterpolation::Flat).unwrap();
    let base_cpi: f64 = start_obs
        .level(
            idx,
            as_of,
            history,
            |_| -> Result<f64, ql_inflation::DatedCpiError> { unreachable!() },
        )
        .unwrap();

    let tenors_years = [1, 2, 3, 5, 10];
    let strikes = vec![-0.005, 0.005, 0.015, 0.025, 0.035, 0.045];
    let disc = ql_curves::CashflowDiscount::new(discount, dc, as_of).unwrap();

    let mut slices = Vec::with_capacity(tenors_years.len());
    let mut pillars = Vec::with_capacity(tenors_years.len());

    for &yr in &tenors_years {
        let mat = as_of.add_period(Period::Years(yr), false);
        let pay = mat.add_days(2);
        let expiry = dc.year_fraction(as_of, mat, None, None);
        let end_obs = CpiObservation::resolve(mat, 2, CpiInterpolation::Flat).unwrap();
        let fwd_cpi = end_obs
            .level(idx, as_of, history, |m| {
                let v = zero_curve.monthly_level(m).unwrap()
                    * seasonality
                        .cpi_growth_ratio(zero_curve.terms().base_month, m)
                        .unwrap();
                Ok::<T, ql_inflation::DatedCpiError>(v)
            })
            .unwrap();
        let f_ratio = fwd_cpi / base_cpi;
        let df = disc.at(pay).unwrap();

        let mut quotes = Vec::with_capacity(strikes.len());
        for &k in &strikes {
            let k_gross = T::from_f64((k.ln_1p() * expiry).exp());
            let is_cap = k >= 0.022;
            let base_vol = match vol_type {
                CpiVolType::DisplacedBlack { .. } => {
                    0.018 + 0.0012 * (yr as f64).sqrt() + 0.12 * (k - 0.022).powi(2)
                }
                CpiVolType::Bachelier => {
                    0.020 + 0.0015 * (yr as f64).sqrt() + 0.10 * (k - 0.022).powi(2)
                }
            };
            let sigma = T::from_f64(base_vol) + vol_bump;
            let undisc = vol_type
                .unit_price(f_ratio, k_gross, expiry, sigma, is_cap)
                .unwrap();
            quotes.push(CpiPremiumQuote {
                annual_strike: k,
                is_cap,
                premium: df * undisc,
            });
        }
        slices.push(CpiPremiumSlice {
            term: CpiPremiumTerm {
                maturity: mat,
                payment: pay,
                forward_ratio: f_ratio,
                payment_discount: df,
            },
            quotes,
        });
        pillars.push((mat, strikes.clone()));
    }

    let surface = CpiPremiumSurface::new(basis, slices, CpiPremiumWings::Bounded).unwrap();
    (surface, pillars)
}

#[test]
fn cpi_vol_surface_stripping_reprices_pillars_satisfies_parity_and_prices_coupons() {
    let as_of = d(2024, 6, 1);
    let (idx, history, zero_curve, seasonality, discount, dc) =
        sample_fixture::<f64>(as_of, 0.0, 0.032);

    for vol_type in [
        CpiVolType::black(),
        CpiVolType::DisplacedBlack { shift: 0.30 },
        CpiVolType::Bachelier,
    ] {
        for smile_interp in [
            CpiVolSmileInterpolation::MonotoneCubic,
            CpiVolSmileInterpolation::Linear,
        ] {
            let (prem_surf, pillars) = build_synthetic_premium_surface(
                as_of,
                &idx,
                &history,
                &zero_curve,
                &seasonality,
                &discount,
                &dc,
                0.0,
                vol_type,
            );

            let cfg = CpiVolSurfaceConfig {
                smile_interpolation: smile_interp,
                flat_extrapolate_strike: true,
                flat_extrapolate_time: true,
            };
            let vol_surf = CpiCapFloorTermVolSurface::from_premium_surface(
                &prem_surf, &pillars, vol_type, cfg,
            )
            .unwrap();
            let engine = SurfaceCpiCapFloorEngine::new(&vol_surf);
            let dates = SwapValuationDates::at(as_of);

            // 1. Exact repricing (< 1e-12) of all 30 cap and 30 floor pillar quotes.
            for (mat, strikes) in &pillars {
                let term = prem_surf.pillar_term(*mat).unwrap();
                for &k in strikes {
                    let want = prem_surf.unit_premiums(term, k).unwrap();
                    for is_cap in [true, false] {
                        let opt = DatedCpiOption::new(
                            idx.clone(),
                            DatedCpiOptionTerms {
                                start: as_of,
                                maturity: *mat,
                                payment: term.payment,
                                accrual_clock: dc.clone(),
                                lag_months: 2,
                                interpolation: CpiInterpolation::Flat,
                                base: CpiOptionBase::KnownStart,
                                annual_strike: k,
                                notional: 1.0,
                                is_cap,
                            },
                        )
                        .unwrap();
                        let got = engine
                            .price_cpi_option(
                                &opt,
                                as_of,
                                &history,
                                &zero_curve,
                                Some(&seasonality),
                                &discount,
                                &dc,
                                dates,
                            )
                            .unwrap()
                            .npv;
                        let target = if is_cap { want.cap } else { want.floor };
                        near(got, target, 1e-13);
                    }
                }
            }

            // 2. Put-call parity at off-pillar maturities and off-pillar strikes.
            let disc = ql_curves::CashflowDiscount::new(&discount, &dc, as_of).unwrap();
            for (mat, k) in [
                (d(2025, 12, 1), 0.012),
                (d(2028, 3, 1), 0.028),
                (d(2031, 9, 1), 0.039),
            ] {
                let pay = mat.add_days(2);
                let make_opt = |is_cap| {
                    DatedCpiOption::new(
                        idx.clone(),
                        DatedCpiOptionTerms {
                            start: as_of,
                            maturity: mat,
                            payment: pay,
                            accrual_clock: dc.clone(),
                            lag_months: 2,
                            interpolation: CpiInterpolation::Flat,
                            base: CpiOptionBase::KnownStart,
                            annual_strike: k,
                            notional: 1_000_000.0,
                            is_cap,
                        },
                    )
                    .unwrap()
                };
                let cap_val = engine
                    .price_cpi_option(
                        &make_opt(true),
                        as_of,
                        &history,
                        &zero_curve,
                        Some(&seasonality),
                        &discount,
                        &dc,
                        dates,
                    )
                    .unwrap();
                let flr_val = engine
                    .price_cpi_option(
                        &make_opt(false),
                        as_of,
                        &history,
                        &zero_curve,
                        Some(&seasonality),
                        &discount,
                        &dc,
                        dates,
                    )
                    .unwrap();
                let proj = cap_val.projection.unwrap();
                let df = disc.at(pay).unwrap();
                let want_diff =
                    1_000_000.0 * df * (proj.forward_cpi / proj.base - proj.gross_strike);
                near(cap_val.npv - flr_val.npv, want_diff, 1e-9);
            }
        }
    }

    // 3. Direct ragged `(maturity_date, payment_date, annual_strike, vol)` construction
    //    and cumulative `DatedCpiLeg` / `CappedFlooredCpiCoupon` pricing.
    let ragged_quotes = vec![
        QuotedCpiVolPoint {
            maturity_date: d(2025, 6, 1),
            payment_date: d(2025, 6, 3),
            annual_strike: 0.01,
            vol: 0.020,
        },
        QuotedCpiVolPoint {
            maturity_date: d(2025, 6, 1),
            payment_date: d(2025, 6, 3),
            annual_strike: 0.03,
            vol: 0.021,
        },
        QuotedCpiVolPoint {
            maturity_date: d(2026, 6, 1),
            payment_date: d(2026, 6, 3),
            annual_strike: 0.00,
            vol: 0.022,
        },
        QuotedCpiVolPoint {
            maturity_date: d(2026, 6, 1),
            payment_date: d(2026, 6, 3),
            annual_strike: 0.02,
            vol: 0.0215,
        },
        QuotedCpiVolPoint {
            maturity_date: d(2026, 6, 1),
            payment_date: d(2026, 6, 3),
            annual_strike: 0.04,
            vol: 0.023,
        },
        QuotedCpiVolPoint {
            maturity_date: d(2029, 6, 1),
            payment_date: d(2029, 6, 4),
            annual_strike: 0.01,
            vol: 0.024,
        },
        QuotedCpiVolPoint {
            maturity_date: d(2029, 6, 1),
            payment_date: d(2029, 6, 4),
            annual_strike: 0.025,
            vol: 0.0235,
        },
        QuotedCpiVolPoint {
            maturity_date: d(2029, 6, 1),
            payment_date: d(2029, 6, 4),
            annual_strike: 0.045,
            vol: 0.025,
        },
    ];
    let vol_basis = CpiVolBasis {
        reference_date: as_of,
        start_date: as_of,
        index: idx.clone(),
        lag_months: 2,
        interpolation: CpiInterpolation::Flat,
        clock: dc.clone(),
    };
    let ragged_surf = CpiCapFloorTermVolSurface::from_quoted_grid(
        vol_basis,
        CpiVolType::black(),
        CpiVolSurfaceConfig::default(),
        &ragged_quotes,
        &history,
        &zero_curve,
        Some(&seasonality),
    )
    .unwrap();
    let ragged_eng = SurfaceCpiCapFloorEngine::new(&ragged_surf);

    let cal = Arc::new(BitsetCalendar::weekend_only());
    let sched = ScheduleBuilder::new(as_of, d(2029, 6, 1), Period::Years(1), cal.clone())
        .convention(Unadjusted)
        .termination_convention(Unadjusted)
        .rule(DateGenerationRule::Forward)
        .try_build()
        .unwrap();
    let leg = DatedCpiLeg::from_schedule(
        &sched,
        DatedCpiLegTerms {
            index: idx.clone(),
            tenor: Period::Years(1),
            day_counter: dc.clone(),
            payment: SwapPayment {
                calendar: &cal,
                convention: Unadjusted,
                lag_business_days: 0,
            },
            ex_coupon: None,
            observation_lag_months: 2,
            interpolation: CpiInterpolation::Flat,
            base: CpiCouponBase::ContractBaseDate(as_of),
            notionals: vec![100.0],
            real_rates: vec![0.02],
            gearings: vec![1.0],
            spreads: vec![0.0],
            caps: vec![Some(0.032)],
            floors: vec![Some(0.015)],
            strike_mode: CpiCouponStrikeMode::CouponRate,
            redemption: CpiLegRedemption::GrowthOnly,
        },
    )
    .unwrap();
    let leg_val = ragged_eng
        .price_cpi_leg(
            &leg,
            as_of,
            &history,
            &zero_curve,
            Some(&seasonality),
            &discount,
            &dc,
            SwapValuationDates::at(as_of),
        )
        .unwrap();
    let stripped_val = ragged_eng
        .price_stripped_cpi_leg(
            &leg.stripped(),
            as_of,
            &history,
            &zero_curve,
            Some(&seasonality),
            &discount,
            &dc,
            SwapValuationDates::at(as_of),
        )
        .unwrap();
    near(
        leg_val.vanilla_coupon_npv + stripped_val.npv,
        leg_val.coupon_npv,
        1e-13,
    );

    // Single-coupon check against standalone DatedCpiOption.
    let cpn_under = DatedCpiCoupon::new(
        &idx,
        DatedCpiCouponTerms {
            payment_date: d(2026, 6, 3),
            accrual_start: as_of,
            accrual_end: d(2026, 6, 1),
            reference_start: None,
            reference_end: None,
            ex_coupon_date: None,
            day_counter: dc.clone(),
            lag_months: 2,
            interpolation: CpiInterpolation::Flat,
            base: CpiCouponBase::ContractBaseDate(as_of),
            notional: 1.0,
            real_rate: 1.0,
            gearing: 1.0,
            spread: 0.0,
        },
    )
    .unwrap();
    let tau_2y = cpn_under.accrual_fraction();
    let k_ann = 0.024_f64;
    let k_ratio = (1.0 + k_ann).powf(tau_2y);
    let capped_cpn = CappedFlooredCpiCoupon::new(
        cpn_under,
        Some(k_ratio),
        None,
        CpiCouponStrikeMode::IndexRatio,
    )
    .unwrap();
    let cpn_v = ragged_eng
        .price_capped_floored_coupon(
            &capped_cpn,
            as_of,
            &history,
            &zero_curve,
            Some(&seasonality),
            &discount,
            &dc,
            SwapValuationDates::at(as_of),
        )
        .unwrap();
    let standalone_cap = DatedCpiOption::new(
        idx,
        DatedCpiOptionTerms {
            start: as_of,
            maturity: d(2026, 6, 1),
            payment: d(2026, 6, 3),
            accrual_clock: dc.clone(),
            lag_months: 2,
            interpolation: CpiInterpolation::Flat,
            base: CpiOptionBase::KnownStart,
            annual_strike: k_ann,
            notional: tau_2y,
            is_cap: true,
        },
    )
    .unwrap();
    let cap_v = ragged_eng
        .price_cpi_option(
            &standalone_cap,
            as_of,
            &history,
            &zero_curve,
            Some(&seasonality),
            &discount,
            &dc,
            SwapValuationDates::at(as_of),
        )
        .unwrap();
    near(cpn_v.vanilla_npv - cpn_v.npv, cap_v.npv, 1e-14);
}

#[test]
fn cpi_vol_surface_rejects_calendar_arbitrage_and_matches_fd_on_dual_dual2_tapevar() {
    let as_of = d(2024, 6, 1);
    let (idx, history, zero_curve, seasonality, _discount, dc) =
        sample_fixture::<f64>(as_of, 0.0, 0.032);

    // 1. Calendar arbitrage rejection: 2Y total variance < 1Y total variance (0.01^2 * 2 < 0.03^2 * 1).
    let bad_quotes = vec![
        QuotedCpiVolPoint {
            maturity_date: d(2025, 6, 1),
            payment_date: d(2025, 6, 3),
            annual_strike: 0.01,
            vol: 0.030,
        },
        QuotedCpiVolPoint {
            maturity_date: d(2025, 6, 1),
            payment_date: d(2025, 6, 3),
            annual_strike: 0.03,
            vol: 0.030,
        },
        QuotedCpiVolPoint {
            maturity_date: d(2026, 6, 1),
            payment_date: d(2026, 6, 3),
            annual_strike: 0.01,
            vol: 0.015,
        },
        QuotedCpiVolPoint {
            maturity_date: d(2026, 6, 1),
            payment_date: d(2026, 6, 3),
            annual_strike: 0.03,
            vol: 0.015,
        },
    ];
    let basis = CpiVolBasis {
        reference_date: as_of,
        start_date: as_of,
        index: idx,
        lag_months: 2,
        interpolation: CpiInterpolation::Flat,
        clock: dc,
    };
    let err = CpiCapFloorTermVolSurface::from_quoted_grid(
        basis,
        CpiVolType::black(),
        CpiVolSurfaceConfig::default(),
        &bad_quotes,
        &history,
        &zero_curve,
        Some(&seasonality),
    )
    .unwrap_err();
    assert!(matches!(err, CpiVolSurfaceError::CalendarArbitrage { .. }));

    // 2. Dual, Dual2, and TapeVar AD verification through `from_premium_surface` IFT inversion
    //    + variance interpolation + `SurfaceCpiCapFloorEngine::price_cpi_option`.
    fn eval_pipeline<T: Real>(vol_type: CpiVolType, p: [T; 3]) -> T {
        let as_of = d(2024, 6, 1);
        let (idx, history, zero_curve, seasonality, discount, dc) =
            sample_fixture::<T>(as_of, p[0], p[1]);
        let (prem_surf, pillars) = build_synthetic_premium_surface(
            as_of,
            &idx,
            &history,
            &zero_curve,
            &seasonality,
            &discount,
            &dc,
            p[2],
            vol_type,
        );
        let vol_surf = CpiCapFloorTermVolSurface::from_premium_surface(
            &prem_surf,
            &pillars,
            vol_type,
            CpiVolSurfaceConfig::default(),
        )
        .unwrap();
        let eng = SurfaceCpiCapFloorEngine::new(&vol_surf);
        let query_opt = DatedCpiOption::new(
            idx,
            DatedCpiOptionTerms {
                start: as_of,
                maturity: d(2028, 1, 1),
                payment: d(2028, 1, 4),
                accrual_clock: dc.clone(),
                lag_months: 2,
                interpolation: CpiInterpolation::Flat,
                base: CpiOptionBase::KnownStart,
                annual_strike: T::from_f64(0.027),
                notional: T::from_f64(100.0),
                is_cap: true,
            },
        )
        .unwrap();
        eng.price_cpi_option(
            &query_opt,
            as_of,
            &history,
            &zero_curve,
            Some(&seasonality),
            &discount,
            &dc,
            SwapValuationDates::at(as_of),
        )
        .unwrap()
        .npv
    }

    for vol_type in [
        CpiVolType::DisplacedBlack { shift: 0.20 },
        CpiVolType::Bachelier,
    ] {
        let x0 = [0.0_f64, 0.032, 0.0];

        // Dual<3>
        let d_in: [Dual<3>; 3] = std::array::from_fn(|i| Dual::variable(x0[i], i));
        let d_out = eval_pipeline(vol_type, d_in);

        // Dual2<3>
        let d2_in: [Dual2<3>; 3] = std::array::from_fn(|i| Dual2::variable(x0[i], i));
        let d2_out = eval_pipeline(vol_type, d2_in);

        // TapeVar
        let guard = TapeScope::guard();
        let t_in: [TapeVar; 3] =
            std::array::from_fn(|i| TapeScope::with_active(|t| t.input(x0[i])));
        let t_out = eval_pipeline(vol_type, t_in);
        let adj = TapeScope::gradient_from(t_out);
        let tape_grad: [f64; 3] = std::array::from_fn(|i| adj.gradient(t_in[i]));
        let mut tape = guard.stop().unwrap();
        tape.clear();

        near(d_out.val, d2_out.val, 1e-14);
        near(t_out.val, d2_out.val, 1e-14);

        let h = 1e-6;
        for i in 0..3 {
            let step = |s: f64| {
                let mut x = x0;
                x[i] += s;
                eval_pipeline(vol_type, x)
            };
            let fp1 = step(h);
            let fm1 = step(-h);
            let fp2 = step(2.0 * h);
            let fm2 = step(-2.0 * h);
            let fd1 = (8.0 * (fp1 - fm1) - (fp2 - fm2)) / (12.0 * h);

            let h2 = 1e-4;
            let fd2_ii = (-step(2.0 * h2) + 16.0 * step(h2) - 30.0 * d2_out.val + 16.0 * step(-h2)
                - step(-2.0 * h2))
                / (12.0 * h2 * h2);

            let ad_tol = 1e-13 * d2_out.d1[i].abs().max(1.0);
            near(d_out.d[i], d2_out.d1[i], ad_tol);
            near(tape_grad[i], d2_out.d1[i], ad_tol);
            near(d2_out.d1[i], fd1, 1e-7 * d2_out.d1[i].abs().max(1.0));
            near(
                d2_out.d2[i][i],
                fd2_ii,
                1e-6 * d2_out.d2[i][i].abs().max(1.0),
            );

            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let gp = eval_pipeline(
                vol_type,
                std::array::from_fn(|k| Dual::<3>::variable(xp[k], k)),
            );
            let gm = eval_pipeline(
                vol_type,
                std::array::from_fn(|k| Dual::<3>::variable(xm[k], k)),
            );
            for j in 0..3 {
                let hess_ij_fd = (gp.d[j] - gm.d[j]) / (2.0 * h);
                near(
                    d2_out.d2[i][j],
                    hess_ij_fd,
                    1e-7 * d2_out.d2[i][j].abs().max(1.0),
                );
            }
        }
    }
}

#[test]
fn dodgson_kainth_martingale_and_analytic_engines_match_2d_gauss_hermite() {
    let as_of = d(2024, 6, 1);
    let (idx, history, zero_curve, seasonality, discount, dc) =
        sample_fixture::<f64>(as_of, 0.0, 0.035);

    let step_dates = vec![d(2025, 6, 1), d(2027, 6, 1), d(2030, 6, 1)];
    let (gh_x, gh_w) = gauss_hermite_standard_normal(32);

    for rho in [-0.60, 0.0, 0.72] {
        let model = DodgsonKainthModel::new(DodgsonKainthParams {
            reference_date: as_of,
            clock: dc.clone(),
            nominal: DkNominalParam::hull_white_piecewise(
                vec![d(2026, 6, 1), d(2029, 6, 1)],
                vec![0.0085, 0.0105, 0.0115],
                0.03,
            ),
            step_dates: step_dates.clone(),
            alphas_i: vec![0.012, 0.015, 0.018, 0.020],
            kappa_i: 0.04,
            rho_nominal_inflation: rho,
        })
        .unwrap();

        // 1. Martingale test: E^{T_pay}[I(T_obs)] via 2D Gauss-Hermite over (z_I, z_n)
        //    both under Q^{T_pay} directly and under Q^{LGM} Radon-Nikodym density,
        //    at t = T_obs and intermediate t < T_obs, across payment lags.
        for (t_cond, t_obs, t_pay) in [
            (3.5, 3.5, 3.5),
            (3.5, 3.5, 4.0),
            (1.75, 4.25, 4.75),
            (6.5, 6.5, 7.25),
        ] {
            let i0_obs = 142.5_f64;
            let exact_fwd = model
                .cpi_forward_under_payment_measure(t_obs, t_pay, i0_obs)
                .unwrap();

            let mut gh_tpay = 0.0;
            let mut gh_lgm = 0.0;
            for (&zi, &wi) in gh_x.iter().zip(&gh_w) {
                for (&zn, &wn) in gh_x.iter().zip(&gh_w) {
                    let w = wi * wn;
                    let c_tpay = model
                        .conditional_cpi_forward(t_cond, t_obs, t_pay, i0_obs, zi, zn)
                        .unwrap();
                    let (c_lgm, rn) = model
                        .conditional_cpi_and_measure_density(t_cond, t_obs, t_pay, i0_obs, zi, zn)
                        .unwrap();
                    gh_tpay += w * c_tpay;
                    gh_lgm += w * c_lgm * rn;
                }
            }
            near(gh_tpay, exact_fwd, 1e-12);
            near(gh_lgm, exact_fwd, 1e-12);
        }

        let cpi_engine = AnalyticDkCpiCapFloorEngine::new(&model);
        let yoy_engine = AnalyticDkYoyCapFloorEngine::new(&model);
        let dates = SwapValuationDates::at(as_of);
        let disc = ql_curves::CashflowDiscount::new(&discount, &dc, as_of).unwrap();

        // 2. Spot-base `AnalyticDkCpiCapFloorEngine` vs 2D Gauss-Hermite integration (< 1e-11).
        for (mat, pay_delay_days, strike_ann, is_cap) in [
            (d(2027, 6, 1), 0, 0.022, true),
            (d(2027, 6, 1), 90, 0.025, false),
            (d(2031, 6, 1), 120, 0.018, true),
            (d(2031, 6, 1), 120, 0.032, false),
        ] {
            let pay = mat.add_days(pay_delay_days);
            let opt = DatedCpiOption::new(
                idx.clone(),
                DatedCpiOptionTerms {
                    start: as_of,
                    maturity: mat,
                    payment: pay,
                    accrual_clock: dc.clone(),
                    lag_months: 2,
                    interpolation: CpiInterpolation::Flat,
                    base: CpiOptionBase::KnownStart,
                    annual_strike: strike_ann,
                    notional: 100.0,
                    is_cap,
                },
            )
            .unwrap();

            let analytic = cpi_engine
                .price_cpi_option(
                    &opt,
                    as_of,
                    &history,
                    &zero_curve,
                    Some(&seasonality),
                    &discount,
                    &dc,
                    dates,
                )
                .unwrap();

            let base_cpi = analytic.projection.unwrap().base;
            let k_gross = analytic.projection.unwrap().gross_strike;
            let end_obs = opt.observation();
            let i0_end = end_obs
                .level(&idx, as_of, &history, |m| {
                    let v = zero_curve.monthly_level(m).unwrap()
                        * seasonality
                            .cpi_growth_ratio(zero_curve.terms().base_month, m)
                            .unwrap();
                    Ok::<f64, ql_inflation::DatedCpiError>(v)
                })
                .unwrap();
            let t_obs = dc.year_fraction(as_of, mat, None, None);
            let t_pay = dc.year_fraction(as_of, pay, None, None);
            let df = disc.at(pay).unwrap();

            let num_undisc = integrate_2d_lgm_option(is_cap, k_gross, |zi, zn| {
                let (cpi_t_obs, rn) = model
                    .conditional_cpi_and_measure_density(t_obs, t_obs, t_pay, i0_end, zi, zn)
                    .unwrap();
                (cpi_t_obs / base_cpi, rn)
            });
            near(analytic.npv, 100.0 * df * num_undisc, 1e-12);
        }

        // 3. Forward-starting `DatedForwardCpiCapFloor` (I(T_2)/I(T_1), 0 < T_1 < T_2)
        //    vs 2D Gauss-Hermite integration (< 1e-11).
        for (start_d, mat_d, pay_delay_days, strike_ann, is_cap) in [
            (d(2026, 6, 1), d(2029, 6, 1), 0, 0.023, true),
            (d(2026, 6, 1), d(2029, 6, 1), 90, 0.026, false),
            (d(2027, 6, 1), d(2032, 6, 1), 150, 0.020, true),
        ] {
            let pay = mat_d.add_days(pay_delay_days);
            let fwd_opt = DatedForwardCpiCapFloor::new(
                idx.clone(),
                DatedForwardCpiCapFloorTerms {
                    start: start_d,
                    maturity: mat_d,
                    payment: pay,
                    accrual_clock: dc.clone(),
                    lag_months: 2,
                    interpolation: CpiInterpolation::Flat,
                    base: CpiForwardBase::ObservedStart,
                    strike: CpiRatioStrike::AnnualRate(strike_ann),
                    notional: 100.0,
                    is_cap,
                },
            )
            .unwrap();

            let analytic = cpi_engine
                .price_forward_cpi_option(
                    &fwd_opt,
                    as_of,
                    &history,
                    &zero_curve,
                    Some(&seasonality),
                    &discount,
                    &dc,
                    dates,
                )
                .unwrap();

            let proj = analytic.projection.unwrap();
            let t1 = dc.year_fraction(as_of, start_d, None, None);
            let t2 = dc.year_fraction(as_of, mat_d, None, None);
            let t_pay = dc.year_fraction(as_of, pay, None, None);
            let df = disc.at(pay).unwrap();

            let i0_1 = fwd_opt
                .start_observation()
                .unwrap()
                .level(&idx, as_of, &history, |m| {
                    let v = zero_curve.monthly_level(m).unwrap()
                        * seasonality
                            .cpi_growth_ratio(zero_curve.terms().base_month, m)
                            .unwrap();
                    Ok::<f64, ql_inflation::DatedCpiError>(v)
                })
                .unwrap();
            let i0_2 = fwd_opt
                .end_observation()
                .level(&idx, as_of, &history, |m| {
                    let v = zero_curve.monthly_level(m).unwrap()
                        * seasonality
                            .cpi_growth_ratio(zero_curve.terms().base_month, m)
                            .unwrap();
                    Ok::<f64, ql_inflation::DatedCpiError>(v)
                })
                .unwrap();

            let num_undisc = integrate_2d_lgm_option(is_cap, proj.gross_strike, |zi, zn| {
                model
                    .sample_lgm_ratio_and_measure_density(t1, t2, t_pay, i0_1, i0_2, zi, zn)
                    .unwrap()
            });
            near(analytic.npv, 100.0 * df * num_undisc, 1e-12);
        }

        // 4. `AnalyticDkYoyCapFloorEngine` (YoY Swap + YoY Cap/Floor/Collar) vs 2D Gauss-Hermite
        //    and exact YoY put-call-swap parity across payment lags!
        let cal = Arc::new(BitsetCalendar::weekend_only());
        let yoy_sched = ScheduleBuilder::new(as_of, d(2029, 6, 1), Period::Years(1), cal.clone())
            .convention(Unadjusted)
            .termination_convention(Unadjusted)
            .rule(DateGenerationRule::Forward)
            .try_build()
            .unwrap();
        let pay_rule = SwapPayment {
            calendar: &cal,
            convention: ModifiedFollowing,
            lag_business_days: 40,
        };
        let yoy_idx = YoySwapIndex::Ratio(idx.clone());
        let yoy_hist = YoyHistory::Ratio(&history);

        let k_yoy = 0.024_f64;
        let yoy_swap = DatedYoySwap::from_schedules(
            &yoy_sched,
            &yoy_sched,
            DatedYoySwapTerms {
                index: yoy_idx.clone(),
                side: InflationSwapSide::PayFixed,
                notional: 100.0,
                fixed_tenor: Period::Years(1),
                yoy_tenor: Period::Years(1),
                fixed_clock: dc.clone(),
                yoy_clock: dc.clone(),
                fixed_payment: pay_rule,
                yoy_payment: pay_rule,
                observation_lag_months: 2,
                interpolation: CpiInterpolation::Flat,
            },
        )
        .unwrap();
        let swap_val = yoy_engine
            .price_yoy_swap(
                &yoy_swap,
                as_of,
                yoy_hist,
                &zero_curve,
                Some(&seasonality),
                &discount,
                &dc,
                dates,
                k_yoy,
                0.0,
            )
            .unwrap();

        let make_yoy_cf = |strikes| {
            DatedYoyCapFloor::from_schedule(
                &yoy_sched,
                DatedYoyCapFloorTerms {
                    index: yoy_idx.clone(),
                    notional: 100.0,
                    yoy_tenor: Period::Years(1),
                    yoy_clock: dc.clone(),
                    yoy_payment: pay_rule,
                    observation_lag_months: 2,
                    interpolation: CpiInterpolation::Flat,
                    gearing: 1.0,
                    spread: 0.0,
                    strikes,
                },
            )
            .unwrap()
        };
        let cap_cf = make_yoy_cf(DatedYoyStrike::Cap(k_yoy));
        let flr_cf = make_yoy_cf(DatedYoyStrike::Floor(k_yoy));
        let clr_cf = make_yoy_cf(DatedYoyStrike::Collar {
            cap: 0.030,
            floor: 0.018,
        });

        let cap_val = yoy_engine
            .price_yoy_capfloor(
                &cap_cf,
                as_of,
                yoy_hist,
                &zero_curve,
                Some(&seasonality),
                &discount,
                &dc,
                dates,
            )
            .unwrap();
        let flr_val = yoy_engine
            .price_yoy_capfloor(
                &flr_cf,
                as_of,
                yoy_hist,
                &zero_curve,
                Some(&seasonality),
                &discount,
                &dc,
                dates,
            )
            .unwrap();
        let clr_val = yoy_engine
            .price_yoy_capfloor(
                &clr_cf,
                as_of,
                yoy_hist,
                &zero_curve,
                Some(&seasonality),
                &discount,
                &dc,
                dates,
            )
            .unwrap();

        // Exact YoY put-call-swap parity and collar decomposition!
        near(cap_val.npv - flr_val.npv, swap_val.npv, 1e-12);
        near(
            cap_val.atm_yoy_swap_rate.unwrap(),
            swap_val.fair_fixed_rate.unwrap(),
            1e-14,
        );

        let cap30 = yoy_engine
            .price_yoy_capfloor(
                &make_yoy_cf(DatedYoyStrike::Cap(0.030)),
                as_of,
                yoy_hist,
                &zero_curve,
                Some(&seasonality),
                &discount,
                &dc,
                dates,
            )
            .unwrap();
        let flr18 = yoy_engine
            .price_yoy_capfloor(
                &make_yoy_cf(DatedYoyStrike::Floor(0.018)),
                as_of,
                yoy_hist,
                &zero_curve,
                Some(&seasonality),
                &discount,
                &dc,
                dates,
            )
            .unwrap();
        near(clr_val.npv, cap30.npv - flr18.npv, 1e-13);

        // Compare every YoY coupon & caplet against 2D Gauss-Hermite integration over (z_I, z_n)!
        let mut gh_yoy_leg_npv = 0.0;
        for (i, let_row) in cap_cf.optionlets().iter().enumerate() {
            let m_curr = let_row.observation.first_month();
            let m_prev = cpi_month_offset(m_curr, -12).unwrap();
            let resolve_i0_and_t = |m: Date| -> (f64, f64) {
                if let Some(h_val) = idx.historical_level(m, as_of, &history).unwrap() {
                    (h_val, 0.0)
                } else {
                    let mut v = zero_curve.monthly_level(m).unwrap();
                    v *= seasonality
                        .cpi_growth_ratio(zero_curve.terms().base_month, m)
                        .unwrap();
                    let sim_d = cpi_month_offset(m, 2).unwrap();
                    (v, dc.year_fraction(as_of, sim_d, None, None))
                }
            };
            let (i0_prev, t1) = resolve_i0_and_t(m_prev);
            let (i0_curr, t2) = resolve_i0_and_t(m_curr);
            let t_pay = dc.year_fraction(as_of, let_row.payment_date, None, None);
            let df = disc.at(let_row.payment_date).unwrap();
            let scale = df * let_row.accrual_fraction * let_row.notional;

            // Expected YoY rate via 32x32 Gauss-Hermite
            let mut gh_ratio = 0.0;
            for (&zi, &wi) in gh_x.iter().zip(&gh_w) {
                for (&zn, &wn) in gh_x.iter().zip(&gh_w) {
                    let (r, rn) = model
                        .sample_lgm_ratio_and_measure_density(
                            t1, t2, t_pay, i0_prev, i0_curr, zi, zn,
                        )
                        .unwrap();
                    gh_ratio += wi * wn * r * rn;
                }
            }
            near(
                cap_val.optionlets[i].forward.unwrap(),
                gh_ratio - 1.0,
                1e-13,
            );
            gh_yoy_leg_npv += scale * (gh_ratio - 1.0);

            // Caplet PV via 2D numerical integration
            let gh_caplet_unit = integrate_2d_lgm_option(true, 1.0 + k_yoy, |zi, zn| {
                model
                    .sample_lgm_ratio_and_measure_density(t1, t2, t_pay, i0_prev, i0_curr, zi, zn)
                    .unwrap()
            });
            near(cap_val.optionlets[i].npv, scale * gh_caplet_unit, 1e-12);
        }
        near(swap_val.yoy_leg_npv, gh_yoy_leg_npv, 1e-12);
    }

    // Also verify LgmGrid nominal constructor reproduces constant-kappa=0 HullWhite identically!
    let hw_zero = DodgsonKainthModel::new(DodgsonKainthParams {
        reference_date: as_of,
        clock: dc.clone(),
        nominal: DkNominalParam::hull_white_constant(0.01, 0.0),
        step_dates: vec![d(2026, 6, 1)],
        alphas_i: vec![0.014, 0.018],
        kappa_i: 0.0,
        rho_nominal_inflation: -0.45,
    })
    .unwrap();
    let t_grid = dc.year_fraction(as_of, d(2026, 6, 1), None, None);
    let lgm_grid = DodgsonKainthModel::new(DodgsonKainthParams {
        reference_date: as_of,
        clock: dc,
        nominal: DkNominalParam::LgmGrid {
            step_dates: vec![d(2026, 6, 1)],
            h_knots: vec![t_grid],
            zeta_knots: vec![0.01 * 0.01 * t_grid],
        },
        step_dates: vec![d(2026, 6, 1)],
        alphas_i: vec![0.014, 0.018],
        kappa_i: 0.0,
        rho_nominal_inflation: -0.45,
    })
    .unwrap();
    let (r_hw, v_hw, _) = hw_zero
        .forward_ratio_moments(1.5, 4.0, 4.5, 130.0, 145.0)
        .unwrap();
    let (r_grid, v_grid, _) = lgm_grid
        .forward_ratio_moments(1.5, 4.0, 4.5, 130.0, 145.0)
        .unwrap();
    near(r_hw, r_grid, 1e-14);
    near(v_hw, v_grid, 1e-14);
}

#[test]
fn dodgson_kainth_calibration_reprices_quotes_detects_arbitrage_and_matches_ad_at_zero_reversion() {
    let as_of = d(2024, 6, 1);
    let (idx, history, zero_curve, seasonality, discount, dc) =
        sample_fixture::<f64>(as_of, 0.0, 0.032);
    let dates = SwapValuationDates::at(as_of);

    // Generate target market quotes from a true piecewise DK model with payment lag.
    let true_model = DodgsonKainthModel::new(DodgsonKainthParams {
        reference_date: as_of,
        clock: dc.clone(),
        nominal: DkNominalParam::hull_white_constant(0.0095, 0.025),
        step_dates: vec![d(2025, 6, 1), d(2026, 6, 1), d(2029, 6, 1)],
        alphas_i: vec![0.011, 0.014, 0.017, 0.019],
        kappa_i: 0.035,
        rho_nominal_inflation: 0.45,
    })
    .unwrap();
    let true_eng = AnalyticDkCpiCapFloorEngine::new(&true_model);

    let specs = [
        (d(2025, 6, 1), d(2025, 6, 10), 0.021, true),
        (d(2026, 6, 1), d(2026, 6, 12), 0.024, false),
        (d(2029, 6, 1), d(2029, 6, 15), 0.026, true),
        (d(2034, 6, 1), d(2034, 6, 15), 0.023, false),
    ];

    let mut cal_instruments = Vec::with_capacity(specs.len());
    let mut target_pvs = Vec::with_capacity(specs.len());
    for &(mat, pay, k, is_cap) in &specs {
        let opt = DatedCpiOption::new(
            idx.clone(),
            DatedCpiOptionTerms {
                start: as_of,
                maturity: mat,
                payment: pay,
                accrual_clock: dc.clone(),
                lag_months: 2,
                interpolation: CpiInterpolation::Flat,
                base: CpiOptionBase::KnownStart,
                annual_strike: k,
                notional: 100.0,
                is_cap,
            },
        )
        .unwrap();
        let pv = true_eng
            .price_cpi_option(
                &opt,
                as_of,
                &history,
                &zero_curve,
                Some(&seasonality),
                &discount,
                &dc,
                dates,
            )
            .unwrap()
            .npv;
        target_pvs.push(pv);
        cal_instruments.push(DkCpiCalibrationInstrument {
            option: opt,
            quote: DkCpiMarketQuote::Premium(pv),
        });
    }

    // 1. Sequential calibration recovers true piecewise alphas and reprices all quotes to < 1e-14.
    let calibrated = DodgsonKainthModel::calibrate_cpi_capfloors(
        as_of,
        dc.clone(),
        DkNominalParam::hull_white_constant(0.0095, 0.025),
        0.035,
        0.45,
        &cal_instruments,
        &history,
        &zero_curve,
        Some(&seasonality),
        &discount,
        &dc,
        dates,
    )
    .unwrap();
    for (&got_a, &want_a) in calibrated.alphas_i().iter().zip(true_model.alphas_i()) {
        near(got_a, want_a, 1e-12);
    }
    let cal_eng = AnalyticDkCpiCapFloorEngine::new(&calibrated);
    for (inst, &want_pv) in cal_instruments.iter().zip(&target_pvs) {
        let repriced = cal_eng
            .price_cpi_option(
                &inst.option,
                as_of,
                &history,
                &zero_curve,
                Some(&seasonality),
                &discount,
                &dc,
                dates,
            )
            .unwrap()
            .npv;
        near(repriced, want_pv, 1e-13);
    }

    // 2. Calendar arbitrage detection when pillar 1 quote implies smaller total variance than pillar 0.
    let mut bad_instruments = cal_instruments.clone();
    bad_instruments[0].quote = DkCpiMarketQuote::TotalVariance(0.0040);
    bad_instruments[1].quote = DkCpiMarketQuote::TotalVariance(0.0015);
    let arb_err = DodgsonKainthModel::calibrate_cpi_capfloors(
        as_of,
        dc,
        DkNominalParam::hull_white_constant(0.0095, 0.025),
        0.035,
        0.45,
        &bad_instruments,
        &history,
        &zero_curve,
        Some(&seasonality),
        &discount,
        &DayCounter::Act365Fixed,
        dates,
    )
    .unwrap_err();
    assert!(matches!(
        arb_err,
        DkError::CalendarArbitrage {
            pillar_index: 1,
            ..
        }
    ));

    // 3. Multivariate IFT AD verification (`Dual`, `Dual2`, `TapeVar`) wrt market quotes,
    //    curves, and (kappa_I, kappa_n, sigma_n, rho_{n,I}), INCLUDING AT kappa_I = 0 & kappa_n = 0!
    //    p = [quote_bump, z_curve_shift, r_nom, kappa_i, kappa_n, sigma_n, rho_ni]
    fn calibrated_portfolio_npv<T: Real>(base_pvs: [f64; 3], p: [T; 7]) -> T {
        let as_of = d(2024, 6, 1);
        let (idx, history, zero_curve, seasonality, discount, dc) =
            sample_fixture::<T>(as_of, p[1], p[2]);
        let dates = SwapValuationDates::at(as_of);

        let cal_specs = [
            (d(2025, 6, 1), d(2025, 6, 10), 0.021, true, base_pvs[0], 1.0),
            (
                d(2027, 6, 1),
                d(2027, 6, 12),
                0.024,
                false,
                base_pvs[1],
                0.7,
            ),
            (d(2030, 6, 1), d(2030, 6, 15), 0.025, true, base_pvs[2], 1.3),
        ];
        let instruments: Vec<DkCpiCalibrationInstrument<T>> = cal_specs
            .into_iter()
            .map(|(mat, pay, k, is_cap, pv0, w)| {
                let opt = DatedCpiOption::new(
                    idx.clone(),
                    DatedCpiOptionTerms {
                        start: as_of,
                        maturity: mat,
                        payment: pay,
                        accrual_clock: dc.clone(),
                        lag_months: 2,
                        interpolation: CpiInterpolation::Flat,
                        base: CpiOptionBase::KnownStart,
                        annual_strike: T::from_f64(k),
                        notional: T::from_f64(100.0),
                        is_cap,
                    },
                )
                .unwrap();
                DkCpiCalibrationInstrument {
                    option: opt,
                    quote: DkCpiMarketQuote::Premium(T::from_f64(pv0) + p[0] * w),
                }
            })
            .collect();

        let model = DodgsonKainthModel::calibrate_cpi_capfloors(
            as_of,
            dc.clone(),
            DkNominalParam::hull_white_constant(p[5], p[4]),
            p[3],
            p[6],
            &instruments,
            &history,
            &zero_curve,
            Some(&seasonality),
            &discount,
            &dc,
            dates,
        )
        .unwrap();

        let cpi_eng = AnalyticDkCpiCapFloorEngine::new(&model);
        let fwd_opt = DatedForwardCpiCapFloor::new(
            idx.clone(),
            DatedForwardCpiCapFloorTerms {
                start: d(2026, 6, 1),
                maturity: d(2029, 6, 1),
                payment: d(2029, 9, 1),
                accrual_clock: dc.clone(),
                lag_months: 2,
                interpolation: CpiInterpolation::Flat,
                base: CpiForwardBase::ObservedStart,
                strike: CpiRatioStrike::AnnualRate(T::from_f64(0.023)),
                notional: T::from_f64(100.0),
                is_cap: true,
            },
        )
        .unwrap();
        let fwd_pv = cpi_eng
            .price_forward_cpi_option(
                &fwd_opt,
                as_of,
                &history,
                &zero_curve,
                Some(&seasonality),
                &discount,
                &dc,
                dates,
            )
            .unwrap()
            .npv;

        let yoy_eng = AnalyticDkYoyCapFloorEngine::new(&model);
        let cal = Arc::new(BitsetCalendar::weekend_only());
        let sched = ScheduleBuilder::new(as_of, d(2029, 6, 1), Period::Years(1), cal.clone())
            .convention(Unadjusted)
            .termination_convention(Unadjusted)
            .rule(DateGenerationRule::Forward)
            .try_build()
            .unwrap();
        let yoy_cf = DatedYoyCapFloor::from_schedule(
            &sched,
            DatedYoyCapFloorTerms {
                index: YoySwapIndex::Ratio(idx),
                notional: 100.0,
                yoy_tenor: Period::Years(1),
                yoy_clock: dc.clone(),
                yoy_payment: SwapPayment {
                    calendar: &cal,
                    convention: Unadjusted,
                    lag_business_days: 20,
                },
                observation_lag_months: 2,
                interpolation: CpiInterpolation::Flat,
                gearing: T::one(),
                spread: T::zero(),
                strikes: DatedYoyStrike::Cap(T::from_f64(0.024)),
            },
        )
        .unwrap();
        let yoy_pv = yoy_eng
            .price_yoy_capfloor(
                &yoy_cf,
                as_of,
                YoyHistory::Ratio(&history),
                &zero_curve,
                Some(&seasonality),
                &discount,
                &dc,
                dates,
            )
            .unwrap()
            .npv;

        fwd_pv + yoy_pv
    }

    for (kappa_i0, kappa_n0) in [(0.04, 0.03), (0.0, 0.0)] {
        // Compute clean feasible base calibration quotes at this regime.
        let (_, hist0, zc0, seas0, disc0, dc0) = sample_fixture::<f64>(as_of, 0.0, 0.032);
        let ref_m = DodgsonKainthModel::new(DodgsonKainthParams {
            reference_date: as_of,
            clock: dc0.clone(),
            nominal: DkNominalParam::hull_white_constant(0.010, kappa_n0),
            step_dates: vec![d(2025, 6, 1), d(2027, 6, 1)],
            alphas_i: vec![0.012, 0.015, 0.018],
            kappa_i: kappa_i0,
            rho_nominal_inflation: -0.40,
        })
        .unwrap();
        let ref_e = AnalyticDkCpiCapFloorEngine::new(&ref_m);
        let base_specs = [
            (d(2025, 6, 1), d(2025, 6, 10), 0.021, true),
            (d(2027, 6, 1), d(2027, 6, 12), 0.024, false),
            (d(2030, 6, 1), d(2030, 6, 15), 0.025, true),
        ];
        let base_pvs: [f64; 3] = std::array::from_fn(|j| {
            let (mat, pay, k, is_cap) = base_specs[j];
            let opt = DatedCpiOption::new(
                MonthlyCpiIndex::eu_hicpxt(),
                DatedCpiOptionTerms {
                    start: as_of,
                    maturity: mat,
                    payment: pay,
                    accrual_clock: dc0.clone(),
                    lag_months: 2,
                    interpolation: CpiInterpolation::Flat,
                    base: CpiOptionBase::KnownStart,
                    annual_strike: k,
                    notional: 100.0,
                    is_cap,
                },
            )
            .unwrap();
            ref_e
                .price_cpi_option(&opt, as_of, &hist0, &zc0, Some(&seas0), &disc0, &dc0, dates)
                .unwrap()
                .npv
        });

        let x0 = [0.0, 0.0, 0.032, kappa_i0, kappa_n0, 0.010, -0.40];

        let d_in: [Dual<7>; 7] = std::array::from_fn(|i| Dual::variable(x0[i], i));
        let d_out = calibrated_portfolio_npv(base_pvs, d_in);

        let d2_in: [Dual2<7>; 7] = std::array::from_fn(|i| Dual2::variable(x0[i], i));
        let d2_out = calibrated_portfolio_npv(base_pvs, d2_in);

        let guard = TapeScope::guard();
        let t_in: [TapeVar; 7] =
            std::array::from_fn(|i| TapeScope::with_active(|t| t.input(x0[i])));
        let t_out = calibrated_portfolio_npv(base_pvs, t_in);
        let adj = TapeScope::gradient_from(t_out);
        let tape_grad: [f64; 7] = std::array::from_fn(|i| adj.gradient(t_in[i]));
        let mut tape = guard.stop().unwrap();
        tape.clear();

        near(d_out.val, d2_out.val, 1e-13);
        near(t_out.val, d2_out.val, 1e-13);

        let h1 = 2e-6;
        let h2 = 5e-5;
        for i in 0..7 {
            let step = |s: f64| {
                let mut x = x0;
                x[i] += s;
                calibrated_portfolio_npv(base_pvs, x)
            };
            let fd1 =
                (8.0 * (step(h1) - step(-h1)) - (step(2.0 * h1) - step(-2.0 * h1))) / (12.0 * h1);
            let fd2_ii = (-step(2.0 * h2) + 16.0 * step(h2) - 30.0 * d2_out.val + 16.0 * step(-h2)
                - step(-2.0 * h2))
                / (12.0 * h2 * h2);

            let ad_tol = 1e-12 * d2_out.d1[i].abs().max(1.0);
            near(d_out.d[i], d2_out.d1[i], ad_tol);
            near(tape_grad[i], d2_out.d1[i], ad_tol);
            near(d2_out.d1[i], fd1, 1e-7 * d2_out.d1[i].abs().max(1.0));
            near(
                d2_out.d2[i][i],
                fd2_ii,
                5e-5 * d2_out.d2[i][i].abs().max(1.0),
            );

            // Also verify full 7x7 Hessian row (including off-diagonals) via 4th-order Richardson FD of Dual<7>.
            let eval_grad = |s: f64| {
                let mut x = x0;
                x[i] += s;
                calibrated_portfolio_npv(
                    base_pvs,
                    std::array::from_fn(|k| Dual::<7>::variable(x[k], k)),
                )
            };
            let gp1 = eval_grad(h1);
            let gm1 = eval_grad(-h1);
            let gp2 = eval_grad(2.0 * h1);
            let gm2 = eval_grad(-2.0 * h1);
            for j in 0..7 {
                let hess_ij_fd =
                    (8.0 * (gp1.d[j] - gm1.d[j]) - (gp2.d[j] - gm2.d[j])) / (12.0 * h1);
                near(
                    d2_out.d2[i][j],
                    hess_ij_fd,
                    5e-6 * d2_out.d2[i][j].abs().max(1.0),
                );
            }
        }
    }
}

#[test]
fn rollback_on_err_preserves_tape_length_and_mark_across_all_error_branches() {
    let as_of = d(2024, 6, 1);

    let guard = TapeScope::guard();
    let x = TapeScope::with_active(|t| t.input(0.002));
    let y = TapeScope::with_active(|t| t.input(0.032));
    let survivor = x * x + y * 3.0;
    TapeScope::set_mark();
    let snap = TapeScope::with_active(|t| (t.len(), t.mark()));

    let (idx, history, zero_curve, seasonality, discount, dc) =
        sample_fixture::<TapeVar>(as_of, x, y);

    // 1. CpiCapFloorTermVolSurface::from_quoted_grid calendar arbitrage error
    let arb_quotes = vec![
        QuotedCpiVolPoint {
            maturity_date: d(2025, 6, 1),
            payment_date: d(2025, 6, 3),
            annual_strike: 0.02,
            vol: TapeVar::from_f64(0.03) + x,
        },
        QuotedCpiVolPoint {
            maturity_date: d(2026, 6, 1),
            payment_date: d(2026, 6, 3),
            annual_strike: 0.02,
            vol: TapeVar::from_f64(0.01) + x,
        },
    ];
    let v_basis = CpiVolBasis {
        reference_date: as_of,
        start_date: as_of,
        index: idx.clone(),
        lag_months: 2,
        interpolation: CpiInterpolation::Flat,
        clock: dc.clone(),
    };
    let snap1 = TapeScope::with_active(|t| (t.len(), t.mark()));
    assert!(
        CpiCapFloorTermVolSurface::from_quoted_grid(
            v_basis.clone(),
            CpiVolType::black(),
            CpiVolSurfaceConfig::default(),
            &arb_quotes,
            &history,
            &zero_curve,
            Some(&seasonality),
        )
        .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| (t.len(), t.mark())), snap1);

    // 2. CpiVolType::implied_vol_ift price out of bounds error
    let fwd_arg = TapeVar::from_f64(1.05) + x;
    let strike_arg = TapeVar::from_f64(1.04);
    let oob_price = TapeVar::from_f64(2.5) + y;
    let snap2 = TapeScope::with_active(|t| (t.len(), t.mark()));
    assert!(
        CpiVolType::black()
            .implied_vol_ift(
                d(2026, 6, 1),
                0.02,
                fwd_arg,
                strike_arg,
                2.0,
                oob_price,
                true,
            )
            .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| (t.len(), t.mark())), snap2);

    // 3. Bounded surface outside-domain query error
    let valid_surf = CpiCapFloorTermVolSurface::from_quoted_grid(
        v_basis,
        CpiVolType::black(),
        CpiVolSurfaceConfig::bounded(CpiVolSmileInterpolation::Linear),
        &[
            QuotedCpiVolPoint {
                maturity_date: d(2025, 6, 1),
                payment_date: d(2025, 6, 3),
                annual_strike: 0.01,
                vol: TapeVar::from_f64(0.02),
            },
            QuotedCpiVolPoint {
                maturity_date: d(2025, 6, 1),
                payment_date: d(2025, 6, 3),
                annual_strike: 0.03,
                vol: TapeVar::from_f64(0.022),
            },
        ],
        &history,
        &zero_curve,
        Some(&seasonality),
    )
    .unwrap();
    let q_fwd = TapeVar::from_f64(1.02) + x;
    let q_k = TapeVar::from_f64(0.09) + y;
    let snap3 = TapeScope::with_active(|t| (t.len(), t.mark()));
    assert!(valid_surf.volatility(d(2025, 6, 1), q_fwd, q_k).is_err());
    assert_eq!(TapeScope::with_active(|t| (t.len(), t.mark())), snap3);

    // 4. DodgsonKainthModel::new invalid correlation |rho| > 1
    let bad_params = DodgsonKainthParams {
        reference_date: as_of,
        clock: dc.clone(),
        nominal: DkNominalParam::hull_white_constant(TapeVar::from_f64(0.01) + x, y),
        step_dates: Vec::new(),
        alphas_i: vec![TapeVar::from_f64(0.015) + x],
        kappa_i: x,
        rho_nominal_inflation: TapeVar::from_f64(1.2) + x,
    };
    let snap4 = TapeScope::with_active(|t| (t.len(), t.mark()));
    assert!(DodgsonKainthModel::new(bad_params).is_err());
    assert_eq!(TapeScope::with_active(|t| (t.len(), t.mark())), snap4);

    // 5. DodgsonKainthModel::calibrate_cpi_capfloors calendar arbitrage error
    let opt1 = DatedCpiOption::new(
        idx.clone(),
        DatedCpiOptionTerms {
            start: as_of,
            maturity: d(2025, 6, 1),
            payment: d(2025, 6, 3),
            accrual_clock: dc.clone(),
            lag_months: 2,
            interpolation: CpiInterpolation::Flat,
            base: CpiOptionBase::KnownStart,
            annual_strike: TapeVar::from_f64(0.02),
            notional: TapeVar::from_f64(100.0),
            is_cap: true,
        },
    )
    .unwrap();
    let opt2 = DatedCpiOption::new(
        idx,
        DatedCpiOptionTerms {
            start: as_of,
            maturity: d(2026, 6, 1),
            payment: d(2026, 6, 3),
            accrual_clock: dc.clone(),
            lag_months: 2,
            interpolation: CpiInterpolation::Flat,
            base: CpiOptionBase::KnownStart,
            annual_strike: TapeVar::from_f64(0.02),
            notional: TapeVar::from_f64(100.0),
            is_cap: true,
        },
    )
    .unwrap();
    let hw_cal = DkNominalParam::hull_white_constant(TapeVar::from_f64(0.01) + x, y);
    let arb_cal_insts = [
        DkCpiCalibrationInstrument {
            option: opt1,
            quote: DkCpiMarketQuote::TotalVariance(TapeVar::from_f64(0.005) + x),
        },
        DkCpiCalibrationInstrument {
            option: opt2,
            quote: DkCpiMarketQuote::TotalVariance(TapeVar::from_f64(0.001) + y),
        },
    ];
    let snap5 = TapeScope::with_active(|t| (t.len(), t.mark()));
    assert!(
        DodgsonKainthModel::calibrate_cpi_capfloors(
            as_of,
            dc.clone(),
            hw_cal,
            x,
            TapeVar::from_f64(0.3),
            &arb_cal_insts,
            &history,
            &zero_curve,
            Some(&seasonality),
            &discount,
            &dc,
            SwapValuationDates::at(as_of),
        )
        .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| (t.len(), t.mark())), snap5);
    assert_eq!(snap5.1, snap.1);

    // 6. CpiVolType::moneyness overflow error rolls back active TapeVar ops cleanly.
    let tiny_f = TapeScope::with_active(|t| t.input(1e-308));
    let huge_k = TapeScope::with_active(|t| t.input(1e308));
    let snap6 = TapeScope::with_active(|t| (t.len(), t.mark()));
    assert!(matches!(
        CpiVolType::black().moneyness(tiny_f, huge_k),
        Err(CpiVolSurfaceError::InvalidInput)
    ));
    assert_eq!(TapeScope::with_active(|t| (t.len(), t.mark())), snap6);

    // 7. Verify surviving prefix gradients remain uncorrupted, then clear tape.
    let adj = TapeScope::gradient_from(survivor);
    near(adj.gradient(x), 2.0 * 0.002, 1e-15);
    near(adj.gradient(y), 3.0, 1e-15);

    let mut tape = guard.stop().unwrap();
    tape.clear();
}

#[test]
fn cpi_vol_surface_zero_vol_off_atm_and_dk_forward_starting_zero_vol_atm_vega() {
    let as_of = d(2024, 6, 1);

    // 1) Zero-vol CPI vol surface off-ATM consistency across f64, Dual, Dual2, TapeVar:
    //    `Dual2::variable(0.0, 0)` has nonzero `d2` on `w = vol^2 * T` yet true off-ATM V'(0)=V''(0)=0.
    let eval_zero_vol_surface = |vol: Dual2<1>, annual_strike: f64, is_cap: bool| {
        let (idx, history, zero_curve, seasonality, discount, dc) =
            sample_fixture::<Dual2<1>>(as_of, Dual2::from_value(0.0), Dual2::from_value(0.032));
        let quotes = vec![
            QuotedCpiVolPoint {
                maturity_date: d(2026, 6, 1),
                payment_date: d(2026, 6, 3),
                annual_strike: 0.00,
                vol,
            },
            QuotedCpiVolPoint {
                maturity_date: d(2026, 6, 1),
                payment_date: d(2026, 6, 3),
                annual_strike: 0.05,
                vol,
            },
        ];
        let basis = CpiVolBasis {
            reference_date: as_of,
            start_date: as_of,
            index: idx.clone(),
            lag_months: 2,
            interpolation: CpiInterpolation::Flat,
            clock: dc.clone(),
        };
        let surf = CpiCapFloorTermVolSurface::from_quoted_grid(
            basis,
            CpiVolType::black(),
            CpiVolSurfaceConfig::default(),
            &quotes,
            &history,
            &zero_curve,
            Some(&seasonality),
        )
        .unwrap();
        let eng = SurfaceCpiCapFloorEngine::new(&surf);
        let opt = DatedCpiOption::new(
            idx,
            DatedCpiOptionTerms {
                start: as_of,
                maturity: d(2026, 6, 1),
                payment: d(2026, 6, 3),
                accrual_clock: dc.clone(),
                lag_months: 2,
                interpolation: CpiInterpolation::Flat,
                base: CpiOptionBase::KnownStart,
                annual_strike: Dual2::from_value(annual_strike),
                notional: Dual2::from_value(100.0),
                is_cap,
            },
        )
        .unwrap();
        eng.price_cpi_option(
            &opt,
            as_of,
            &history,
            &zero_curve,
            Some(&seasonality),
            &discount,
            &dc,
            SwapValuationDates::at(as_of),
        )
    };

    // Off-ATM ITM (k = 0.005 < ~2.2% fwd) and OTM (k = 0.045 > ~2.2% fwd):
    for (k, expect_pos) in [(0.005, true), (0.045, false)] {
        let d2_val = eval_zero_vol_surface(Dual2::variable(0.0, 0), k, true).unwrap();
        let d2_passive = eval_zero_vol_surface(Dual2::from_value(0.0), k, true).unwrap();
        near(d2_val.npv.val, d2_passive.npv.val, 1e-15);
        assert_eq!(d2_val.npv.val > 0.0, expect_pos);
        near(d2_val.npv.d1[0], 0.0, 1e-15);
        near(d2_val.npv.d2[0][0], 0.0, 1e-15);
    }

    // 2) `AnalyticDkCpiCapFloorEngine::price_forward_cpi_option` (`ForwardStarting`) at exact ATM
    //    with single-piece `alphas_i = [Dual::variable(0.0, 0)]` recovers right-hand ATM vega!
    let (idx_f, hist_f, zc_f, seas_f, disc_f, dc_f) = sample_fixture::<f64>(as_of, 0.0, 0.032);
    let fwd_start = d(2026, 6, 1);
    let fwd_mat = d(2029, 6, 1);
    let fwd_pay = d(2029, 6, 3);
    let probe_model = DodgsonKainthModel::new(DodgsonKainthParams {
        reference_date: as_of,
        clock: dc_f.clone(),
        nominal: DkNominalParam::hull_white_constant(0.01, 0.03),
        step_dates: Vec::new(),
        alphas_i: vec![0.0],
        kappa_i: 0.05,
        rho_nominal_inflation: 0.0,
    })
    .unwrap();
    let probe_opt = DatedForwardCpiCapFloor::new(
        idx_f,
        DatedForwardCpiCapFloorTerms {
            start: fwd_start,
            maturity: fwd_mat,
            payment: fwd_pay,
            accrual_clock: dc_f.clone(),
            lag_months: 2,
            interpolation: CpiInterpolation::Flat,
            base: CpiForwardBase::ObservedStart,
            strike: CpiRatioStrike::DirectRatio(1.0),
            notional: 100.0,
            is_cap: true,
        },
    )
    .unwrap();
    let atm_gross_ratio = AnalyticDkCpiCapFloorEngine::new(&probe_model)
        .price_forward_cpi_option(
            &probe_opt,
            as_of,
            &hist_f,
            &zc_f,
            Some(&seas_f),
            &disc_f,
            &dc_f,
            SwapValuationDates::at(as_of),
        )
        .unwrap()
        .projection
        .unwrap()
        .forward_ratio;

    let price_fwd_atm = |alpha: f64| -> f64 {
        let (idx, hist, zc, seas, disc, dc) = sample_fixture::<f64>(as_of, 0.0, 0.032);
        let model = DodgsonKainthModel::new(DodgsonKainthParams {
            reference_date: as_of,
            clock: dc.clone(),
            nominal: DkNominalParam::hull_white_constant(0.01, 0.03),
            step_dates: Vec::new(),
            alphas_i: vec![alpha],
            kappa_i: 0.05,
            rho_nominal_inflation: 0.0,
        })
        .unwrap();
        let opt = DatedForwardCpiCapFloor::new(
            idx,
            DatedForwardCpiCapFloorTerms {
                start: fwd_start,
                maturity: fwd_mat,
                payment: fwd_pay,
                accrual_clock: dc.clone(),
                lag_months: 2,
                interpolation: CpiInterpolation::Flat,
                base: CpiForwardBase::ObservedStart,
                strike: CpiRatioStrike::DirectRatio(atm_gross_ratio),
                notional: 100.0,
                is_cap: true,
            },
        )
        .unwrap();
        AnalyticDkCpiCapFloorEngine::new(&model)
            .price_forward_cpi_option(
                &opt,
                as_of,
                &hist,
                &zc,
                Some(&seas),
                &disc,
                &dc,
                SwapValuationDates::at(as_of),
            )
            .unwrap()
            .npv
    };

    let h = 1e-7;
    let right_fd_vega = (price_fwd_atm(h) - price_fwd_atm(0.0)) / h;
    assert!(
        right_fd_vega > 1.0,
        "ATM ForwardStarting right-hand vega must be strictly positive"
    );

    // Check Dual<1>
    let (idx_d, hist_d, zc_d, seas_d, disc_d, dc_d) =
        sample_fixture::<Dual<1>>(as_of, Dual::from_value(0.0), Dual::from_value(0.032));
    let model_d = DodgsonKainthModel::new(DodgsonKainthParams {
        reference_date: as_of,
        clock: dc_d.clone(),
        nominal: DkNominalParam::hull_white_constant(
            Dual::from_value(0.01),
            Dual::from_value(0.03),
        ),
        step_dates: Vec::new(),
        alphas_i: vec![Dual::variable(0.0, 0)],
        kappa_i: Dual::from_value(0.05),
        rho_nominal_inflation: Dual::from_value(0.0),
    })
    .unwrap();
    let opt_d = DatedForwardCpiCapFloor::new(
        idx_d,
        DatedForwardCpiCapFloorTerms {
            start: fwd_start,
            maturity: fwd_mat,
            payment: fwd_pay,
            accrual_clock: dc_d.clone(),
            lag_months: 2,
            interpolation: CpiInterpolation::Flat,
            base: CpiForwardBase::ObservedStart,
            strike: CpiRatioStrike::DirectRatio(Dual::from_value(atm_gross_ratio)),
            notional: Dual::from_value(100.0),
            is_cap: true,
        },
    )
    .unwrap();
    let v_d = AnalyticDkCpiCapFloorEngine::new(&model_d)
        .price_forward_cpi_option(
            &opt_d,
            as_of,
            &hist_d,
            &zc_d,
            Some(&seas_d),
            &disc_d,
            &dc_d,
            SwapValuationDates::at(as_of),
        )
        .unwrap()
        .npv;
    near(v_d.val, 0.0, 1e-15);
    near(v_d.d[0], right_fd_vega, 1e-6 * right_fd_vega);

    // Check TapeVar agrees identically with Dual<1>
    let guard = TapeScope::guard();
    let alpha_tv = TapeScope::with_active(|t| t.input(0.0));
    let (idx_t, hist_t, zc_t, seas_t, disc_t, dc_t) =
        sample_fixture::<TapeVar>(as_of, TapeVar::from_f64(0.0), TapeVar::from_f64(0.032));
    let model_t = DodgsonKainthModel::new(DodgsonKainthParams {
        reference_date: as_of,
        clock: dc_t.clone(),
        nominal: DkNominalParam::hull_white_constant(
            TapeVar::from_f64(0.01),
            TapeVar::from_f64(0.03),
        ),
        step_dates: Vec::new(),
        alphas_i: vec![alpha_tv],
        kappa_i: TapeVar::from_f64(0.05),
        rho_nominal_inflation: TapeVar::from_f64(0.0),
    })
    .unwrap();
    let opt_t = DatedForwardCpiCapFloor::new(
        idx_t,
        DatedForwardCpiCapFloorTerms {
            start: fwd_start,
            maturity: fwd_mat,
            payment: fwd_pay,
            accrual_clock: dc_t.clone(),
            lag_months: 2,
            interpolation: CpiInterpolation::Flat,
            base: CpiForwardBase::ObservedStart,
            strike: CpiRatioStrike::DirectRatio(TapeVar::from_f64(atm_gross_ratio)),
            notional: TapeVar::from_f64(100.0),
            is_cap: true,
        },
    )
    .unwrap();
    let v_t = AnalyticDkCpiCapFloorEngine::new(&model_t)
        .price_forward_cpi_option(
            &opt_t,
            as_of,
            &hist_t,
            &zc_t,
            Some(&seas_t),
            &disc_t,
            &dc_t,
            SwapValuationDates::at(as_of),
        )
        .unwrap()
        .npv;
    let adj_t = TapeScope::gradient_from(v_t);
    near(adj_t.gradient(alpha_tv), v_d.d[0], 1e-12);
    let mut tape = guard.stop().unwrap();
    tape.clear();
}

#[test]
fn surface_preserves_flat_maturity_and_distinct_same_vol_end_coupons_and_dk_straddling_linear() {
    use ql_inflation::{CpiMonthDeviation, CpiMonthQuote};

    // Flat maturity preserved on DatedCpiOption (no day-1 truncation or spurious OutsideDomain)
    let as_of = d(2024, 6, 25);
    let dc = DayCounter::Act365Fixed;
    let idx = MonthlyCpiIndex::us_cpi();
    let hist_obs: Vec<(Date, f64)> = (1..=5).map(|m| (d(2024, m, 1), 100.0)).collect();
    let history = MonthlyCpiHistory::try_new(&idx, hist_obs).unwrap();
    let discount = FlatForwardCurve::with_day_counter(as_of, 0.03, dc.clone());
    let zc = MonthlyZeroInflationCurve::new(
        MonthlyZeroTerms {
            reference_date: as_of,
            base_month: d(2024, 3, 1),
            base_cpi: 100.0,
            clock: dc.clone(),
            seasonality: None,
            extrapolation: MonthlyZeroExtrapolation::Flat,
        },
        vec![d(2024, 3, 1), d(2025, 3, 1), d(2027, 3, 1)],
        vec![0.025, 0.025, 0.025],
    )
    .unwrap();
    let basis = CpiVolBasis {
        reference_date: as_of,
        start_date: as_of,
        index: idx.clone(),
        lag_months: 3,
        interpolation: CpiInterpolation::Flat,
        clock: dc.clone(),
    };
    let quotes = vec![
        QuotedCpiVolPoint {
            maturity_date: d(2025, 6, 25),
            payment_date: d(2025, 6, 25),
            annual_strike: -0.05,
            vol: 0.15,
        },
        QuotedCpiVolPoint {
            maturity_date: d(2025, 6, 25),
            payment_date: d(2025, 6, 25),
            annual_strike: 0.10,
            vol: 0.15,
        },
        QuotedCpiVolPoint {
            maturity_date: d(2027, 6, 25),
            payment_date: d(2027, 6, 25),
            annual_strike: -0.05,
            vol: 0.15,
        },
        QuotedCpiVolPoint {
            maturity_date: d(2027, 6, 25),
            payment_date: d(2027, 6, 25),
            annual_strike: 0.10,
            vol: 0.15,
        },
    ];
    let config = CpiVolSurfaceConfig {
        smile_interpolation: CpiVolSmileInterpolation::Linear,
        flat_extrapolate_time: false,
        flat_extrapolate_strike: true,
    };
    let surface = CpiCapFloorTermVolSurface::from_quoted_grid(
        basis,
        CpiVolType::black(),
        config,
        &quotes,
        &history,
        &zc,
        None,
    )
    .unwrap();
    let eng = SurfaceCpiCapFloorEngine::new(&surface);

    // 1Y option with maturity = 2025-06-25, payment = 2025-06-27 (not exact slice payment)
    let opt_1y = DatedCpiOption::new(
        idx.clone(),
        DatedCpiOptionTerms {
            start: as_of,
            maturity: d(2025, 6, 25),
            payment: d(2025, 6, 27),
            accrual_clock: dc.clone(),
            lag_months: 3,
            interpolation: CpiInterpolation::Flat,
            base: CpiOptionBase::KnownStart,
            annual_strike: 0.025,
            notional: 1_000_000.0,
            is_cap: true,
        },
    )
    .unwrap();
    assert_eq!(opt_1y.maturity(), d(2025, 6, 25));
    let v_1y = eng
        .price_cpi_option(
            &opt_1y,
            as_of,
            &history,
            &zc,
            None,
            &discount,
            &dc,
            SwapValuationDates::at(as_of),
        )
        .unwrap();
    assert!(v_1y.npv > 0.0 && v_1y.npv.is_finite());

    // 2Y cap matches exact 2.0Y expiry (no day-1 truncation)
    let opt_2y = DatedCpiOption::new(
        idx.clone(),
        DatedCpiOptionTerms {
            start: as_of,
            maturity: d(2026, 6, 25),
            payment: d(2026, 6, 25),
            accrual_clock: dc.clone(),
            lag_months: 3,
            interpolation: CpiInterpolation::Flat,
            base: CpiOptionBase::KnownStart,
            annual_strike: 0.025,
            notional: 1_000_000.0,
            is_cap: true,
        },
    )
    .unwrap();
    let v_2y = eng
        .price_cpi_option(
            &opt_2y,
            as_of,
            &history,
            &zc,
            None,
            &discount,
            &dc,
            SwapValuationDates::at(as_of),
        )
        .unwrap();
    let exp_2y = dc.year_fraction(as_of, d(2026, 6, 25), None, None);
    let exact_2y = opt_2y
        .price(
            &history,
            as_of,
            SwapValuationDates::at(as_of),
            &discount,
            &dc,
            0.0,
            |m| {
                let fwd = zc.monthly_level(m).unwrap();
                Ok(CpiMonthQuote {
                    forward: fwd,
                    deviation: CpiMonthDeviation::Black(0.15 * exp_2y.sqrt()),
                })
            },
        )
        .unwrap();
    near(v_2y.npv, exact_2y.npv, 1e-8);

    // Two Flat coupons sharing the same vol_end_date keep their own (accrual_end, cpn_base)
    let c0 = CappedFlooredCpiCoupon::new(
        DatedCpiCoupon::new(
            &idx,
            DatedCpiCouponTerms {
                payment_date: d(2026, 6, 2),
                accrual_start: d(2025, 6, 2),
                accrual_end: d(2026, 6, 2),
                reference_start: None,
                reference_end: None,
                ex_coupon_date: None,
                day_counter: dc.clone(),
                lag_months: 3,
                interpolation: CpiInterpolation::Flat,
                base: CpiCouponBase::FixedBase(100.0),
                notional: 1_000_000.0,
                real_rate: 1.0,
                gearing: 1.0,
                spread: 0.0,
            },
        )
        .unwrap(),
        Some(1.05),
        Some(0.95),
        CpiCouponStrikeMode::IndexRatio,
    )
    .unwrap();
    let c1 = CappedFlooredCpiCoupon::new(
        DatedCpiCoupon::new(
            &idx,
            DatedCpiCouponTerms {
                payment_date: d(2026, 6, 30),
                accrual_start: d(2025, 6, 30),
                accrual_end: d(2026, 6, 30),
                reference_start: None,
                reference_end: None,
                ex_coupon_date: None,
                day_counter: dc.clone(),
                lag_months: 3,
                interpolation: CpiInterpolation::Flat,
                base: CpiCouponBase::FixedBase(120.0),
                notional: 1_000_000.0,
                real_rate: 1.0,
                gearing: 1.0,
                spread: 0.0,
            },
        )
        .unwrap(),
        Some(1.05),
        Some(0.95),
        CpiCouponStrikeMode::IndexRatio,
    )
    .unwrap();
    let s0 = eng
        .price_capped_floored_coupon(
            &c0,
            as_of,
            &history,
            &zc,
            None,
            &discount,
            &dc,
            SwapValuationDates::at(as_of),
        )
        .unwrap();
    let s1 = eng
        .price_capped_floored_coupon(
            &c1,
            as_of,
            &history,
            &zc,
            None,
            &discount,
            &dc,
            SwapValuationDates::at(as_of),
        )
        .unwrap();
    let leg = DatedCpiLeg::from_coupons(idx.clone(), vec![c0, c1]).unwrap();
    let leg_val = eng
        .price_cpi_leg(
            &leg,
            as_of,
            &history,
            &zc,
            None,
            &discount,
            &dc,
            SwapValuationDates::at(as_of),
        )
        .unwrap();
    near(leg_val.coupons[0].npv, s0.npv, 1e-10);
    near(leg_val.coupons[1].npv, s1.npv, 1e-10);
    let stripped = leg.stripped();
    let stripped_val = eng
        .price_stripped_cpi_leg(
            &stripped,
            as_of,
            &history,
            &zc,
            None,
            &discount,
            &dc,
            SwapValuationDates::at(as_of),
        )
        .unwrap();
    near(stripped_val.coupons[0].npv, s0.npv - s0.vanilla_npv, 1e-10);
    near(stripped_val.coupons[1].npv, s1.npv - s1.vanilla_npv, 1e-10);

    // AnalyticDkCpiCapFloorEngine exact shifted-lognormal decomposition for straddling Linear
    let as_of_h2 = d(2024, 6, 15);
    let hist_h2 = MonthlyCpiHistory::try_new(
        &idx,
        vec![
            (d(2024, 3, 1), 100.0),
            (d(2024, 4, 1), 100.0),
            (d(2024, 5, 1), 100.0),
        ],
    )
    .unwrap();
    let zc_h2 = MonthlyZeroInflationCurve::new(
        MonthlyZeroTerms {
            reference_date: as_of_h2,
            base_month: d(2024, 3, 1),
            base_cpi: 100.0,
            clock: dc.clone(),
            seasonality: None,
            extrapolation: MonthlyZeroExtrapolation::Flat,
        },
        vec![d(2024, 3, 1), d(2025, 3, 1)],
        vec![0.0, 0.0],
    )
    .unwrap();
    let disc_h2 = FlatForwardCurve::with_day_counter(as_of_h2, 0.0, dc.clone());
    let dk_h2 = DodgsonKainthModel::new(DodgsonKainthParams {
        reference_date: as_of_h2,
        clock: dc.clone(),
        nominal: DkNominalParam::hull_white_constant(0.0, 0.01),
        step_dates: Vec::new(),
        alphas_i: vec![0.40],
        kappa_i: 0.0,
        rho_nominal_inflation: 0.0,
    })
    .unwrap();
    let dk_eng = AnalyticDkCpiCapFloorEngine::new(&dk_h2);
    let mat_h2 = d(2024, 8, 16);
    let pay_h2 = d(2024, 9, 1);
    let straddle_cap = DatedCpiOption::new(
        idx.clone(),
        DatedCpiOptionTerms {
            start: as_of_h2,
            maturity: mat_h2,
            payment: pay_h2,
            accrual_clock: dc.clone(),
            lag_months: 3,
            interpolation: CpiInterpolation::Linear,
            base: CpiOptionBase::Explicit(100.0),
            annual_strike: 0.0,
            notional: 1_000_000.0,
            is_cap: true,
        },
    )
    .unwrap();
    let dk_cap_val = dk_eng
        .price_cpi_option(
            &straddle_cap,
            as_of_h2,
            &hist_h2,
            &zc_h2,
            None,
            &disc_h2,
            &dc,
            SwapValuationDates::at(as_of_h2),
        )
        .unwrap();
    let t_pay_h2 = dc.year_fraction(as_of_h2, pay_h2, None, None);
    let t2_h2 = dc
        .year_fraction(as_of_h2, d(2024, 9, 1), None, None)
        .min(t_pay_h2);
    let std_m2 = dk_h2.cpi_variance(0.0, t2_h2, t_pay_h2).unwrap().sqrt();
    let exact_straddle = straddle_cap
        .price(
            &hist_h2,
            as_of_h2,
            SwapValuationDates::at(as_of_h2),
            &disc_h2,
            &dc,
            0.0,
            |m| {
                let fwd = zc_h2.monthly_level(m).unwrap();
                Ok(CpiMonthQuote {
                    forward: fwd,
                    deviation: CpiMonthDeviation::Black(std_m2),
                })
            },
        )
        .unwrap();
    near(dk_cap_val.npv, exact_straddle.npv, 1e-8);

    // Floor struck below deterministic fixed_part = (1 - 15/31) * 100 / 100 = 16/31 ≈ 0.5161 must be exact 0.0
    let low_floor = DatedForwardCpiCapFloor::new(
        idx,
        DatedForwardCpiCapFloorTerms {
            start: as_of_h2,
            maturity: mat_h2,
            payment: pay_h2,
            accrual_clock: dc.clone(),
            lag_months: 3,
            interpolation: CpiInterpolation::Linear,
            base: CpiForwardBase::ExplicitBase(100.0),
            strike: CpiRatioStrike::DirectRatio(0.45),
            notional: 1_000_000.0,
            is_cap: false,
        },
    )
    .unwrap();
    let floor_val = dk_eng
        .price_forward_cpi_option(
            &low_floor,
            as_of_h2,
            &hist_h2,
            &zc_h2,
            None,
            &disc_h2,
            &dc,
            SwapValuationDates::at(as_of_h2),
        )
        .unwrap();
    assert_eq!(floor_val.npv, 0.0);
}

#[test]
fn dk_calibrates_straddling_and_fractional_day_linear_cpi_caps_in_f64_and_dual2() {
    let as_of = d(2024, 6, 15);
    let dc = DayCounter::Act365Fixed;
    let idx = MonthlyCpiIndex::us_cpi();
    let history = MonthlyCpiHistory::try_new(
        &idx,
        vec![
            (d(2024, 3, 1), 100.0),
            (d(2024, 4, 1), 100.0),
            (d(2024, 5, 1), 100.0),
        ],
    )
    .unwrap();
    let discount_f64 = FlatForwardCurve::with_day_counter(as_of, 0.03, dc.clone());
    let discount_d2 =
        FlatForwardCurve::with_day_counter(as_of, Dual::<2>::from_value(0.03), dc.clone());
    let val_dates = SwapValuationDates::at(as_of);

    // 1. Straddling Linear pillar 0 (2024-05 historical, 2024-06 stochastic) + later Linear pillar 1.
    let zc_strad_f64 = MonthlyZeroInflationCurve::new(
        MonthlyZeroTerms {
            reference_date: as_of,
            base_month: d(2024, 3, 1),
            base_cpi: 100.0,
            clock: dc.clone(),
            seasonality: None,
            extrapolation: MonthlyZeroExtrapolation::Flat,
        },
        vec![d(2024, 3, 1), d(2025, 3, 1), d(2027, 3, 1)],
        vec![0.02, 0.02, 0.02],
    )
    .unwrap();
    let zc_strad_d2 = MonthlyZeroInflationCurve::new(
        MonthlyZeroTerms {
            reference_date: as_of,
            base_month: d(2024, 3, 1),
            base_cpi: 100.0,
            clock: dc.clone(),
            seasonality: None,
            extrapolation: MonthlyZeroExtrapolation::Flat,
        },
        vec![d(2024, 3, 1), d(2025, 3, 1), d(2027, 3, 1)],
        vec![Dual::<2>::from_value(0.02); 3],
    )
    .unwrap();

    let true_strad = DodgsonKainthModel::new(DodgsonKainthParams {
        reference_date: as_of,
        clock: dc.clone(),
        nominal: DkNominalParam::hull_white_constant(0.03, 0.01),
        step_dates: vec![d(2024, 9, 1)],
        alphas_i: vec![0.18, 0.24],
        kappa_i: 0.05,
        rho_nominal_inflation: -0.15,
    })
    .unwrap();
    let true_eng = AnalyticDkCpiCapFloorEngine::new(&true_strad);

    let make_opt = |mat: Date, pay: Date, strike: f64| {
        DatedCpiOption::new(
            idx.clone(),
            DatedCpiOptionTerms {
                start: as_of,
                maturity: mat,
                payment: pay,
                accrual_clock: dc.clone(),
                lag_months: 3,
                interpolation: CpiInterpolation::Linear,
                base: CpiOptionBase::Explicit(100.0),
                annual_strike: strike,
                notional: 1_000_000.0,
                is_cap: true,
            },
        )
        .unwrap()
    };
    let make_opt_d2 = |mat: Date, pay: Date, strike: f64| {
        DatedCpiOption::new(
            idx.clone(),
            DatedCpiOptionTerms {
                start: as_of,
                maturity: mat,
                payment: pay,
                accrual_clock: dc.clone(),
                lag_months: 3,
                interpolation: CpiInterpolation::Linear,
                base: CpiOptionBase::Explicit(Dual::<2>::from_value(100.0)),
                annual_strike: Dual::<2>::from_value(strike),
                notional: Dual::<2>::from_value(1_000_000.0),
                is_cap: true,
            },
        )
        .unwrap()
    };
    let s_opt0 = make_opt(d(2024, 8, 16), d(2024, 9, 1), 0.01);
    let s_opt1 = make_opt(d(2025, 8, 16), d(2025, 9, 1), 0.02);
    let sp0 = true_eng
        .price_cpi_option(
            &s_opt0,
            as_of,
            &history,
            &zc_strad_f64,
            None,
            &discount_f64,
            &dc,
            val_dates,
        )
        .unwrap()
        .npv;
    let sp1 = true_eng
        .price_cpi_option(
            &s_opt1,
            as_of,
            &history,
            &zc_strad_f64,
            None,
            &discount_f64,
            &dc,
            val_dates,
        )
        .unwrap()
        .npv;

    let cal_strad_f64 = |q0: f64, q1: f64| {
        DodgsonKainthModel::calibrate_cpi_capfloors(
            as_of,
            dc.clone(),
            DkNominalParam::hull_white_constant(0.03, 0.01),
            0.05,
            -0.15,
            &[
                DkCpiCalibrationInstrument {
                    option: s_opt0.clone(),
                    quote: DkCpiMarketQuote::Premium(q0),
                },
                DkCpiCalibrationInstrument {
                    option: s_opt1.clone(),
                    quote: DkCpiMarketQuote::Premium(q1),
                },
            ],
            &history,
            &zc_strad_f64,
            None,
            &discount_f64,
            &dc,
            val_dates,
        )
        .unwrap()
    };
    let m_strad = cal_strad_f64(sp0, sp1);
    assert_eq!(m_strad.step_dates(), &[d(2024, 9, 1)]);
    near(m_strad.alphas_i()[0], 0.18, 1e-10);
    near(m_strad.alphas_i()[1], 0.24, 1e-10);

    // TotalVariance quote on the straddling Linear pillar also recovers exact alphas.
    let t_pay0 = dc.year_fraction(as_of, d(2024, 9, 1), None, None);
    let t_pay1 = dc.year_fraction(as_of, d(2025, 9, 1), None, None);
    let t_obs1 = dc.year_fraction(as_of, d(2025, 8, 16), None, None);
    let v0 = true_strad.cpi_variance(0.0, t_pay0, t_pay0).unwrap();
    let v1 = true_strad.cpi_variance(0.0, t_obs1, t_pay1).unwrap();
    let m_strad_var = DodgsonKainthModel::calibrate_cpi_capfloors(
        as_of,
        dc.clone(),
        DkNominalParam::hull_white_constant(0.03, 0.01),
        0.05,
        -0.15,
        &[
            DkCpiCalibrationInstrument {
                option: s_opt0.clone(),
                quote: DkCpiMarketQuote::TotalVariance(v0),
            },
            DkCpiCalibrationInstrument {
                option: s_opt1.clone(),
                quote: DkCpiMarketQuote::TotalVariance(v1),
            },
        ],
        &history,
        &zc_strad_f64,
        None,
        &discount_f64,
        &dc,
        val_dates,
    )
    .unwrap();
    near(m_strad_var.alphas_i()[0], 0.18, 1e-10);
    near(m_strad_var.alphas_i()[1], 0.24, 1e-10);

    let m_strad_d2 = DodgsonKainthModel::calibrate_cpi_capfloors(
        as_of,
        dc.clone(),
        DkNominalParam::hull_white_constant(
            Dual::<2>::from_value(0.03),
            Dual::<2>::from_value(0.01),
        ),
        Dual::<2>::from_value(0.05),
        Dual::<2>::from_value(-0.15),
        &[
            DkCpiCalibrationInstrument {
                option: make_opt_d2(d(2024, 8, 16), d(2024, 9, 1), 0.01),
                quote: DkCpiMarketQuote::Premium(Dual::<2>::variable(sp0, 0)),
            },
            DkCpiCalibrationInstrument {
                option: make_opt_d2(d(2025, 8, 16), d(2025, 9, 1), 0.02),
                quote: DkCpiMarketQuote::Premium(Dual::<2>::variable(sp1, 1)),
            },
        ],
        &history,
        &zc_strad_d2,
        None,
        &discount_d2,
        &dc,
        val_dates,
    )
    .unwrap();
    let hp = 1e-2;
    let m_p0_up = cal_strad_f64(sp0 + hp, sp1);
    let m_p0_dn = cal_strad_f64(sp0 - hp, sp1);
    let m_p1_up = cal_strad_f64(sp0, sp1 + hp);
    let m_p1_dn = cal_strad_f64(sp0, sp1 - hp);
    for row in 0..2 {
        let fd0 = (m_p0_up.alphas_i()[row] - m_p0_dn.alphas_i()[row]) / (2.0 * hp);
        let fd1 = (m_p1_up.alphas_i()[row] - m_p1_dn.alphas_i()[row]) / (2.0 * hp);
        near(m_strad_d2.alphas_i()[row].d[0], fd0, 1e-7);
        near(m_strad_d2.alphas_i()[row].d[1], fd1, 1e-7);
    }
    assert!(m_strad_d2.alphas_i()[0].d[1].abs() < 1e-14);

    // 2. Non-straddling fractional-day Linear (3M curve lag vs 2M option lag: w = 10/31 on 28-day Feb -> 9.032d).
    let make_opt_2m = |mat: Date, pay: Date, strike: f64| {
        DatedCpiOption::new(
            idx.clone(),
            DatedCpiOptionTerms {
                start: as_of,
                maturity: mat,
                payment: pay,
                accrual_clock: dc.clone(),
                lag_months: 2,
                interpolation: CpiInterpolation::Linear,
                base: CpiOptionBase::Explicit(100.0),
                annual_strike: strike,
                notional: 1_000_000.0,
                is_cap: true,
            },
        )
        .unwrap()
    };
    let make_opt_2m_d2 = |mat: Date, pay: Date, strike: f64| {
        DatedCpiOption::new(
            idx.clone(),
            DatedCpiOptionTerms {
                start: as_of,
                maturity: mat,
                payment: pay,
                accrual_clock: dc.clone(),
                lag_months: 2,
                interpolation: CpiInterpolation::Linear,
                base: CpiOptionBase::Explicit(Dual::<2>::from_value(100.0)),
                annual_strike: Dual::<2>::from_value(strike),
                notional: Dual::<2>::from_value(1_000_000.0),
                is_cap: true,
            },
        )
        .unwrap()
    };

    let f_opt0 = make_opt_2m(d(2025, 1, 11), d(2025, 3, 1), 0.02);
    let f_opt1 = make_opt_2m(d(2026, 1, 11), d(2026, 3, 1), 0.02);
    let true_frac = DodgsonKainthModel::new(DodgsonKainthParams {
        reference_date: as_of,
        clock: dc.clone(),
        nominal: DkNominalParam::hull_white_constant(0.03, 0.01),
        step_dates: vec![d(2025, 2, 11)],
        alphas_i: vec![0.15, 0.28],
        kappa_i: 0.04,
        rho_nominal_inflation: -0.10,
    })
    .unwrap();
    let frac_eng = AnalyticDkCpiCapFloorEngine::new(&true_frac);
    let fp0 = frac_eng
        .price_cpi_option(
            &f_opt0,
            as_of,
            &history,
            &zc_strad_f64,
            None,
            &discount_f64,
            &dc,
            val_dates,
        )
        .unwrap()
        .npv;
    let fp1 = frac_eng
        .price_cpi_option(
            &f_opt1,
            as_of,
            &history,
            &zc_strad_f64,
            None,
            &discount_f64,
            &dc,
            val_dates,
        )
        .unwrap()
        .npv;

    let cal_frac_f64 = |q0: f64, q1: f64| {
        DodgsonKainthModel::calibrate_cpi_capfloors(
            as_of,
            dc.clone(),
            DkNominalParam::hull_white_constant(0.03, 0.01),
            0.04,
            -0.10,
            &[
                DkCpiCalibrationInstrument {
                    option: f_opt0.clone(),
                    quote: DkCpiMarketQuote::Premium(q0),
                },
                DkCpiCalibrationInstrument {
                    option: f_opt1.clone(),
                    quote: DkCpiMarketQuote::Premium(q1),
                },
            ],
            &history,
            &zc_strad_f64,
            None,
            &discount_f64,
            &dc,
            val_dates,
        )
        .unwrap()
    };
    let m_frac = cal_frac_f64(fp0, fp1);
    assert_eq!(m_frac.step_dates(), &[d(2025, 2, 11)]);
    near(m_frac.alphas_i()[0], 0.15, 1e-10);
    near(m_frac.alphas_i()[1], 0.28, 1e-10);

    let m_frac_d2 = DodgsonKainthModel::calibrate_cpi_capfloors(
        as_of,
        dc.clone(),
        DkNominalParam::hull_white_constant(
            Dual::<2>::from_value(0.03),
            Dual::<2>::from_value(0.01),
        ),
        Dual::<2>::from_value(0.04),
        Dual::<2>::from_value(-0.10),
        &[
            DkCpiCalibrationInstrument {
                option: make_opt_2m_d2(d(2025, 1, 11), d(2025, 3, 1), 0.02),
                quote: DkCpiMarketQuote::Premium(Dual::<2>::variable(fp0, 0)),
            },
            DkCpiCalibrationInstrument {
                option: make_opt_2m_d2(d(2026, 1, 11), d(2026, 3, 1), 0.02),
                quote: DkCpiMarketQuote::Premium(Dual::<2>::variable(fp1, 1)),
            },
        ],
        &history,
        &zc_strad_d2,
        None,
        &discount_d2,
        &dc,
        val_dates,
    )
    .unwrap();
    let mf_p0_up = cal_frac_f64(fp0 + hp, fp1);
    let mf_p0_dn = cal_frac_f64(fp0 - hp, fp1);
    let mf_p1_up = cal_frac_f64(fp0, fp1 + hp);
    let mf_p1_dn = cal_frac_f64(fp0, fp1 - hp);
    for row in 0..2 {
        let fd0 = (mf_p0_up.alphas_i()[row] - mf_p0_dn.alphas_i()[row]) / (2.0 * hp);
        let fd1 = (mf_p1_up.alphas_i()[row] - mf_p1_dn.alphas_i()[row]) / (2.0 * hp);
        near(m_frac_d2.alphas_i()[row].d[0], fd0, 1e-7);
        near(m_frac_d2.alphas_i()[row].d[1], fd1, 1e-7);
    }
    assert!(m_frac_d2.alphas_i()[0].d[1].abs() < 1e-14);
}
