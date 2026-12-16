mod common;

use common::{Curve, near, ymd};
use ql_ad::{ArenaTape, Dual, Dual2, Real, TapeScope, TapeVar};
use ql_curves::{
    CashflowDiscount, FixingPolicy, FlatForwardCurve, IndexFixings, RateIndex, SwapPayment,
    SwapValuationDates, YieldTermStructure,
};
use ql_instruments::{
    DatedIborSwap, DatedIborSwapTerms, IborCouponConvention, IndexMarket, SwapType,
};
use ql_math::{probabilist_gauss_hermite, quadrature::gauss_legendre};
use ql_models::HullWhite1F;
use ql_rates::{
    CashAnnuityModel, DatedBermudanSwaption, DatedEuropeanSwaption, DatedGsrModel,
    DatedSwaptionSettlement, FdG2SwaptionEngine, FdHullWhiteSwaptionEngine, FdSwaptionError,
    FdSwaptionScheme, G2PlusPlus, HwExerciseRight, OptionletModel, SwaptionVolQuote,
    TenorBasisSpreadMode, TenorIborLegCashFlows, TenorSwapCashFlows, TenorSwaptionStrikeMode,
    TenorSwaptionTransport, TenorVolError,
};
use ql_time::{
    BitsetCalendar, BusinessDayConvention, Date, DateGenerationRule, DayCounter, Period, Schedule,
    ScheduleBuilder, Thirty360Convention,
};
use std::sync::Arc;

fn clean_ibor_6m() -> Arc<RateIndex> {
    Arc::new(
        RateIndex::ibor(
            "CleanIbor6M",
            Period::Months(6),
            Arc::new(BitsetCalendar::null_calendar()),
            0,
            BusinessDayConvention::Unadjusted,
            false,
            DayCounter::Act365Fixed,
        )
        .unwrap(),
    )
}

fn target_ibor(months: i32, cal: &Arc<BitsetCalendar>) -> Arc<RateIndex> {
    Arc::new(
        RateIndex::ibor(
            format!("Euribor{months}M"),
            Period::Months(months),
            cal.clone(),
            2,
            BusinessDayConvention::ModifiedFollowing,
            false,
            DayCounter::Act360,
        )
        .unwrap(),
    )
}

fn build_clean_swap(
    ibor: Arc<RateIndex>,
    start: Date,
    end: Date,
    fixed_tenor: Period,
    side: SwapType,
    notional: f64,
) -> DatedIborSwap {
    let cal = Arc::new(BitsetCalendar::null_calendar());
    let fixed_sched = ScheduleBuilder::new(start, end, fixed_tenor, cal.clone())
        .convention(BusinessDayConvention::Unadjusted)
        .termination_convention(BusinessDayConvention::Unadjusted)
        .rule(DateGenerationRule::Forward)
        .build();
    let float_sched = ScheduleBuilder::new(start, end, Period::Months(6), cal.clone())
        .convention(BusinessDayConvention::Unadjusted)
        .termination_convention(BusinessDayConvention::Unadjusted)
        .rule(DateGenerationRule::Forward)
        .build();
    let pay = SwapPayment {
        calendar: &cal,
        convention: BusinessDayConvention::Unadjusted,
        lag_business_days: 0,
    };
    DatedIborSwap::from_schedules(
        &fixed_sched,
        &float_sched,
        DatedIborSwapTerms {
            side,
            notional,
            index: ibor,
            fixed_tenor,
            float_tenor: Period::Months(6),
            fixed_clock: DayCounter::Act365Fixed,
            float_clock: DayCounter::Act365Fixed,
            fixed_payment: pay,
            float_payment: pay,
            coupon_convention: IborCouponConvention::default(),
        },
    )
    .unwrap()
}

fn backward_schedule(start: Date, end: Date, months: i32, cal: &Arc<BitsetCalendar>) -> Schedule {
    ScheduleBuilder::new(start, end, Period::Months(months), cal.clone())
        .convention(BusinessDayConvention::ModifiedFollowing)
        .termination_convention(BusinessDayConvention::ModifiedFollowing)
        .rule(DateGenerationRule::Backward)
        .end_of_month(false)
        .try_build()
        .unwrap()
}

struct QuadFloatCoupon {
    t_val: f64,
    t_end: f64,
    t_pay: f64,
    frac: f64,
    idx_dcf: f64,
    df_v: f64,
    df_e: f64,
    df_p: f64,
}

/// Precomputed swap coupon data for fast independent 1D/2D quadrature reference pricing.
struct QuadSwapData {
    is_payer: bool,
    notional: f64,
    strike: f64,
    spread: f64,
    nu: f64,
    cash_model: CashAnnuityModel,
    t_e: f64,
    t_settle: f64,
    df_d_settle: f64,
    dt_gap: f64,
    fixed: Vec<(f64, f64, f64)>, // (t_pay, fraction, df_d_pay)
    float: Vec<QuadFloatCoupon>,
}

impl QuadSwapData {
    #[allow(clippy::too_many_arguments)]
    fn build(
        swaption: &DatedEuropeanSwaption<f64>,
        origin: Date,
        model_clock: &DayCounter,
        discount_clock: &DayCounter,
        forward_clock: &DayCounter,
        discount: &dyn YieldTermStructure<f64>,
        forward: &dyn YieldTermStructure<f64>,
    ) -> Self {
        let swap = swaption.underlying_swap();
        let exercise = swaption.exercise_date();
        let cash_model = match swaption.settlement() {
            DatedSwaptionSettlement::ParYield(cm) => cm,
            _ => panic!("expected ParYield settlement"),
        };
        let disc_d = CashflowDiscount::new(discount, discount_clock, origin).unwrap();
        let disc_f = CashflowDiscount::new(forward, forward_clock, origin).unwrap();
        let mtime = |d: Date| model_clock.year_fraction(origin, d, None, None);
        let t_e = mtime(exercise);
        let nu = match swap.fixed_tenor().months() {
            1 => 12.0,
            2 => 6.0,
            3 => 4.0,
            4 => 3.0,
            6 => 2.0,
            12 => 1.0,
            _ => panic!("unsupported fixed tenor"),
        };

        let mut fixed = Vec::new();
        let mut first_start = None;
        for f in swap.fixed_leg() {
            if f.accrual_start >= exercise {
                fixed.push((
                    mtime(f.payment_date),
                    f.fraction,
                    disc_d.at(f.payment_date).unwrap(),
                ));
                if first_start.is_none() {
                    first_start = Some((
                        f.accrual_start,
                        mtime(f.accrual_start),
                        disc_d.at(f.accrual_start).unwrap(),
                    ));
                }
            }
        }
        let (d_settle, t_settle, df_d_settle) = first_start.expect("active fixed leg");
        let dt_gap = if t_settle <= t_e + 1e-12 {
            0.0
        } else {
            swap.fixed_clock()
                .year_fraction(exercise, d_settle, None, None)
        };

        let mut float = Vec::new();
        for c in swap.floating_leg() {
            if c.accrual_start() >= exercise {
                let tv = mtime(c.fixing_value_date());
                let te = mtime(c.fixing_end_date());
                let tp = mtime(c.payment_date());
                let idx_dcf = c.index().day_counter().year_fraction(
                    c.fixing_value_date(),
                    c.fixing_end_date(),
                    None,
                    None,
                );
                float.push(QuadFloatCoupon {
                    t_val: tv,
                    t_end: te,
                    t_pay: tp,
                    frac: c.accrual_fraction(),
                    idx_dcf,
                    df_v: disc_f.at(c.fixing_value_date()).unwrap(),
                    df_e: disc_f.at(c.fixing_end_date()).unwrap(),
                    df_p: disc_d.at(c.payment_date()).unwrap(),
                });
            }
        }

        Self {
            is_payer: swap.side() == SwapType::Payer,
            notional: swap.notional(),
            strike: swaption.fixed_rate(),
            spread: swaption.spread(),
            nu,
            cash_model,
            t_e,
            t_settle,
            df_d_settle,
            dt_gap,
            fixed,
            float,
        }
    }

    #[inline]
    fn eval_payoff(
        &self,
        zb_discount: impl Fn(f64, f64) -> f64,
        zb_forward: impl Fn(f64, f64) -> f64,
    ) -> f64 {
        let mut fixed_annuity = 0.0;
        for &(tp, frac, df0) in &self.fixed {
            fixed_annuity += self.notional * frac * zb_discount(tp, df0);
        }
        let mut float_leg = 0.0;
        for c in &self.float {
            let ps = if c.t_val <= self.t_e {
                1.0
            } else {
                zb_forward(c.t_val, c.df_v)
            };
            let pe = zb_forward(c.t_end, c.df_e);
            let rate = (ps / pe - 1.0) / c.idx_dcf + self.spread;
            float_leg += self.notional * c.frac * rate * zb_discount(c.t_pay, c.df_p);
        }
        let s = float_leg / fixed_annuity;
        let base = 1.0 + s / self.nu;
        assert!(base > 0.0, "non-positive IRR base {base} in quadrature");
        let mut disc = 1.0;
        let mut irr_ann = 0.0;
        for &(_, frac, _) in &self.fixed {
            disc /= base;
            irr_ann += self.notional * frac * disc;
        }
        let df_settle = match self.cash_model {
            CashAnnuityModel::DiscountCurve => {
                if self.t_settle <= self.t_e + 1e-12 {
                    1.0
                } else {
                    zb_discount(self.t_settle, self.df_d_settle)
                }
            }
            CashAnnuityModel::SwapRate => {
                if self.dt_gap <= 0.0 {
                    1.0
                } else {
                    base.powf(-self.nu * self.dt_gap)
                }
            }
        };
        let sign = if self.is_payer { 1.0 } else { -1.0 };
        df_settle * irr_ann * (sign * (s - self.strike)).max(0.0)
    }
}

/// Independent 1D state-space quadrature under the `t_e`-forward measure for Hull–White 1F,
/// cross-checked against high-order probabilists' Gauss–Hermite quadrature.
#[allow(clippy::too_many_arguments)]
fn hw_quadrature_par_yield_european(
    swaption: &DatedEuropeanSwaption<f64>,
    hw: &HullWhite1F<f64>,
    discount: &dyn YieldTermStructure<f64>,
    forward: &dyn YieldTermStructure<f64>,
    discount_clock: &DayCounter,
    forward_clock: &DayCounter,
    model_clock: &DayCounter,
) -> f64 {
    let origin = discount.reference_date();
    let ex = swaption.exercise_date();
    let t_e = model_clock.year_fraction(origin, ex, None, None);
    let disc_d = CashflowDiscount::new(discount, discount_clock, origin).unwrap();
    let disc_f = CashflowDiscount::new(forward, forward_clock, origin).unwrap();
    let p0_d_e = disc_d.at(ex).unwrap();
    let p0_f_e = disc_f.at(ex).unwrap();
    let data = QuadSwapData::build(
        swaption,
        origin,
        model_clock,
        discount_clock,
        forward_clock,
        discount,
        forward,
    );

    let gsr = DatedGsrModel::from_hull_white(origin, model_clock.clone(), hw, 100.0).unwrap();
    // Under the t_e-forward measure Q^{t_e}, x_gsr(t_e) ~ N(0, y(t_e)).
    let sd = gsr.state_variance(t_e).sqrt();

    let payoff_at = |z: f64| -> f64 {
        let x_gsr = sd * z;
        data.eval_payoff(
            |tp, df0| gsr.zerobond(p0_d_e, df0, t_e, tp, x_gsr),
            |tp, df0| gsr.zerobond(p0_f_e, df0, t_e, tp, x_gsr),
        )
    };

    let inv_sqrt_2pi = std::f64::consts::TAU.sqrt().recip();
    let gl = gauss_legendre(64);
    let integrate_gl = |a: f64, b: f64| -> f64 {
        let half = 0.5 * (b - a);
        let mid = 0.5 * (a + b);
        half * gl
            .nodes()
            .iter()
            .zip(gl.weights())
            .map(|(&u, &w)| {
                let z = mid + half * u;
                w * (-0.5 * z * z).exp() * inv_sqrt_2pi * payoff_at(z)
            })
            .sum::<f64>()
    };
    let z_lo = -9.0;
    let z_hi = 9.0;
    let is_payer = swaption.underlying_swap().side() == SwapType::Payer;
    let z_split = if (payoff_at(z_lo) > 0.0) != (payoff_at(z_hi) > 0.0) {
        let mut lo = z_lo;
        let mut hi = z_hi;
        for _ in 0..80 {
            let mid = 0.5 * (lo + hi);
            let active = payoff_at(mid) > 0.0;
            if active == is_payer {
                hi = mid;
            } else {
                lo = mid;
            }
        }
        Some(0.5 * (lo + hi))
    } else {
        None
    };
    let exact = match z_split {
        Some(zs) => p0_d_e * (integrate_gl(z_lo, zs) + integrate_gl(zs, z_hi)),
        None => p0_d_e * integrate_gl(z_lo, z_hi),
    };

    // Independent probabilists' Gauss–Hermite check (order 160) agrees closely even across the kink.
    let gh = probabilist_gauss_hermite(160).unwrap();
    let gh_val = p0_d_e
        * gh.nodes()
            .iter()
            .zip(gh.weights())
            .map(|(&z, &w)| w * payoff_at(z))
            .sum::<f64>();
    let scale = swaption.underlying_swap().notional();
    assert!(
        (gh_val - exact).abs() < 5e-5 * scale,
        "1D GH(160)={gh_val} vs split-GL exact={exact}"
    );
    exact
}

/// Independent 2D Gauss–Hermite + kink-split state quadrature under the `t_e`-forward measure
/// for G2++.
#[allow(clippy::too_many_arguments)]
fn g2_quadrature_par_yield_european(
    swaption: &DatedEuropeanSwaption<f64>,
    g2: &G2PlusPlus<f64>,
    discount: &dyn YieldTermStructure<f64>,
    forward: &dyn YieldTermStructure<f64>,
    discount_clock: &DayCounter,
    forward_clock: &DayCounter,
    model_clock: &DayCounter,
    n_gh: usize,
) -> f64 {
    let origin = discount.reference_date();
    let ex = swaption.exercise_date();
    let t_e = model_clock.year_fraction(origin, ex, None, None);
    let disc_d = CashflowDiscount::new(discount, discount_clock, origin).unwrap();
    let disc_f = CashflowDiscount::new(forward, forward_clock, origin).unwrap();
    let p0_d_e = disc_d.at(ex).unwrap();
    let p0_f_e = disc_f.at(ex).unwrap();
    let data = QuadSwapData::build(
        swaption,
        origin,
        model_clock,
        discount_clock,
        forward_clock,
        discount,
        forward,
    );

    // Exact bivariate Gaussian law of (x(t_e), y(t_e)) under Q^{t_e} (Brigo & Mercurio Lemma 4.2.2).
    let ba_e = G2PlusPlus::b_fn(g2.a, t_e);
    let bb_e = G2PlusPlus::b_fn(g2.b, t_e);
    let var_x = g2.sigma * g2.sigma * G2PlusPlus::b_fn(2.0 * g2.a, t_e);
    let var_y = g2.eta * g2.eta * G2PlusPlus::b_fn(2.0 * g2.b, t_e);
    let cov_xy = g2.rho * g2.sigma * g2.eta * G2PlusPlus::b_fn(g2.a + g2.b, t_e);
    let sd_x = var_x.sqrt();
    let sd_y = var_y.sqrt();
    let rho_xy = cov_xy / (sd_x * sd_y);
    let ortho = (1.0 - rho_xy * rho_xy).sqrt();

    let b_diff = |k1: f64, k2: f64| -> f64 {
        (G2PlusPlus::b_fn(k1, t_e) - G2PlusPlus::b_fn(k1 + k2, t_e)) / k2
    };
    let mu_x = -(0.5 * g2.sigma * g2.sigma * ba_e * ba_e
        + g2.rho * g2.sigma * g2.eta * b_diff(g2.a, g2.b));
    let mu_y =
        -(0.5 * g2.eta * g2.eta * bb_e * bb_e + g2.rho * g2.sigma * g2.eta * b_diff(g2.b, g2.a));

    let v_te = g2.v_fn(t_e);
    let zb = |p0_t: f64, p0_tp: f64, tp: f64, x: f64, y: f64| -> f64 {
        if tp <= t_e {
            return 1.0;
        }
        let tau = tp - t_e;
        let a_exp = (0.5 * (g2.v_fn(tau) - g2.v_fn(tp) + v_te)).exp();
        (p0_tp / p0_t)
            * a_exp
            * (-G2PlusPlus::b_fn(g2.a, tau) * x - G2PlusPlus::b_fn(g2.b, tau) * y).exp()
    };

    let rule = probabilist_gauss_hermite(n_gh).unwrap();
    let gl = gauss_legendre(32);
    let inv_sqrt_2pi = std::f64::consts::TAU.sqrt().recip();
    let is_payer = swaption.underlying_swap().side() == SwapType::Payer;

    // Outer Gauss–Hermite over z1; inner kink-split Gauss–Legendre over z2 for sharp accuracy.
    let mut expectation = 0.0;
    for (&z1, &w1) in rule.nodes().iter().zip(rule.weights()) {
        let x = mu_x + sd_x * z1;
        let payoff_z2 = |z2: f64| -> f64 {
            let y = mu_y + sd_y * (rho_xy * z1 + ortho * z2);
            data.eval_payoff(
                |tp, df0| zb(p0_d_e, df0, tp, x, y),
                |tp, df0| zb(p0_f_e, df0, tp, x, y),
            )
        };
        let z_lo = -9.0;
        let z_hi = 9.0;
        let integrate_gl = |a: f64, b: f64| -> f64 {
            let half = 0.5 * (b - a);
            let mid = 0.5 * (a + b);
            half * gl
                .nodes()
                .iter()
                .zip(gl.weights())
                .map(|(&u, &w)| {
                    let z2 = mid + half * u;
                    w * (-0.5 * z2 * z2).exp() * inv_sqrt_2pi * payoff_z2(z2)
                })
                .sum::<f64>()
        };
        let inner = if (payoff_z2(z_lo) > 0.0) != (payoff_z2(z_hi) > 0.0) {
            let mut lo = z_lo;
            let mut hi = z_hi;
            for _ in 0..64 {
                let mid = 0.5 * (lo + hi);
                if (payoff_z2(mid) > 0.0) == is_payer {
                    hi = mid;
                } else {
                    lo = mid;
                }
            }
            let zs = 0.5 * (lo + hi);
            integrate_gl(z_lo, zs) + integrate_gl(zs, z_hi)
        } else {
            integrate_gl(z_lo, z_hi)
        };
        expectation += w1 * inner;
    }
    p0_d_e * expectation
}

fn central_fd4_first(f: impl Fn(f64) -> f64, x: f64, h: f64) -> f64 {
    (-f(x + 2.0 * h) + 8.0 * f(x + h) - 8.0 * f(x - h) + f(x - 2.0 * h)) / (12.0 * h)
}

fn central_fd4_second(f: impl Fn(f64) -> f64, x: f64, h: f64) -> f64 {
    (-f(x + 2.0 * h) + 16.0 * f(x + h) - 30.0 * f(x) + 16.0 * f(x - h) - f(x - 2.0 * h))
        / (12.0 * h * h)
}

// =============================================================================
// Acceptance Test 1: 1D HW & 2D G2++ European Cash-Settled IRR Par-Yield FD vs
// Independent 1D/2D Gauss-Hermite State Quadrature (< 1e-4)
// =============================================================================

#[test]
fn fd_hw_and_g2_european_par_yield_converge_to_state_quadrature() {
    let origin = ymd(2024, 6, 14);
    let dc = DayCounter::Act365Fixed;
    let ibor = clean_ibor_6m();
    let fix = IndexFixings::empty(&ibor);

    let disc = FlatForwardCurve::new(origin, 0.028_f64);
    let fwd = FlatForwardCurve::new(origin, 0.033_f64);
    let mkt = IndexMarket {
        as_of: origin,
        history: &fix,
        policy: FixingPolicy::default(),
        forward: &fwd,
        curve_clock: &dc,
    };

    let hw = HullWhite1F {
        a: 0.045_f64,
        sigma: 0.011,
    };
    let g2 = G2PlusPlus {
        a: 0.05_f64,
        sigma: 0.009,
        b: 0.14,
        eta: 0.007,
        rho: -0.65,
    };

    let fd_hw = FdHullWhiteSwaptionEngine::new(140, 141, 4, 1e-5, FdSwaptionScheme::CrankNicolson);
    let fd_g2 = FdG2SwaptionEngine::new(100, 55, 55, 4, 1e-5, FdSwaptionScheme::Hundsdorfer);

    // Test immediate settlement (exercise == swap start), deferred settlement (exercise < swap start),
    // both Payer and Receiver, semiannual and annual fixed legs, and DiscountCurve + SwapRate models.
    let cases = [
        (
            "immediate payer annual DiscountCurve",
            ymd(2025, 6, 14),
            ymd(2025, 6, 14),
            ymd(2030, 6, 14),
            Period::Years(1),
            SwapType::Payer,
            0.032,
            CashAnnuityModel::DiscountCurve,
        ),
        (
            "deferred receiver semiannual DiscountCurve",
            ymd(2025, 6, 14),
            ymd(2025, 7, 14),
            ymd(2029, 7, 14),
            Period::Months(6),
            SwapType::Receiver,
            0.036,
            CashAnnuityModel::DiscountCurve,
        ),
        (
            "deferred payer semiannual SwapRate",
            ymd(2025, 6, 14),
            ymd(2025, 7, 14),
            ymd(2029, 7, 14),
            Period::Months(6),
            SwapType::Payer,
            0.031,
            CashAnnuityModel::SwapRate,
        ),
    ];

    for (label, ex, start, end, fixed_tenor, side, strike, cm) in cases {
        let swap = build_clean_swap(ibor.clone(), start, end, fixed_tenor, side, 1.0);
        let swaption = DatedEuropeanSwaption::new(
            swap.clone(),
            ex,
            strike,
            0.0,
            DatedSwaptionSettlement::ParYield(cm),
        )
        .unwrap();
        let phys_swaption =
            DatedEuropeanSwaption::new(swap, ex, strike, 0.0, DatedSwaptionSettlement::Physical)
                .unwrap();

        let hw_fd = fd_hw
            .price_european(&swaption, &hw, &mkt, &disc, &dc, &dc)
            .unwrap();
        let hw_quad = hw_quadrature_par_yield_european(&swaption, &hw, &disc, &fwd, &dc, &dc, &dc);
        let hw_phys = fd_hw
            .price_european(&phys_swaption, &hw, &mkt, &disc, &dc, &dc)
            .unwrap();
        assert!(
            (hw_fd - hw_quad).abs() < 1e-4,
            "1D HW {label}: fd={hw_fd}, quad={hw_quad}, diff={}",
            (hw_fd - hw_quad).abs()
        );
        // Par-yield IRR settlement differs genuinely from physical settlement due to annuity convexity.
        assert!(
            (hw_fd - hw_phys).abs() > 1e-5,
            "1D HW {label}: expected distinct par-yield vs physical price ({hw_fd} vs {hw_phys})"
        );

        let g2_fd = fd_g2
            .price_european(&swaption, &g2, &mkt, &disc, &dc, &dc)
            .unwrap();
        let g2_quad =
            g2_quadrature_par_yield_european(&swaption, &g2, &disc, &fwd, &dc, &dc, &dc, 40);
        assert!(
            (g2_fd - g2_quad).abs() < 1e-4,
            "2D G2++ {label}: fd={g2_fd}, quad={g2_quad}, diff={}",
            (g2_fd - g2_quad).abs()
        );
    }
}

// =============================================================================
// Acceptance Test 2: Bermudan Cash-Settled Par-Yield No-Arbitrage Inequality
// Bermudan >= max_k European_k (1D HW, piecewise GSR, and 2D G2++)
// =============================================================================

#[test]
fn fd_hw_and_g2_bermudan_par_yield_dominates_max_european() {
    let origin = ymd(2024, 6, 14);
    let dc = DayCounter::Act365Fixed;
    let ibor = clean_ibor_6m();
    let fix = IndexFixings::empty(&ibor);
    let disc = FlatForwardCurve::new(origin, 0.029_f64);
    let fwd = FlatForwardCurve::new(origin, 0.033_f64);
    let mkt = IndexMarket {
        as_of: origin,
        history: &fix,
        policy: FixingPolicy::default(),
        forward: &fwd,
        curve_clock: &dc,
    };

    let hw = HullWhite1F {
        a: 0.04_f64,
        sigma: 0.012,
    };
    let g2 = G2PlusPlus {
        a: 0.05_f64,
        sigma: 0.009,
        b: 0.13,
        eta: 0.007,
        rho: -0.60,
    };
    let fd_hw = FdHullWhiteSwaptionEngine::new(100, 101, 2, 1e-5, FdSwaptionScheme::CrankNicolson);
    let fd_g2 = FdG2SwaptionEngine::new(80, 41, 41, 2, 1e-5, FdSwaptionScheme::Hundsdorfer);

    // 4 annual exercise dates with 5-day deferred settlement (notice < effective)
    let eff_dates = [
        ymd(2025, 6, 14),
        ymd(2026, 6, 14),
        ymd(2027, 6, 14),
        ymd(2028, 6, 14),
    ];
    let rights: Vec<HwExerciseRight> = eff_dates
        .iter()
        .map(|&eff| HwExerciseRight {
            notice: eff.add_days(-5),
            effective: eff,
        })
        .collect();
    let end = ymd(2029, 6, 14);

    for (side, strike) in [(SwapType::Payer, 0.033), (SwapType::Receiver, 0.034)] {
        let swap = build_clean_swap(
            ibor.clone(),
            eff_dates[0],
            end,
            Period::Years(1),
            side,
            1000.0,
        );
        let berm =
            DatedBermudanSwaption::new(swap.clone(), rights.clone(), strike, 1.0, 0.0).unwrap();
        let settle = DatedSwaptionSettlement::ParYield(CashAnnuityModel::DiscountCurve);

        let hw_berm = fd_hw
            .price_bermudan_with_settlement(&berm, settle, &hw, &mkt, &disc, &dc, &dc)
            .unwrap();
        let g2_berm = fd_g2
            .price_bermudan_with_settlement(&berm, settle, &g2, &mkt, &disc, &dc, &dc)
            .unwrap();

        let mut max_hw_eu = 0.0_f64;
        let mut max_g2_eu = 0.0_f64;
        for r in &rights {
            let sub_swap = build_clean_swap(
                ibor.clone(),
                r.effective,
                end,
                Period::Years(1),
                side,
                1000.0,
            );
            let eu = DatedEuropeanSwaption::new(sub_swap, r.notice, strike, 0.0, settle).unwrap();
            max_hw_eu = max_hw_eu.max(
                fd_hw
                    .price_european(&eu, &hw, &mkt, &disc, &dc, &dc)
                    .unwrap(),
            );
            max_g2_eu = max_g2_eu.max(
                fd_g2
                    .price_european(&eu, &g2, &mkt, &disc, &dc, &dc)
                    .unwrap(),
            );
        }

        assert!(
            hw_berm > max_hw_eu && hw_berm >= max_hw_eu - 1e-10,
            "1D HW {side:?}: Bermudan={hw_berm} must strictly dominate max European={max_hw_eu}"
        );
        assert!(
            g2_berm > max_g2_eu && g2_berm >= max_g2_eu - 1e-10,
            "2D G2++ {side:?}: Bermudan={g2_berm} must strictly dominate max European={max_g2_eu}"
        );

        // Piecewise GSR with uniform parameters matches HullWhite1F identically.
        let gsr = DatedGsrModel::new(
            origin,
            dc.clone(),
            vec![ymd(2026, 6, 14), ymd(2027, 6, 14)],
            vec![hw.sigma; 3],
            vec![hw.a; 3],
            20.0,
        )
        .unwrap();
        let gsr_berm = fd_hw
            .price_bermudan_gsr_with_settlement(&berm, settle, &gsr, &mkt, &disc, &dc)
            .unwrap();
        near(gsr_berm, hw_berm, 1e-10);
    }
}

// =============================================================================
// Acceptance Test 3: Zero-Vol Limit Exact Match to Intrinsic
// P(0, T_settle) * A_IRR(S_0) * (eta * (S_0 - K))_+
// =============================================================================

#[test]
fn fd_hw_and_g2_par_yield_zero_vol_limit_matches_intrinsic() {
    let origin = ymd(2024, 6, 14);
    let dc = DayCounter::Act365Fixed;
    let ibor = clean_ibor_6m();
    let fix = IndexFixings::empty(&ibor);

    let hw_zero = HullWhite1F {
        a: 0.04_f64,
        sigma: 0.0,
    };
    let hw_tiny = HullWhite1F {
        a: 0.04_f64,
        sigma: 1e-6,
    };
    let g2_zero = G2PlusPlus {
        a: 0.05_f64,
        sigma: 0.0,
        b: 0.12,
        eta: 0.0,
        rho: -0.5,
    };
    let g2_tiny = G2PlusPlus {
        a: 0.05_f64,
        sigma: 1e-6,
        b: 0.12,
        eta: 1e-6,
        rho: -0.5,
    };
    let fd_hw = FdHullWhiteSwaptionEngine::new(80, 61, 2, 1e-5, FdSwaptionScheme::CrankNicolson);
    let fd_g2 = FdG2SwaptionEngine::new(60, 25, 25, 2, 1e-5, FdSwaptionScheme::Hundsdorfer);

    // Include positive rates, deferred settlement, OTM, and S_0 == 0.0 (removable-singularity check).
    let scenarios = [
        (
            "deferred ITM payer multi-curve",
            0.025,
            0.036,
            ymd(2025, 6, 14),
            ymd(2025, 6, 28),
            ymd(2029, 6, 28),
            Period::Months(6),
            SwapType::Payer,
            0.020,
        ),
        (
            "immediate ITM receiver",
            0.030,
            0.030,
            ymd(2025, 6, 14),
            ymd(2025, 6, 14),
            ymd(2028, 6, 14),
            Period::Years(1),
            SwapType::Receiver,
            0.045,
        ),
        (
            "OTM payer",
            0.030,
            0.030,
            ymd(2025, 6, 14),
            ymd(2025, 6, 14),
            ymd(2028, 6, 14),
            Period::Years(1),
            SwapType::Payer,
            0.060,
        ),
        (
            "zero-rate S0 = 0 smooth limit",
            0.0,
            0.0,
            ymd(2025, 6, 14),
            ymd(2025, 6, 24),
            ymd(2028, 6, 24),
            Period::Months(6),
            SwapType::Receiver,
            0.020,
        ),
    ];

    for (label, r_d, r_f, ex, start, end, fixed_tenor, side, strike) in scenarios {
        let disc = FlatForwardCurve::new(origin, r_d);
        let fwd = FlatForwardCurve::new(origin, r_f);
        let mkt = IndexMarket {
            as_of: origin,
            history: &fix,
            policy: FixingPolicy::default(),
            forward: &fwd,
            curve_clock: &dc,
        };
        let swap = build_clean_swap(ibor.clone(), start, end, fixed_tenor, side, 1000.0);
        let swaption = DatedEuropeanSwaption::new(
            swap.clone(),
            ex,
            strike,
            0.0,
            DatedSwaptionSettlement::ParYield(CashAnnuityModel::DiscountCurve),
        )
        .unwrap();

        // Direct closed-form intrinsic P(0, T_settle) * A_IRR(S_0) * (eta * (S_0 - K))_+
        let swap_val = swap
            .price(
                &mkt,
                &disc,
                &dc,
                SwapValuationDates::at(origin),
                0.0,
                1.0,
                0.0,
            )
            .unwrap();
        let s0 = swap_val.fair_fixed_rate.unwrap();
        let nu = 12.0 / (fixed_tenor.months() as f64);
        let mut d_irr = 1.0;
        let mut a_irr = 0.0;
        for f in swap.fixed_leg() {
            d_irr /= 1.0 + s0 / nu;
            a_irr += swap.notional() * f.fraction * d_irr;
        }
        let p0_settle = CashflowDiscount::new(&disc, &dc, origin)
            .unwrap()
            .at(start)
            .unwrap();
        let eta = if side == SwapType::Payer { 1.0 } else { -1.0 };
        let expected = p0_settle * a_irr * (eta * (s0 - strike)).max(0.0);

        let hw0 = fd_hw
            .price_european(&swaption, &hw_zero, &mkt, &disc, &dc, &dc)
            .unwrap();
        let g20 = fd_g2
            .price_european(&swaption, &g2_zero, &mkt, &disc, &dc, &dc)
            .unwrap();
        near(hw0, expected, 1e-12);
        near(g20, expected, 1e-12);

        // Full PDE rollback at sigma -> 0+ also converges to the exact intrinsic value.
        let hw_t = fd_hw
            .price_european(&swaption, &hw_tiny, &mkt, &disc, &dc, &dc)
            .unwrap();
        let g2_t = fd_g2
            .price_european(&swaption, &g2_tiny, &mkt, &disc, &dc, &dc)
            .unwrap();
        assert!(
            (hw_t - expected).abs() < 1e-5,
            "1D HW tiny-vol {label}: {hw_t} vs {expected}"
        );
        assert!(
            (g2_t - expected).abs() < 1e-5,
            "2D G2++ tiny-vol {label}: {g2_t} vs {expected}"
        );
    }

    // Zero-vol Bermudan matches max_k intrinsic_k to machine precision.
    let disc = Curve::new(origin, 0.022_f64, 0.004);
    let fwd = Curve::new(origin, 0.026_f64, 0.005);
    let mkt = IndexMarket {
        as_of: origin,
        history: &fix,
        policy: FixingPolicy::default(),
        forward: &fwd,
        curve_clock: &dc,
    };
    let effs = [ymd(2025, 6, 14), ymd(2026, 6, 14), ymd(2027, 6, 14)];
    let end = ymd(2029, 6, 14);
    let rights: Vec<HwExerciseRight> = effs
        .iter()
        .map(|&e| HwExerciseRight {
            notice: e.add_days(-3),
            effective: e,
        })
        .collect();
    let swap = build_clean_swap(
        ibor.clone(),
        effs[0],
        end,
        Period::Years(1),
        SwapType::Payer,
        500.0,
    );
    let berm = DatedBermudanSwaption::new(swap, rights.clone(), 0.032, 1.0, 0.0).unwrap();
    let settle = DatedSwaptionSettlement::ParYield(CashAnnuityModel::DiscountCurve);
    let expected_berm = rights
        .iter()
        .map(|r| {
            let sub = build_clean_swap(
                ibor.clone(),
                r.effective,
                end,
                Period::Years(1),
                SwapType::Payer,
                500.0,
            );
            let eu = DatedEuropeanSwaption::new(sub, r.notice, 0.032, 0.0, settle).unwrap();
            fd_hw
                .price_european(&eu, &hw_zero, &mkt, &disc, &dc, &dc)
                .unwrap()
        })
        .fold(0.0_f64, f64::max);
    let hw_berm0 = fd_hw
        .price_bermudan_with_settlement(&berm, settle, &hw_zero, &mkt, &disc, &dc, &dc)
        .unwrap();
    let g2_berm0 = fd_g2
        .price_bermudan_with_settlement(&berm, settle, &g2_zero, &mkt, &disc, &dc, &dc)
        .unwrap();
    near(hw_berm0, expected_berm, 1e-12);
    near(g2_berm0, expected_berm, 1e-12);
}

// =============================================================================
// Acceptance Test 4: Dual / Dual2 / TapeVar Sensitivities vs 4th-Order Central FD
// + TapeScope::rollback_on_err on Invalid IRR Domain
// =============================================================================

#[test]
fn fd_par_yield_ad_dual_dual2_tapevar_and_irr_domain_rollback() {
    let origin = ymd(2024, 6, 14);
    let dc = DayCounter::Act365Fixed;
    let ibor = clean_ibor_6m();
    let fix = IndexFixings::empty(&ibor);
    let ex = ymd(2025, 6, 14);
    let start = ymd(2025, 6, 20);
    let end = ymd(2029, 6, 20);
    let swap = build_clean_swap(
        ibor.clone(),
        start,
        end,
        Period::Months(6),
        SwapType::Payer,
        1000.0,
    );
    let settle = DatedSwaptionSettlement::ParYield(CashAnnuityModel::DiscountCurve);

    // 1. 1D HW Dual, Dual2, and TapeVar vs 4th-order central FD (at both r = 3% and r = 0%!).
    let fd_hw = FdHullWhiteSwaptionEngine::new(40, 45, 2, 1e-5, FdSwaptionScheme::CrankNicolson);
    let eval_hw = |r: f64, k: f64| -> f64 {
        let curve = FlatForwardCurve::new(origin, r);
        let mkt = IndexMarket {
            as_of: origin,
            history: &fix,
            policy: FixingPolicy::default(),
            forward: &curve,
            curve_clock: &dc,
        };
        let hw = HullWhite1F {
            a: 0.04,
            sigma: 0.011,
        };
        let sw = DatedEuropeanSwaption::new(swap.clone(), ex, k, 0.0, settle).unwrap();
        fd_hw
            .price_european(&sw, &hw, &mkt, &curve, &dc, &dc)
            .unwrap()
    };

    for (r0, k0, h_d2) in [(0.03, 0.026, 5e-5), (0.0, -0.06, 2e-4)] {
        // Dual<2>: d/dr and d/dK
        let d_curve = FlatForwardCurve::new(origin, Dual::<2>::variable(r0, 0));
        let d_mkt = IndexMarket {
            as_of: origin,
            history: &fix,
            policy: FixingPolicy::default(),
            forward: &d_curve,
            curve_clock: &dc,
        };
        let d_hw = HullWhite1F {
            a: Dual::from_value(0.04),
            sigma: Dual::from_value(0.011),
        };
        let d_sw = DatedEuropeanSwaption::new(
            swap.clone(),
            ex,
            Dual::variable(k0, 1),
            Dual::from_value(0.0),
            settle,
        )
        .unwrap();
        let res_dual = fd_hw
            .price_european(&d_sw, &d_hw, &d_mkt, &d_curve, &dc, &dc)
            .unwrap();

        let h = 1e-5;
        let fd_dr = central_fd4_first(|r| eval_hw(r, k0), r0, h);
        let fd_dk = central_fd4_first(|k| eval_hw(r0, k), k0, h);
        near(res_dual.d[0], fd_dr, 1e-5);
        near(res_dual.d[1], fd_dk, 1e-5);

        // Dual2: 1st and 2nd derivatives wrt r (step h_d2 stays inside the smooth fixed-grid active set)
        let d2_curve = FlatForwardCurve::new(origin, Dual2::<1>::variable(r0, 0));
        let d2_mkt = IndexMarket {
            as_of: origin,
            history: &fix,
            policy: FixingPolicy::default(),
            forward: &d2_curve,
            curve_clock: &dc,
        };
        let d2_hw = HullWhite1F {
            a: Dual2::from_value(0.04),
            sigma: Dual2::from_value(0.011),
        };
        let d2_sw = DatedEuropeanSwaption::new(
            swap.clone(),
            ex,
            Dual2::from_value(k0),
            Dual2::from_value(0.0),
            settle,
        )
        .unwrap();
        let res_d2 = fd_hw
            .price_european(&d2_sw, &d2_hw, &d2_mkt, &d2_curve, &dc, &dc)
            .unwrap();
        let fd_d2r = central_fd4_second(|r| eval_hw(r, k0), r0, h_d2);
        near(res_d2.d1[0], fd_dr, 1e-5);
        near(res_d2.d2[0][0], fd_d2r, 1e-2);

        // TapeVar reverse-mode AAD
        let guard = TapeScope::guard();
        let r_tv = TapeScope::with_active(|t| t.input(r0));
        let k_tv = TapeScope::with_active(|t| t.input(k0));
        let tv_curve = FlatForwardCurve::new(origin, r_tv);
        let tv_mkt = IndexMarket {
            as_of: origin,
            history: &fix,
            policy: FixingPolicy::default(),
            forward: &tv_curve,
            curve_clock: &dc,
        };
        let tv_hw = HullWhite1F {
            a: TapeVar::from_f64(0.04),
            sigma: TapeVar::from_f64(0.011),
        };
        let tv_sw =
            DatedEuropeanSwaption::new(swap.clone(), ex, k_tv, TapeVar::from_f64(0.0), settle)
                .unwrap();
        let out_tv = fd_hw
            .price_european(&tv_sw, &tv_hw, &tv_mkt, &tv_curve, &dc, &dc)
            .unwrap();
        let adj = TapeScope::gradient_from(out_tv);
        near(out_tv.val(), res_dual.val, 1e-12);
        near(adj.gradient(r_tv), res_dual.d[0], 1e-10);
        near(adj.gradient(k_tv), res_dual.d[1], 1e-10);
        let mut tape: ArenaTape = guard.stop().unwrap();
        tape.clear();
    }

    // 2. 2D G2++ Dual, Dual2, and TapeVar vs 4th-order central FD (wrt r, K, rho).
    let fd_g2 = FdG2SwaptionEngine::new(24, 21, 21, 2, 1e-5, FdSwaptionScheme::Hundsdorfer);
    let eval_g2 = |r: f64, k: f64, rho: f64| -> f64 {
        let curve = FlatForwardCurve::new(origin, r);
        let mkt = IndexMarket {
            as_of: origin,
            history: &fix,
            policy: FixingPolicy::default(),
            forward: &curve,
            curve_clock: &dc,
        };
        let g2 = G2PlusPlus {
            a: 0.05,
            sigma: 0.009,
            b: 0.12,
            eta: 0.007,
            rho,
        };
        let sw = DatedEuropeanSwaption::new(swap.clone(), ex, k, 0.0, settle).unwrap();
        fd_g2
            .price_european(&sw, &g2, &mkt, &curve, &dc, &dc)
            .unwrap()
    };

    let (r0, k0, rho0) = (0.03, 0.027, -0.60);
    let d_curve = FlatForwardCurve::new(origin, Dual::<3>::variable(r0, 0));
    let d_mkt = IndexMarket {
        as_of: origin,
        history: &fix,
        policy: FixingPolicy::default(),
        forward: &d_curve,
        curve_clock: &dc,
    };
    let d_g2 = G2PlusPlus {
        a: Dual::from_value(0.05),
        sigma: Dual::from_value(0.009),
        b: Dual::from_value(0.12),
        eta: Dual::from_value(0.007),
        rho: Dual::variable(rho0, 2),
    };
    let d_sw = DatedEuropeanSwaption::new(
        swap.clone(),
        ex,
        Dual::variable(k0, 1),
        Dual::from_value(0.0),
        settle,
    )
    .unwrap();
    let g2_dual = fd_g2
        .price_european(&d_sw, &d_g2, &d_mkt, &d_curve, &dc, &dc)
        .unwrap();
    let h = 1e-6;
    near(
        g2_dual.d[0],
        central_fd4_first(|r| eval_g2(r, k0, rho0), r0, h),
        1e-4,
    );
    near(
        g2_dual.d[1],
        central_fd4_first(|k| eval_g2(r0, k, rho0), k0, h),
        1e-4,
    );
    near(
        g2_dual.d[2],
        central_fd4_first(|rh| eval_g2(r0, k0, rh), rho0, h),
        1e-4,
    );

    // Dual2 wrt r on 2D G2++ (use deep-ITM strike so all 2D grid nodes stay strictly smooth across r0 +/- 2h)
    let k_smooth = -0.03;
    let d2_curve = FlatForwardCurve::new(origin, Dual2::<1>::variable(r0, 0));
    let d2_mkt = IndexMarket {
        as_of: origin,
        history: &fix,
        policy: FixingPolicy::default(),
        forward: &d2_curve,
        curve_clock: &dc,
    };
    let d2_g2 = G2PlusPlus {
        a: Dual2::from_value(0.05),
        sigma: Dual2::from_value(0.009),
        b: Dual2::from_value(0.12),
        eta: Dual2::from_value(0.007),
        rho: Dual2::from_value(rho0),
    };
    let d2_sw = DatedEuropeanSwaption::new(
        swap.clone(),
        ex,
        Dual2::from_value(k_smooth),
        Dual2::from_value(0.0),
        settle,
    )
    .unwrap();
    let g2_d2 = fd_g2
        .price_european(&d2_sw, &d2_g2, &d2_mkt, &d2_curve, &dc, &dc)
        .unwrap();
    near(
        g2_d2.d1[0],
        central_fd4_first(|r| eval_g2(r, k_smooth, rho0), r0, 1e-4),
        1e-5,
    );
    near(
        g2_d2.d2[0][0],
        central_fd4_second(|r| eval_g2(r, k_smooth, rho0), r0, 2e-4),
        2e-2,
    );

    // TapeVar reverse-mode AAD on 2D G2++
    let guard = TapeScope::guard();
    let r_tv = TapeScope::with_active(|t| t.input(r0));
    let k_tv = TapeScope::with_active(|t| t.input(k0));
    let rho_tv = TapeScope::with_active(|t| t.input(rho0));
    let tv_curve = FlatForwardCurve::new(origin, r_tv);
    let tv_mkt = IndexMarket {
        as_of: origin,
        history: &fix,
        policy: FixingPolicy::default(),
        forward: &tv_curve,
        curve_clock: &dc,
    };
    let tv_g2 = G2PlusPlus {
        a: TapeVar::from_f64(0.05),
        sigma: TapeVar::from_f64(0.009),
        b: TapeVar::from_f64(0.12),
        eta: TapeVar::from_f64(0.007),
        rho: rho_tv,
    };
    let tv_sw =
        DatedEuropeanSwaption::new(swap.clone(), ex, k_tv, TapeVar::from_f64(0.0), settle).unwrap();
    let out_g2 = fd_g2
        .price_european(&tv_sw, &tv_g2, &tv_mkt, &tv_curve, &dc, &dc)
        .unwrap();
    let adj_g2 = TapeScope::gradient_from(out_g2);
    near(out_g2.val(), g2_dual.val, 1e-12);
    near(adj_g2.gradient(r_tv), g2_dual.d[0], 1e-10);
    near(adj_g2.gradient(k_tv), g2_dual.d[1], 1e-10);
    near(adj_g2.gradient(rho_tv), g2_dual.d[2], 1e-10);

    // 2b. Bermudan cash-settled IRR par-yield Dual + TapeVar AD parity vs 4th-order central FD.
    let berm_rights = vec![
        HwExerciseRight {
            notice: ex,
            effective: start,
        },
        HwExerciseRight {
            notice: ymd(2026, 6, 14),
            effective: ymd(2026, 6, 20),
        },
    ];
    let eval_hw_berm = |r: f64, k: f64| -> f64 {
        let c = FlatForwardCurve::new(origin, r);
        let m = IndexMarket {
            as_of: origin,
            history: &fix,
            policy: FixingPolicy::default(),
            forward: &c,
            curve_clock: &dc,
        };
        let hw = HullWhite1F {
            a: 0.04,
            sigma: 0.011,
        };
        let b = DatedBermudanSwaption::new(swap.clone(), berm_rights.clone(), k, 1.0, 0.0).unwrap();
        fd_hw
            .price_bermudan_with_settlement(&b, settle, &hw, &m, &c, &dc, &dc)
            .unwrap()
    };
    let berm_dual = {
        let c = FlatForwardCurve::new(origin, Dual::<2>::variable(0.03, 0));
        let m = IndexMarket {
            as_of: origin,
            history: &fix,
            policy: FixingPolicy::default(),
            forward: &c,
            curve_clock: &dc,
        };
        let hw = HullWhite1F {
            a: Dual::from_value(0.04),
            sigma: Dual::from_value(0.011),
        };
        let b = DatedBermudanSwaption::new(
            swap.clone(),
            berm_rights.clone(),
            Dual::variable(0.026, 1),
            Dual::from_value(1.0),
            Dual::from_value(0.0),
        )
        .unwrap();
        fd_hw
            .price_bermudan_with_settlement(&b, settle, &hw, &m, &c, &dc, &dc)
            .unwrap()
    };
    near(
        berm_dual.d[0],
        central_fd4_first(|r| eval_hw_berm(r, 0.026), 0.03, 1e-6),
        1e-4,
    );
    near(
        berm_dual.d[1],
        central_fd4_first(|k| eval_hw_berm(0.03, k), 0.026, 1e-6),
        1e-4,
    );
    let berm_tv_obj = DatedBermudanSwaption::new(
        swap.clone(),
        berm_rights,
        TapeVar::from_f64(0.026),
        TapeVar::from_f64(1.0),
        TapeVar::from_f64(0.0),
    )
    .unwrap();
    let berm_tv_out = fd_hw
        .price_bermudan_with_settlement(
            &berm_tv_obj,
            settle,
            &HullWhite1F {
                a: TapeVar::from_f64(0.04),
                sigma: TapeVar::from_f64(0.011),
            },
            &tv_mkt,
            &tv_curve,
            &dc,
            &dc,
        )
        .unwrap();
    let adj_berm = TapeScope::gradient_from(berm_tv_out);
    near(berm_tv_out.val(), berm_dual.val, 1e-12);
    near(adj_berm.gradient(r_tv), berm_dual.d[0], 1e-10);

    // 3. TapeScope::rollback_on_err on invalid IRR domain (1 + S / nu <= 0) for 1D HW and 2D G2++.
    // Using an annual fixed leg (nu = 1) with spread = -1.5 drives S < -1 so 1 + S / nu <= 0
    // right inside the exercise slice after tape allocations have already occurred.
    let annual_swap = build_clean_swap(
        ibor.clone(),
        start,
        end,
        Period::Years(1),
        SwapType::Payer,
        1000.0,
    );
    let bad_eu = DatedEuropeanSwaption::new(
        annual_swap.clone(),
        ex,
        k_tv,
        TapeVar::from_f64(-1.5),
        settle,
    )
    .unwrap();
    let bad_berm = DatedBermudanSwaption::new(
        annual_swap,
        vec![
            HwExerciseRight {
                notice: ex,
                effective: start,
            },
            HwExerciseRight {
                notice: ymd(2026, 6, 14),
                effective: ymd(2026, 6, 20),
            },
        ],
        k_tv,
        TapeVar::from_f64(1.0),
        TapeVar::from_f64(-1.5),
    )
    .unwrap();

    let hw_live = HullWhite1F {
        a: TapeVar::from_f64(0.04),
        sigma: TapeVar::from_f64(0.011),
    };
    let hw_det = HullWhite1F {
        a: TapeVar::from_f64(0.04),
        sigma: TapeVar::from_f64(0.0),
    };
    let g2_det = G2PlusPlus {
        a: TapeVar::from_f64(0.05),
        sigma: TapeVar::from_f64(0.0),
        b: TapeVar::from_f64(0.12),
        eta: TapeVar::from_f64(0.0),
        rho: TapeVar::from_f64(-0.5),
    };

    let before = TapeScope::with_active(|t| t.len());
    assert!(matches!(
        fd_hw.price_european(&bad_eu, &hw_live, &tv_mkt, &tv_curve, &dc, &dc),
        Err(FdSwaptionError::InvalidIrrDomain)
    ));
    assert_eq!(TapeScope::with_active(|t| t.len()), before);

    assert!(matches!(
        fd_hw.price_european(&bad_eu, &hw_det, &tv_mkt, &tv_curve, &dc, &dc),
        Err(FdSwaptionError::InvalidIrrDomain)
    ));
    assert_eq!(TapeScope::with_active(|t| t.len()), before);

    assert!(matches!(
        fd_hw.price_bermudan_with_settlement(
            &bad_berm, settle, &hw_live, &tv_mkt, &tv_curve, &dc, &dc
        ),
        Err(FdSwaptionError::InvalidIrrDomain)
    ));
    assert_eq!(TapeScope::with_active(|t| t.len()), before);

    assert!(matches!(
        fd_g2.price_european(&bad_eu, &tv_g2, &tv_mkt, &tv_curve, &dc, &dc),
        Err(FdSwaptionError::InvalidIrrDomain)
    ));
    assert_eq!(TapeScope::with_active(|t| t.len()), before);

    assert!(matches!(
        fd_g2.price_european(&bad_eu, &g2_det, &tv_mkt, &tv_curve, &dc, &dc),
        Err(FdSwaptionError::InvalidIrrDomain)
    ));
    assert_eq!(TapeScope::with_active(|t| t.len()), before);

    assert!(matches!(
        fd_g2.price_bermudan_with_settlement(
            &bad_berm, settle, &tv_g2, &tv_mkt, &tv_curve, &dc, &dc
        ),
        Err(FdSwaptionError::InvalidIrrDomain)
    ));
    assert_eq!(TapeScope::with_active(|t| t.len()), before);

    let mut tape: ArenaTape = guard.stop().unwrap();
    tape.clear();
}

// =============================================================================
// Acceptance Test 5: TenorIborLegCashFlows & TenorSwaptionTransport with
// lag_business_days > 0 (2, 5 business days): Delayed-Payment Annuity/Swap Rate
// Parity & Smooth Dual/Dual2/TapeVar AD vs 4th-Order Central FD
// =============================================================================

#[test]
fn tenor_ibor_leg_and_transport_payment_lag_parity_and_ad() {
    let origin = ymd(2024, 6, 14);
    let cal = Arc::new(BitsetCalendar::target());
    let ib3 = target_ibor(3, &cal);
    let ib6 = target_ibor(6, &cal);
    let h3 = IndexFixings::empty(&ib3);
    let h6 = IndexFixings::empty(&ib6);
    let act360 = DayCounter::Act360;
    let act365 = DayCounter::Act365Fixed;
    let bond_dc = DayCounter::Thirty360(Thirty360Convention::BondBasis);

    let start = cal
        .try_advance(
            origin,
            Period::Years(1),
            BusinessDayConvention::Following,
            false,
        )
        .unwrap();
    let end = cal
        .try_advance(
            start,
            Period::Years(3),
            BusinessDayConvention::ModifiedFollowing,
            false,
        )
        .unwrap();
    let ex = cal
        .try_advance(
            start,
            Period::Days(-2),
            BusinessDayConvention::Preceding,
            false,
        )
        .unwrap();

    let disc = Curve::new(origin, 0.024_f64, 0.0025);
    let fwd3 = Curve::new(origin, 0.028_f64, 0.0030);
    let fwd6 = Curve::new(origin, 0.031_f64, 0.0032);
    let m3 = IndexMarket {
        as_of: origin,
        history: &h3,
        policy: FixingPolicy::default(),
        forward: &fwd3,
        curve_clock: &act365,
    };
    let m6 = IndexMarket {
        as_of: origin,
        history: &h6,
        policy: FixingPolicy::default(),
        forward: &fwd6,
        curve_clock: &act365,
    };

    let mut prev_annuity = f64::INFINITY;
    for lag in [0_u32, 2, 5] {
        let pay = SwapPayment {
            calendar: &cal,
            convention: BusinessDayConvention::ModifiedFollowing,
            lag_business_days: lag,
        };
        let swap = DatedIborSwap::from_schedules(
            &backward_schedule(start, end, 12, &cal),
            &backward_schedule(start, end, 3, &cal),
            DatedIborSwapTerms {
                side: SwapType::Payer,
                notional: 1_000.0,
                index: ib3.clone(),
                fixed_tenor: Period::Months(12),
                float_tenor: Period::Months(3),
                fixed_clock: bond_dc.clone(),
                float_clock: act360.clone(),
                fixed_payment: pay,
                float_payment: pay,
                coupon_convention: IborCouponConvention::default(),
            },
        )
        .unwrap();
        let val = swap
            .price(
                &m3,
                &disc,
                &act360,
                SwapValuationDates::at(origin),
                0.0,
                1.0,
                0.0,
            )
            .unwrap();
        let swap_fair = val.fair_fixed_rate.unwrap();
        // Positive payment lag delays cashflows and strictly reduces fixed annuity under positive rates.
        assert!(
            val.fixed_annuity < prev_annuity,
            "expected annuity to decrease with payment lag={lag}: {} vs {}",
            val.fixed_annuity,
            prev_annuity
        );
        prev_annuity = val.fixed_annuity;

        for mode in [
            TenorBasisSpreadMode::Continuous,
            TenorBasisSpreadMode::SimpleAdditive,
        ] {
            let cfs = TenorSwapCashFlows::from_swap(&swap, pay, &m3, &disc, &act360, mode).unwrap();
            let eq_pv = cfs.ibor.equivalent_pv(&disc, &act360).unwrap();
            near(eq_pv, val.floating_leg_npv, 1e-12);
            near(eq_pv / val.fixed_annuity, swap_fair, 1e-14);

            // Verify payment dates in `TenorIborLegCashFlows` advance strictly by business days when lag > 0.
            if lag > 0 {
                let first_q = pay.pay(swap.floating_leg()[0].accrual_start()).unwrap();
                let last_p = swap.floating_leg().last().unwrap().payment_date();
                assert_eq!(*cfs.ibor.float_dates.first().unwrap(), first_q);
                assert_eq!(*cfs.ibor.float_dates.last().unwrap(), last_p);
            }
        }

        // TenorSwaptionTransport with matching business-day payment lag preserves exact TSR invariants.
        let transport = TenorSwaptionTransport::new(
            ib3.clone(),
            ib6.clone(),
            Period::Months(12),
            Period::Months(6),
            bond_dc.clone(),
            act360.clone(),
            origin,
            act365.clone(),
        )
        .unwrap()
        .with_payment_lag(lag);
        assert_eq!(transport.payment_lag_business_days(), lag);

        let sec = transport
            .section_for_dates(ex, start, end, &m3, &m6, &disc, &act360)
            .unwrap();
        near(
            sec.swap_rate_final,
            sec.annuity_scaling * sec.swap_rate_target,
            1e-14,
        );
        let kb_atm = sec
            .base_strike(sec.swap_rate_final, TenorSwaptionStrikeMode::Exact)
            .unwrap();
        near(kb_atm, sec.swap_rate_base, 1e-15);

        let target_swap = DatedIborSwap::from_schedules(
            &backward_schedule(start, end, 6, &cal),
            &backward_schedule(start, end, 6, &cal),
            DatedIborSwapTerms {
                side: SwapType::Payer,
                notional: 10_000.0,
                index: ib6.clone(),
                fixed_tenor: Period::Months(6),
                float_tenor: Period::Months(6),
                fixed_clock: act360.clone(),
                float_clock: act360.clone(),
                fixed_payment: pay,
                float_payment: pay,
                coupon_convention: IborCouponConvention::default(),
            },
        )
        .unwrap();
        let sw = DatedEuropeanSwaption::new(
            target_swap.clone(),
            ex,
            sec.swap_rate_final,
            0.0,
            DatedSwaptionSettlement::Physical,
        )
        .unwrap();
        let priced = transport
            .price_swaption(&sw, &target_swap, &m3, &m6, &disc, &act360, false, |_| {
                Ok(SwaptionVolQuote {
                    model: OptionletModel::Normal,
                    volatility: 0.008,
                })
            })
            .unwrap();
        assert!(priced.npv > 0.0 && priced.npv.is_finite());

        // Mismatched payment lag on `target_swap` is still cleanly rejected.
        let wrong_transport = transport.clone().with_payment_lag(lag + 1);
        assert!(matches!(
            wrong_transport.section_for_swap(ex, &target_swap, &m3, &m6, &disc, &act360),
            Err(TenorVolError::UnsupportedPaymentLag)
        ));
    }

    // Smooth Dual, Dual2, and TapeVar AD vs 4th-order central FD for lag = 2 and lag = 5.
    for lag in [2_u32, 5] {
        let pay = SwapPayment {
            calendar: &cal,
            convention: BusinessDayConvention::ModifiedFollowing,
            lag_business_days: lag,
        };
        let swap = DatedIborSwap::from_schedules(
            &backward_schedule(start, end, 12, &cal),
            &backward_schedule(start, end, 3, &cal),
            DatedIborSwapTerms {
                side: SwapType::Payer,
                notional: 1_000.0,
                index: ib3.clone(),
                fixed_tenor: Period::Months(12),
                float_tenor: Period::Months(3),
                fixed_clock: bond_dc.clone(),
                float_clock: act360.clone(),
                fixed_payment: pay,
                float_payment: pay,
                coupon_convention: IborCouponConvention::default(),
            },
        )
        .unwrap();
        let notionals = vec![swap.notional(); swap.floating_leg().len()];

        for mode in [
            TenorBasisSpreadMode::Continuous,
            TenorBasisSpreadMode::SimpleAdditive,
        ] {
            let eval_f64 = |rd: f64, rf: f64| -> f64 {
                let d_c = Curve::new(origin, rd, 0.0025);
                let f_c = Curve::new(origin, rf, 0.0030);
                let m = IndexMarket {
                    as_of: origin,
                    history: &h3,
                    policy: FixingPolicy::default(),
                    forward: &f_c,
                    curve_clock: &act365,
                };
                let leg = TenorIborLegCashFlows::resolve(
                    swap.floating_leg(),
                    &notionals,
                    pay,
                    &m,
                    &d_c,
                    &act360,
                    mode,
                )
                .unwrap();
                leg.equivalent_pv(&d_c, &act360).unwrap()
            };

            let (rd0, rf0) = (0.024, 0.028);
            let h = 1e-4;
            let fd_drd = central_fd4_first(|rd| eval_f64(rd, rf0), rd0, h);
            let fd_drf = central_fd4_first(|rf| eval_f64(rd0, rf), rf0, h);
            let fd_d2rd = central_fd4_second(|rd| eval_f64(rd, rf0), rd0, 5e-4);

            // Dual<2>
            let d_c = Curve::new(origin, Dual::<2>::variable(rd0, 0), 0.0025);
            let f_c = Curve::new(origin, Dual::<2>::variable(rf0, 1), 0.0030);
            let m_d = IndexMarket {
                as_of: origin,
                history: &h3,
                policy: FixingPolicy::default(),
                forward: &f_c,
                curve_clock: &act365,
            };
            let pv_dual = TenorIborLegCashFlows::resolve(
                swap.floating_leg(),
                &notionals,
                pay,
                &m_d,
                &d_c,
                &act360,
                mode,
            )
            .unwrap()
            .equivalent_pv(&d_c, &act360)
            .unwrap();
            near(pv_dual.d[0], fd_drd, 1e-7);
            near(pv_dual.d[1], fd_drf, 1e-7);

            // Dual2 wrt rd
            let d2_c = Curve::new(origin, Dual2::<1>::variable(rd0, 0), 0.0025);
            let f2_c = Curve::new(origin, Dual2::from_value(rf0), 0.0030);
            let m_d2 = IndexMarket {
                as_of: origin,
                history: &h3,
                policy: FixingPolicy::default(),
                forward: &f2_c,
                curve_clock: &act365,
            };
            let pv_d2 = TenorIborLegCashFlows::resolve(
                swap.floating_leg(),
                &notionals,
                pay,
                &m_d2,
                &d2_c,
                &act360,
                mode,
            )
            .unwrap()
            .equivalent_pv(&d2_c, &act360)
            .unwrap();
            near(pv_d2.d1[0], fd_drd, 1e-7);
            near(pv_d2.d2[0][0], fd_d2rd, 1e-4);

            // TapeVar reverse-mode AAD + rollback_on_err on mismatched payment lag
            let guard = TapeScope::guard();
            let rd_tv = TapeScope::with_active(|t| t.input(rd0));
            let rf_tv = TapeScope::with_active(|t| t.input(rf0));
            let tv_dc = Curve::new(origin, rd_tv, 0.0025);
            let tv_fc = Curve::new(origin, rf_tv, 0.0030);
            let m_tv = IndexMarket {
                as_of: origin,
                history: &h3,
                policy: FixingPolicy::default(),
                forward: &tv_fc,
                curve_clock: &act365,
            };
            let pv_tv = TenorIborLegCashFlows::resolve(
                swap.floating_leg(),
                &notionals,
                pay,
                &m_tv,
                &tv_dc,
                &act360,
                mode,
            )
            .unwrap()
            .equivalent_pv(&tv_dc, &act360)
            .unwrap();
            let adj_lag = TapeScope::gradient_from(pv_tv);
            near(pv_tv.val(), pv_dual.val, 1e-12);
            near(adj_lag.gradient(rd_tv), pv_dual.d[0], 1e-10);
            near(adj_lag.gradient(rf_tv), pv_dual.d[1], 1e-10);

            let before = TapeScope::with_active(|t| t.len());
            let wrong_pay = SwapPayment {
                calendar: &cal,
                convention: BusinessDayConvention::ModifiedFollowing,
                lag_business_days: lag + 1,
            };
            assert!(matches!(
                TenorIborLegCashFlows::resolve(
                    swap.floating_leg(),
                    &notionals,
                    wrong_pay,
                    &m_tv,
                    &tv_dc,
                    &act360,
                    mode,
                ),
                Err(TenorVolError::UnsupportedPaymentLag)
            ));
            assert_eq!(TapeScope::with_active(|t| t.len()), before);

            let mut tape: ArenaTape = guard.stop().unwrap();
            tape.clear();
        }
    }

    // Full 3-swap TenorSwaptionTransport::with_payment_lag(5) Dual + TapeVar AD vs 4th-order FD
    // plus TapeScope::rollback_on_err on mismatched payment lag.
    let tr_lag5 = TenorSwaptionTransport::new(
        ib3.clone(),
        ib6.clone(),
        Period::Months(12),
        Period::Months(6),
        bond_dc.clone(),
        act360.clone(),
        origin,
        act365.clone(),
    )
    .unwrap()
    .with_payment_lag(5);
    let eval_sec_lag5 = |rd: f64, rf6: f64| {
        let d_c = Curve::new(origin, rd, 0.0025);
        let f3_c = Curve::new(origin, 0.028, 0.0030);
        let f6_c = Curve::new(origin, rf6, 0.0032);
        let m3_l = IndexMarket {
            as_of: origin,
            history: &h3,
            policy: FixingPolicy::default(),
            forward: &f3_c,
            curve_clock: &act365,
        };
        let m6_l = IndexMarket {
            as_of: origin,
            history: &h6,
            policy: FixingPolicy::default(),
            forward: &f6_c,
            curve_clock: &act365,
        };
        tr_lag5
            .section_for_dates(ex, start, end, &m3_l, &m6_l, &d_c, &act360)
            .unwrap()
    };
    let (rd0, rf6_0) = (0.024, 0.031);
    let sec_dual = {
        let d_c = Curve::new(origin, Dual::<2>::variable(rd0, 0), 0.0025);
        let f3_c = Curve::new(origin, Dual::<2>::from_value(0.028), 0.0030);
        let f6_c = Curve::new(origin, Dual::<2>::variable(rf6_0, 1), 0.0032);
        let m3_l = IndexMarket {
            as_of: origin,
            history: &h3,
            policy: FixingPolicy::default(),
            forward: &f3_c,
            curve_clock: &act365,
        };
        let m6_l = IndexMarket {
            as_of: origin,
            history: &h6,
            policy: FixingPolicy::default(),
            forward: &f6_c,
            curve_clock: &act365,
        };
        tr_lag5
            .section_for_dates(ex, start, end, &m3_l, &m6_l, &d_c, &act360)
            .unwrap()
    };
    let h = 1e-4;
    near(
        sec_dual.swap_rate_final.d[0],
        central_fd4_first(|rd| eval_sec_lag5(rd, rf6_0).swap_rate_final, rd0, h),
        1e-9,
    );
    near(
        sec_dual.swap_rate_final.d[1],
        central_fd4_first(|rf| eval_sec_lag5(rd0, rf).swap_rate_final, rf6_0, h),
        1e-9,
    );
    near(
        sec_dual.slope.d[0],
        central_fd4_first(|rd| eval_sec_lag5(rd, rf6_0).slope, rd0, h),
        1e-9,
    );
    near(
        sec_dual.slope.d[1],
        central_fd4_first(|rf| eval_sec_lag5(rd0, rf).slope, rf6_0, h),
        1e-9,
    );

    let guard = TapeScope::guard();
    let rd_tv = TapeScope::with_active(|t| t.input(rd0));
    let rf6_tv = TapeScope::with_active(|t| t.input(rf6_0));
    let d_tv = Curve::new(origin, rd_tv, 0.0025);
    let f3_tv = Curve::new(origin, TapeVar::from_f64(0.028), 0.0030);
    let f6_tv = Curve::new(origin, rf6_tv, 0.0032);
    let m3_tv = IndexMarket {
        as_of: origin,
        history: &h3,
        policy: FixingPolicy::default(),
        forward: &f3_tv,
        curve_clock: &act365,
    };
    let m6_tv = IndexMarket {
        as_of: origin,
        history: &h6,
        policy: FixingPolicy::default(),
        forward: &f6_tv,
        curve_clock: &act365,
    };
    let sec_tv = tr_lag5
        .section_for_dates(ex, start, end, &m3_tv, &m6_tv, &d_tv, &act360)
        .unwrap();
    let adj_sf = TapeScope::gradient_from(sec_tv.swap_rate_final);
    near(
        sec_tv.swap_rate_final.val(),
        sec_dual.swap_rate_final.val,
        1e-14,
    );
    near(adj_sf.gradient(rd_tv), sec_dual.swap_rate_final.d[0], 1e-11);
    near(
        adj_sf.gradient(rf6_tv),
        sec_dual.swap_rate_final.d[1],
        1e-11,
    );
    let mut tape: ArenaTape = guard.stop().unwrap();
    tape.clear();
}

#[test]
fn tenor_ibor_leg_accepts_holiday_straddling_unadjusted_stub_with_payment_lag() {
    let origin = ymd(2024, 6, 14);
    let cal = Arc::new(BitsetCalendar::target());
    let ib3 = target_ibor(3, &cal);
    let h3 = IndexFixings::empty(&ib3);
    let act360 = DayCounter::Act360;

    let start = ymd(2025, 4, 3);
    let end = ymd(2026, 4, 6);
    let fixed_sched = ScheduleBuilder::new(start, end, Period::Months(12), cal.clone())
        .convention(BusinessDayConvention::Unadjusted)
        .termination_convention(BusinessDayConvention::Unadjusted)
        .rule(DateGenerationRule::Forward)
        .end_of_month(false)
        .try_build()
        .unwrap();
    let float_sched = ScheduleBuilder::new(start, end, Period::Months(3), cal.clone())
        .convention(BusinessDayConvention::Unadjusted)
        .termination_convention(BusinessDayConvention::Unadjusted)
        .rule(DateGenerationRule::Forward)
        .end_of_month(false)
        .try_build()
        .unwrap();

    let (rd0, rf0) = (0.025, 0.030);
    let disc = FlatForwardCurve::new(origin, rd0);
    let fwd = FlatForwardCurve::new(origin, rf0);
    let mkt = IndexMarket {
        as_of: origin,
        history: &h3,
        policy: FixingPolicy::default(),
        forward: &fwd,
        curve_clock: &act360,
    };

    for (lag, pay_conv) in [
        (0_u32, BusinessDayConvention::Unadjusted),
        (2_u32, BusinessDayConvention::ModifiedFollowing),
    ] {
        let pay = SwapPayment {
            calendar: &cal,
            convention: pay_conv,
            lag_business_days: lag,
        };
        let swap = DatedIborSwap::from_schedules(
            &fixed_sched,
            &float_sched,
            DatedIborSwapTerms {
                side: SwapType::Payer,
                notional: 1_000_000.0,
                index: ib3.clone(),
                fixed_tenor: Period::Months(12),
                float_tenor: Period::Months(3),
                fixed_clock: act360.clone(),
                float_clock: act360.clone(),
                fixed_payment: pay,
                float_payment: pay,
                coupon_convention: IborCouponConvention::default(),
            },
        )
        .unwrap();

        let last_coupon = swap.floating_leg().last().unwrap();
        assert_eq!(last_coupon.accrual_start(), ymd(2026, 4, 3));
        assert_eq!(last_coupon.accrual_end(), ymd(2026, 4, 6));
        if lag == 2 {
            // Good Friday 2026-04-03 -> Easter Monday 2026-04-06 has zero TARGET business days,
            // so pay(a_i) == pay(b_i) must be accepted cleanly.
            assert_eq!(
                pay.pay(last_coupon.accrual_start()).unwrap(),
                pay.pay(last_coupon.accrual_end()).unwrap()
            );
        }

        let val = swap
            .price(
                &mkt,
                &disc,
                &act360,
                SwapValuationDates::at(origin),
                0.0,
                1.0,
                0.0,
            )
            .unwrap();

        for mode in [
            TenorBasisSpreadMode::Continuous,
            TenorBasisSpreadMode::SimpleAdditive,
        ] {
            let cfs = TenorSwapCashFlows::from_swap(&swap, pay, &mkt, &disc, &act360, mode)
                .expect("holiday-straddling unadjusted stub must resolve cleanly");
            let eq_pv = cfs.ibor.equivalent_pv(&disc, &act360).unwrap();
            near(eq_pv, val.floating_leg_npv, 1e-9);

            if lag == 2 {
                let eval_f64 = |rd: f64, rf: f64| -> f64 {
                    let d_c = FlatForwardCurve::new(origin, rd);
                    let f_c = FlatForwardCurve::new(origin, rf);
                    let m_c = IndexMarket {
                        as_of: origin,
                        history: &h3,
                        policy: FixingPolicy::default(),
                        forward: &f_c,
                        curve_clock: &act360,
                    };
                    TenorSwapCashFlows::from_swap(&swap, pay, &m_c, &d_c, &act360, mode)
                        .unwrap()
                        .ibor
                        .equivalent_pv(&d_c, &act360)
                        .unwrap()
                };
                let d_dual = FlatForwardCurve::new(origin, Dual::<2>::variable(rd0, 0));
                let f_dual = FlatForwardCurve::new(origin, Dual::<2>::variable(rf0, 1));
                let m_dual = IndexMarket {
                    as_of: origin,
                    history: &h3,
                    policy: FixingPolicy::default(),
                    forward: &f_dual,
                    curve_clock: &act360,
                };
                let pv_dual =
                    TenorSwapCashFlows::from_swap(&swap, pay, &m_dual, &d_dual, &act360, mode)
                        .unwrap()
                        .ibor
                        .equivalent_pv(&d_dual, &act360)
                        .unwrap();
                let h = 1e-4;
                near(
                    pv_dual.d[0],
                    central_fd4_first(|rd| eval_f64(rd, rf0), rd0, h),
                    1e-4,
                );
                near(
                    pv_dual.d[1],
                    central_fd4_first(|rf| eval_f64(rd0, rf), rf0, h),
                    1e-4,
                );

                // Reverse-mode TapeVar AAD parity on the zero-business-day stub.
                let guard = TapeScope::guard();
                let rd_tv = TapeScope::with_active(|t| t.input(rd0));
                let rf_tv = TapeScope::with_active(|t| t.input(rf0));
                let d_tv = FlatForwardCurve::new(origin, rd_tv);
                let f_tv = FlatForwardCurve::new(origin, rf_tv);
                let m_tv = IndexMarket {
                    as_of: origin,
                    history: &h3,
                    policy: FixingPolicy::default(),
                    forward: &f_tv,
                    curve_clock: &act360,
                };
                let pv_tv = TenorSwapCashFlows::from_swap(&swap, pay, &m_tv, &d_tv, &act360, mode)
                    .unwrap()
                    .ibor
                    .equivalent_pv(&d_tv, &act360)
                    .unwrap();
                let adj = TapeScope::gradient_from(pv_tv);
                near(pv_tv.val(), pv_dual.val, 1e-9);
                near(adj.gradient(rd_tv), pv_dual.d[0], 1e-7);
                near(adj.gradient(rf_tv), pv_dual.d[1], 1e-7);
                let mut tape: ArenaTape = guard.stop().unwrap();
                tape.clear();
            }
        }
    }
}

#[test]
fn tenor_swaption_transport_rejects_mismatched_fixed_vs_floating_payment_lag() {
    let origin = ymd(2024, 6, 14);
    let cal = Arc::new(BitsetCalendar::target());
    let ib3 = target_ibor(3, &cal);
    let ib6 = target_ibor(6, &cal);
    let h3 = IndexFixings::empty(&ib3);
    let h6 = IndexFixings::empty(&ib6);
    let act360 = DayCounter::Act360;
    let act365 = DayCounter::Act365Fixed;

    let start = ymd(2025, 6, 16);
    let end = ymd(2028, 6, 16);
    let ex = ymd(2025, 6, 12);

    let disc = FlatForwardCurve::new(origin, 0.025_f64);
    let fwd3 = FlatForwardCurve::new(origin, 0.030_f64);
    let fwd6 = FlatForwardCurve::new(origin, 0.033_f64);
    let m3 = IndexMarket {
        as_of: origin,
        history: &h3,
        policy: FixingPolicy::default(),
        forward: &fwd3,
        curve_clock: &act365,
    };
    let m6 = IndexMarket {
        as_of: origin,
        history: &h6,
        policy: FixingPolicy::default(),
        forward: &fwd6,
        curve_clock: &act365,
    };

    let mk_swap = |fixed_lag: u32, float_lag: u32| {
        let pay_fixed = SwapPayment {
            calendar: &cal,
            convention: BusinessDayConvention::ModifiedFollowing,
            lag_business_days: fixed_lag,
        };
        let pay_float = SwapPayment {
            calendar: &cal,
            convention: BusinessDayConvention::ModifiedFollowing,
            lag_business_days: float_lag,
        };
        DatedIborSwap::from_schedules(
            &backward_schedule(start, end, 6, &cal),
            &backward_schedule(start, end, 6, &cal),
            DatedIborSwapTerms {
                side: SwapType::Payer,
                notional: 10_000.0,
                index: ib6.clone(),
                fixed_tenor: Period::Months(6),
                float_tenor: Period::Months(6),
                fixed_clock: act360.clone(),
                float_clock: act360.clone(),
                fixed_payment: pay_fixed,
                float_payment: pay_float,
                coupon_convention: IborCouponConvention::default(),
            },
        )
        .unwrap()
    };

    let base_transport = TenorSwaptionTransport::new(
        ib3.clone(),
        ib6.clone(),
        Period::Months(12),
        Period::Months(6),
        act360.clone(),
        act360.clone(),
        origin,
        act365.clone(),
    )
    .unwrap();

    // Case 1: fixed lag 0 vs floating lag 5 passed to transport with lag 5 -> rejected.
    // Case 2: fixed lag 5 vs floating lag 0 passed to transport with lag 0 -> rejected.
    for (fixed_lag, float_lag, transport_lag) in [(0_u32, 5_u32, 5_u32), (5, 0, 0)] {
        let mismatched_swap = mk_swap(fixed_lag, float_lag);
        let transport = base_transport.clone().with_payment_lag(transport_lag);
        assert!(matches!(
            transport.section_for_swap(ex, &mismatched_swap, &m3, &m6, &disc, &act360),
            Err(TenorVolError::UnsupportedPaymentLag)
        ));

        let swaption = DatedEuropeanSwaption::new(
            mismatched_swap.clone(),
            ex,
            0.032,
            0.0,
            DatedSwaptionSettlement::Physical,
        )
        .unwrap();
        assert!(matches!(
            transport.price_swaption(
                &swaption,
                &mismatched_swap,
                &m3,
                &m6,
                &disc,
                &act360,
                false,
                |_| Ok(SwaptionVolQuote {
                    model: OptionletModel::Normal,
                    volatility: 0.008,
                })
            ),
            Err(TenorVolError::UnsupportedPaymentLag)
        ));
    }

    // Matching fixed & floating lag = 5 succeeds and preserves exact ATM strike invariance.
    let matched_swap = mk_swap(5, 5);
    let transport_lag5 = base_transport.with_payment_lag(5);
    let sec = transport_lag5
        .section_for_swap(ex, &matched_swap, &m3, &m6, &disc, &act360)
        .unwrap();
    let actual_fair = matched_swap
        .price(
            &m6,
            &disc,
            &act360,
            SwapValuationDates::at(origin),
            0.0,
            1.0,
            0.0,
        )
        .unwrap()
        .fair_fixed_rate
        .unwrap();
    near(sec.swap_rate_final, actual_fair, 1e-14);
    near(
        sec.base_strike(actual_fair, TenorSwaptionStrikeMode::Exact)
            .unwrap(),
        sec.swap_rate_base,
        1e-14,
    );

    // TapeScope::rollback_on_err leaves zero leaked ops when rejecting mismatched fixed payment lag.
    let guard = TapeScope::guard();
    let rd_tv = TapeScope::with_active(|t| t.input(0.025));
    let rf3_tv = TapeScope::with_active(|t| t.input(0.030));
    let rf6_tv = TapeScope::with_active(|t| t.input(0.033));
    let d_tv = FlatForwardCurve::new(origin, rd_tv);
    let f3_tv = FlatForwardCurve::new(origin, rf3_tv);
    let f6_tv = FlatForwardCurve::new(origin, rf6_tv);
    let m3_tv = IndexMarket {
        as_of: origin,
        history: &h3,
        policy: FixingPolicy::default(),
        forward: &f3_tv,
        curve_clock: &act365,
    };
    let m6_tv = IndexMarket {
        as_of: origin,
        history: &h6,
        policy: FixingPolicy::default(),
        forward: &f6_tv,
        curve_clock: &act365,
    };
    let mismatched_swap = mk_swap(0, 5);
    let before = TapeScope::with_active(|t| t.len());
    assert!(matches!(
        transport_lag5.section_for_swap(ex, &mismatched_swap, &m3_tv, &m6_tv, &d_tv, &act360),
        Err(TenorVolError::UnsupportedPaymentLag)
    ));
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
    let mut tape: ArenaTape = guard.stop().unwrap();
    tape.clear();
}
