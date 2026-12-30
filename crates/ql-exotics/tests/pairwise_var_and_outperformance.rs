#[macro_use]
mod common;

use common::assert_close;
use ql_ad::{ArenaTape, Dual, Dual2, Real, TapeScope, TapeVar};
use ql_exotics::{
    AnalyticOutperformanceOptionEngine, AnalyticPairwiseVarianceSwapEngine,
    DatedOutperformanceOption, DatedPairwiseVarianceSwap, DispersionIndexInput,
    DispersionPayoffKind, DispersionSwapSpec, OptionType, OutperformanceCorrelations,
    OutperformanceDatedMarket, OutperformanceFxAdjustment, OutperformanceScalarMarket,
    OutperformanceVolInput, PairwiseBasketReturnConvention, PairwiseForwardVolSource,
    PairwisePosition, PairwiseVarOutperformanceError, PairwiseVarianceSwapMarket,
    VarianceSwapStrikeQuote, price_dispersion_swap,
};
use ql_instruments::EquityVarianceCurve;
use ql_models::ql_curves::YieldTermStructure;
use ql_time::{Date, DayCounter};
use ql_vol::{PiecewiseBlackVarianceSurface, PiecewiseSurfaceConfig, SliceSmileInterpolation};

#[derive(Clone, Copy, Debug)]
struct FlatYield<T = f64> {
    origin: Date,
    rate: T,
}

impl<T> FlatYield<T> {
    fn new(origin: Date, rate: T) -> Self {
        Self { origin, rate }
    }
}

impl<T: Real> YieldTermStructure<T> for FlatYield<T> {
    fn reference_date(&self) -> Date {
        self.origin
    }
    fn discount_factor(&self, t: f64) -> T {
        (-self.rate * t).exp()
    }
    fn zero_rate(&self, _t: f64) -> T {
        self.rate
    }
    fn instantaneous_forward(&self, _t: f64) -> T {
        self.rate
    }
}

fn d(y: i32, m: u8, day: u8) -> Date {
    Date::from_ymd(y, m, day).expect("valid date")
}

fn make_daily_schedule(start: Date, pairs: usize, lag_days: i32) -> (Vec<Date>, Vec<Date>) {
    let mut vs = Vec::with_capacity(pairs);
    let mut lvs = Vec::with_capacity(pairs);
    for i in 0..pairs {
        let vd = start.add_days(i as i32);
        vs.push(vd);
        lvs.push(vd.add_days(lag_days));
    }
    (vs, lvs)
}

// =============================================================================
// 1. Pairwise Variance Swap: rho = 1 / 0 / -1 bounds, seasoning, smile, limits
// =============================================================================

#[test]
fn pairwise_correlation_and_accruals_do_not_depend_on_reporting_units() {
    let start = d(2025, 1, 2);
    let end = start.add_days(1);
    let dc = DayCounter::Act365Fixed;
    let curve = FlatYield::new(start, 0.);
    let swap = DatedPairwiseVarianceSwap::new(
        PairwisePosition::Long,
        0.2,
        0.2,
        0.2,
        1.,
        1.,
        1.,
        vec![start],
        vec![end],
        end,
    )
    .unwrap();
    let market = PairwiseVarianceSwapMarket {
        forward_vol_1: PairwiseForwardVolSource::ConstantVol(0.22),
        forward_vol_2: PairwiseForwardVolSource::ConstantVol(0.31),
        basket_forward_vol: None,
        correlation: 0.4,
        fixings_1: &[],
        fixings_2: &[],
        spot_1: None,
        spot_2: None,
    };
    for w in [1., 1e-12, 1e-16, 1e-20] {
        let trade = swap.clone().with_weights(w, 1.).unwrap();
        let v = trade.price_details(start, &curve, &dc, &market).unwrap();
        assert_close(
            v.implied_pairwise_correlation,
            0.4,
            1e-14,
            "quoted correlation",
        );
    }
    let mut trade = swap.with_weights(1., 1.).unwrap();
    trade.basket_convention = PairwiseBasketReturnConvention::WeightedPriceLogReturn;
    for unit in [1., 1e308] {
        let hist = [(start, 1.1 * unit), (end, 1.2 * unit)];
        let m = PairwiseVarianceSwapMarket {
            fixings_1: &hist,
            fixings_2: &hist,
            ..market
        };
        let v = trade.price_details(end, &curve, &dc, &m).unwrap();
        let expected = 252. * (1.2_f64 / 1.1).ln().powi(2);
        assert_close(v.basket_variance, expected, 5e-14, "basket log return");
    }
}

#[test]
fn matrix_correlation_is_invariant_to_common_units_and_checks_small_variances() {
    for unit in [1., 1e-20, 1e-200] {
        let mut s = DispersionSwapSpec {
            position: PairwisePosition::Long,
            payoff_kind: DispersionPayoffKind::CorrelationSwap,
            weights: vec![unit, unit],
            constituent_vols: vec![0.2, 0.2],
            index_input: DispersionIndexInput::CorrelationMatrix(vec![1., 0.4, 0.4, 1.]),
            strike: 0.,
            notional: 1.,
            discount_factor: 1.,
        };
        let v = s.price_details().unwrap();
        assert_close(v.implied_correlation, 0.4, 1e-14, "vol weighted");
        assert_close(
            v.weighted_average_correlation.unwrap(),
            0.4,
            1e-14,
            "weight only",
        );
        if unit == 1e-20 {
            s.index_input = DispersionIndexInput::IndexVariance(1e-30);
            assert!(matches!(
                s.price_details(),
                Err(PairwiseVarOutperformanceError::NoArbitrageViolation(_))
            ));
        }
    }
}

#[test]
fn pairwise_variance_swap_correlation_bounds_and_implied_rho() {
    let as_of = d(2025, 1, 2);
    let (vs, lvs) = make_daily_schedule(as_of, 20, 1);
    let settle = lvs.last().unwrap().add_days(2);
    let dc = DayCounter::Act365Fixed;
    let r = 0.04;
    let disc = FlatYield::new(as_of, r);
    let df_expected = (-r * dc.year_fraction(as_of, settle, None, None)).exp();

    let (w1, w2) = (0.35, 0.65);
    let (s1, s2) = (0.22, 0.34);

    let swap = DatedPairwiseVarianceSwap::new(
        PairwisePosition::Long,
        0.20,
        0.30,
        0.25,
        -50_000.0,
        -50_000.0,
        100_000.0,
        vs.clone(),
        lvs.clone(),
        settle,
    )
    .unwrap()
    .with_weights(w1, w2)
    .unwrap();

    for &(rho, expected_bsk_var, label) in &[
        (1.0, (w1 * s1 + w2 * s2).powi(2), "rho = +1 upper bound"),
        (
            0.0,
            w1 * w1 * s1 * s1 + w2 * w2 * s2 * s2,
            "rho = 0 independent",
        ),
        (-1.0, (w1 * s1 - w2 * s2).powi(2), "rho = -1 lower bound"),
        (
            0.42,
            w1 * w1 * s1 * s1 + w2 * w2 * s2 * s2 + 2.0 * w1 * w2 * 0.42 * s1 * s2,
            "rho = 0.42 interior",
        ),
    ] {
        let mkt = PairwiseVarianceSwapMarket {
            forward_vol_1: PairwiseForwardVolSource::ConstantVol(s1),
            forward_vol_2: PairwiseForwardVolSource::ConstantVol(s2),
            basket_forward_vol: None,
            correlation: rho,
            fixings_1: &[],
            fixings_2: &[],
            spot_1: None,
            spot_2: None,
        };
        let res = swap.price_details(as_of, &disc, &dc, &mkt).unwrap();
        assert_close(res.variance_1, s1 * s1, 1e-15, label);
        assert_close(res.variance_2, s2 * s2, 1e-15, label);
        assert_close(res.basket_variance, expected_bsk_var, 1e-15, label);
        assert_close(
            res.fair_basket_strike,
            expected_bsk_var.sqrt(),
            1e-14,
            label,
        );
        assert_close(res.implied_pairwise_correlation, rho, 1e-14, label);
        assert_close(res.discount_factor, df_expected, 1e-15, label);

        let eq1 = (50.0 * -50_000.0 / 0.20) * (s1 * s1 - 0.20 * 0.20);
        let eq2 = (50.0 * -50_000.0 / 0.30) * (s2 * s2 - 0.30 * 0.30);
        let eqb = (50.0 * 100_000.0 / 0.25) * (expected_bsk_var - 0.25 * 0.25);
        assert_close(res.npv, df_expected * (eq1 + eq2 + eqb), 1e-9, label);
    }

    // Equal weighted vols at rho = -1 => basket variance is identically 0 (no negative roundoff).
    let cancel_swap = DatedPairwiseVarianceSwap::new(
        PairwisePosition::Short,
        0.25,
        0.25,
        0.25,
        0.0,
        0.0,
        10_000.0,
        vs,
        lvs,
        settle,
    )
    .unwrap();
    let cancel_mkt = PairwiseVarianceSwapMarket {
        forward_vol_1: PairwiseForwardVolSource::ConstantVol(0.25),
        forward_vol_2: PairwiseForwardVolSource::ConstantVol(0.25),
        basket_forward_vol: None,
        correlation: -1.0,
        fixings_1: &[],
        fixings_2: &[],
        spot_1: None,
        spot_2: None,
    };
    let cancel_res = cancel_swap
        .price_details(as_of, &disc, &dc, &cancel_mkt)
        .unwrap();
    assert_eq!(cancel_res.basket_variance, 0.0);
    assert_eq!(cancel_res.fair_basket_strike, 0.0);
    assert_close(
        cancel_res.implied_pairwise_correlation,
        -1.0,
        1e-14,
        "cancel rho=-1",
    );
    // Short basket variance at strike 0.25 with 0 realized variance => positive NPV.
    let expected_short = -df_expected * (50.0 * 10_000.0 / 0.25) * (0.0 - 0.25 * 0.25);
    assert_close(cancel_res.npv, expected_short, 1e-10, "short sign flip");
}

#[test]
fn pairwise_variance_swap_seasoned_blending_smile_strip_and_price_basket() {
    let start = d(2025, 1, 2);
    let (vs, lvs) = make_daily_schedule(start, 10, 1);
    let settle = lvs.last().unwrap().add_days(3);
    let dc = DayCounter::Act365Fixed;

    // Build constant-vol synthetic daily returns with exact annualized vol s1 = 0.20, s2 = 0.30
    // and exact realized correlation +1 (both positive/negative together) or -1 (opposite signs).
    let (s1, s2) = (0.20_f64, 0.30_f64);
    let step1 = s1 / 252.0_f64.sqrt();
    let step2 = s2 / 252.0_f64.sqrt();
    let mut fix1 = vec![(start, 100.0_f64)];
    let mut fix2 = vec![(start, 100.0_f64)];
    for (i, &lv) in lvs.iter().enumerate().take(10) {
        let sign = if i % 2 == 0 { 1.0 } else { -1.0 };
        let p1_next = fix1.last().unwrap().1 * (sign * step1).exp();
        let p2_next = fix2.last().unwrap().1 * (sign * step2).exp();
        fix1.push((lv, p1_next));
        fix2.push((lv, p2_next));
    }

    let swap = DatedPairwiseVarianceSwap::new(
        PairwisePosition::Long,
        0.20,
        0.30,
        0.25,
        10_000.0,
        10_000.0,
        20_000.0,
        vs.clone(),
        lvs.clone(),
        settle,
    )
    .unwrap();

    // Partially seasoned after 4 realized pairs (`as_of = lvs[3]`): realized vol == forward vol,
    // rho_realized == rho_fwd == 1.0 => total variance is invariant to seasoning fraction!
    let as_of_mid = lvs[3];
    let disc_mid = FlatYield::new(as_of_mid, 0.03);
    let mkt_mid = PairwiseVarianceSwapMarket {
        forward_vol_1: PairwiseForwardVolSource::ConstantVol(s1),
        forward_vol_2: PairwiseForwardVolSource::ConstantVol(s2),
        basket_forward_vol: None,
        correlation: 1.0,
        fixings_1: &fix1,
        fixings_2: &fix2,
        spot_1: None,
        spot_2: None,
    };
    let mid_res = swap
        .price_details(as_of_mid, &disc_mid, &dc, &mkt_mid)
        .unwrap();
    assert_eq!(mid_res.realized_observations, 4);
    assert_eq!(mid_res.total_observations, 10);
    assert_close(mid_res.accrued_variance_1, s1 * s1, 1e-13, "accrued var1");
    assert_close(mid_res.accrued_variance_2, s2 * s2, 1e-13, "accrued var2");
    assert_close(mid_res.variance_1, s1 * s1, 1e-13, "blended var1");
    assert_close(mid_res.variance_2, s2 * s2, 1e-13, "blended var2");
    assert_close(
        mid_res.basket_variance,
        (0.5 * s1 + 0.5 * s2).powi(2),
        1e-13,
        "blended bsk",
    );
    assert_close(
        mid_res.implied_pairwise_correlation,
        1.0,
        1e-13,
        "blended rho",
    );

    // Different forward vol blends linearly: 0.4 * accrued + 0.6 * future.
    let mkt_blend = PairwiseVarianceSwapMarket {
        forward_vol_1: PairwiseForwardVolSource::ConstantVol(0.40),
        forward_vol_2: PairwiseForwardVolSource::ConstantVol(0.50),
        basket_forward_vol: None,
        correlation: 0.25,
        fixings_1: &fix1,
        fixings_2: &fix2,
        spot_1: None,
        spot_2: None,
    };
    let blend_res = swap
        .price_details(as_of_mid, &disc_mid, &dc, &mkt_blend)
        .unwrap();
    assert_close(
        blend_res.variance_1,
        0.4 * 0.04 + 0.6 * 0.16,
        1e-13,
        "40/60 blend var1",
    );
    assert_close(
        blend_res.variance_2,
        0.4 * 0.09 + 0.6 * 0.25,
        1e-13,
        "40/60 blend var2",
    );
    let fut_bsk = 0.25 * 0.16 + 0.25 * 0.25 + 2.0 * 0.25 * 0.25 * 0.40 * 0.50;
    assert_close(
        blend_res.basket_variance,
        0.4 * 0.0625 + 0.6 * fut_bsk,
        1e-13,
        "40/60 blend basket",
    );
    assert!(blend_res.implied_pairwise_correlation.abs() <= 1.0 + 1e-12);

    // Fully seasoned (`as_of = lvs[9]`) and expired (`as_of > settle`):
    let as_of_end = lvs[9];
    let disc_end = FlatYield::new(as_of_end, 0.03);
    let end_res = swap
        .price_details(as_of_end, &disc_end, &dc, &mkt_blend)
        .unwrap();
    assert_eq!(end_res.realized_observations, 10);
    assert_close(
        end_res.future_variance_1,
        0.0,
        1e-15,
        "fully seasoned no future var",
    );
    assert_close(end_res.variance_1, s1 * s1, 1e-13, "fully seasoned var1");
    assert_close(end_res.basket_variance, 0.0625, 1e-13, "fully seasoned bsk");

    let expired = swap
        .price_details(
            settle.add_days(1),
            &FlatYield::new(settle.add_days(1), 0.03),
            &dc,
            &mkt_blend,
        )
        .unwrap();
    assert_eq!(expired.npv, 0.0);

    // ORE price-sum basket convention (`WeightedPriceLogReturn`):
    let mut ore_swap = swap.clone();
    ore_swap.basket_convention = PairwiseBasketReturnConvention::WeightedPriceLogReturn;
    let ore_res = ore_swap
        .price_details(as_of_end, &disc_end, &dc, &mkt_mid)
        .unwrap();
    let mut expected_bsk = 0.0;
    for i in 0..10 {
        let bp = 0.5 * fix1[i].1 + 0.5 * fix2[i].1;
        let lbp = 0.5 * fix1[i + 1].1 + 0.5 * fix2[i + 1].1;
        expected_bsk += (lbp / bp).ln().powi(2);
    }
    expected_bsk *= 252.0 / 10.0;
    assert_close(
        ore_res.basket_variance,
        expected_bsk,
        1e-13,
        "ORE price-sum basket",
    );

    // Carr-Madan smile strip forward variance + EquityVarianceCurve + PiecewiseBlackVarianceSurface:
    let as_of = d(2025, 1, 2);
    let disc0 = FlatYield::new(as_of, 0.03);
    let end_1y = d(2026, 1, 2);
    let swap_1y = DatedPairwiseVarianceSwap::new(
        PairwisePosition::Long,
        0.22,
        0.25,
        0.20,
        10_000.0,
        10_000.0,
        20_000.0,
        vec![as_of],
        vec![end_1y],
        end_1y,
    )
    .unwrap();
    let strikes: Vec<f64> = (0..=160).map(|i| 40.0 + 1.0 * i as f64).collect();
    let flat_quotes: Vec<VarianceSwapStrikeQuote<f64>> = strikes
        .iter()
        .map(|&k| VarianceSwapStrikeQuote {
            strike: k,
            implied_vol: 0.24,
        })
        .collect();
    let skewed_quotes: Vec<VarianceSwapStrikeQuote<f64>> = strikes
        .iter()
        .map(|&k| VarianceSwapStrikeQuote {
            strike: k,
            implied_vol: (0.24 - 0.18 * (k / 100.0).ln()).max(0.08),
        })
        .collect();
    let vc2 = EquityVarianceCurve::new(as_of, dc.clone(), vec![(end_1y, 0.28 * 0.28)]).unwrap();
    let surf2 = PiecewiseBlackVarianceSurface::from_tenor_slices(
        100.0,
        &[1.0],
        &[100.0],
        &[vec![80.0, 100.0, 120.0]],
        &[vec![0.28, 0.28, 0.28]],
        PiecewiseSurfaceConfig {
            smile_interpolation: SliceSmileInterpolation::SmoothLogMoneynessVariance,
            ..Default::default()
        },
    )
    .unwrap();

    let fwd_1y = 100.0 * (0.02_f64).exp();
    let mkt_flat_strip = PairwiseVarianceSwapMarket {
        forward_vol_1: PairwiseForwardVolSource::CarrMadanStrip {
            spot: 100.0,
            rate: 0.03,
            div_yield: 0.01,
            cut_strike: fwd_1y,
            quotes: &flat_quotes,
        },
        forward_vol_2: PairwiseForwardVolSource::VarianceCurve(&vc2),
        basket_forward_vol: None,
        correlation: 0.5,
        fixings_1: &[],
        fixings_2: &[],
        spot_1: None,
        spot_2: None,
    };
    let flat_strip_res = swap_1y
        .price_details(as_of, &disc0, &dc, &mkt_flat_strip)
        .unwrap();
    assert_close(
        flat_strip_res.variance_1,
        0.24 * 0.24,
        1e-4,
        "flat Carr-Madan strip ~ sigma^2",
    );
    assert_close(
        flat_strip_res.variance_2,
        0.28 * 0.28,
        1e-14,
        "VarianceCurve var2",
    );

    let mkt_skew_strip = PairwiseVarianceSwapMarket {
        forward_vol_1: PairwiseForwardVolSource::CarrMadanStrip {
            spot: 100.0,
            rate: 0.03,
            div_yield: 0.01,
            cut_strike: 100.0,
            quotes: &skewed_quotes,
        },
        forward_vol_2: PairwiseForwardVolSource::AtmVolSurface(&surf2),
        basket_forward_vol: None,
        correlation: 0.5,
        fixings_1: &[],
        fixings_2: &[],
        spot_1: None,
        spot_2: None,
    };
    let skew_res = swap_1y
        .price_details(as_of, &disc0, &dc, &mkt_skew_strip)
        .unwrap();
    assert!(
        skew_res.variance_1 > 0.24 * 0.24 + 1e-3,
        "equity skew strip variance {} should exceed ATM vol^2",
        skew_res.variance_1
    );
    assert_close(
        skew_res.variance_2,
        0.28 * 0.28,
        1e-13,
        "AtmVolSurface var2",
    );

    // Independent basket forward vol exceeding correlation = +1 bound triggers NoArbitrageViolation:
    let bad_bsk_mkt = PairwiseVarianceSwapMarket {
        forward_vol_1: PairwiseForwardVolSource::ConstantVol(0.20),
        forward_vol_2: PairwiseForwardVolSource::ConstantVol(0.20),
        basket_forward_vol: Some(PairwiseForwardVolSource::ConstantVol(0.25)),
        correlation: 0.5,
        fixings_1: &[],
        fixings_2: &[],
        spot_1: None,
        spot_2: None,
    };
    assert!(matches!(
        swap_1y.price_details(as_of, &disc0, &dc, &bad_bsk_mkt),
        Err(PairwiseVarOutperformanceError::NoArbitrageViolation(_))
    ));

    // Accrual lag > 1 (5-day returns) and live spot fallback when `lvd == as_of`:
    let (vs_lag, lvs_lag) = make_daily_schedule(start, 4, 5);
    let mut lag_swap = DatedPairwiseVarianceSwap::new(
        PairwisePosition::Long,
        0.20,
        0.25,
        0.22,
        10_000.0,
        10_000.0,
        20_000.0,
        vs_lag.clone(),
        lvs_lag.clone(),
        *lvs_lag.last().unwrap(),
    )
    .unwrap();
    lag_swap.accrual_lag = 5;
    let r1_lag = 0.20 * (5.0 / 252.0_f64).sqrt();
    let r2_lag = 0.25 * (5.0 / 252.0_f64).sqrt();
    let fix1_lag = [(vs_lag[0], 100.0)];
    let fix2_lag = [(vs_lag[0], 200.0)];
    let mkt_lag = PairwiseVarianceSwapMarket {
        forward_vol_1: PairwiseForwardVolSource::ConstantVol(0.20),
        forward_vol_2: PairwiseForwardVolSource::ConstantVol(0.25),
        basket_forward_vol: None,
        correlation: 1.0,
        fixings_1: &fix1_lag,
        fixings_2: &fix2_lag,
        spot_1: Some(100.0 * r1_lag.exp()),
        spot_2: Some(200.0 * r2_lag.exp()),
    };
    let lag_res = lag_swap
        .price_details(lvs_lag[0], &FlatYield::new(lvs_lag[0], 0.02), &dc, &mkt_lag)
        .unwrap();
    assert_eq!(lag_res.realized_observations, 1);
    assert_close(
        lag_res.accrued_variance_1,
        0.20 * 0.20,
        1e-13,
        "lag=5 accrued var1",
    );
    assert_close(
        lag_res.accrued_variance_2,
        0.25 * 0.25,
        1e-13,
        "lag=5 accrued var2",
    );
    assert_close(lag_res.variance_1, 0.20 * 0.20, 1e-13, "lag=5 total var1");
}

#[test]
fn pairwise_variance_swap_cap_floor_and_payoff_limit() {
    let as_of = d(2025, 1, 2);
    let (vs, lvs) = make_daily_schedule(as_of, 5, 1);
    let settle = lvs.last().unwrap().add_days(2);
    let dc = DayCounter::Act365Fixed;
    let disc = FlatYield::new(as_of, 0.0);

    // Realized vols are far above strikes => cap multiplier 1.5 caps variance at (1.5 * K)^2.
    let swap_capped = DatedPairwiseVarianceSwap::new(
        PairwisePosition::Long,
        0.20,
        0.20,
        0.20,
        10_000.0,
        10_000.0,
        10_000.0,
        vs.clone(),
        lvs.clone(),
        settle,
    )
    .unwrap()
    .with_cap_floor(Some(1.5), Some(0.5))
    .unwrap();

    let high_mkt = PairwiseVarianceSwapMarket {
        forward_vol_1: PairwiseForwardVolSource::ConstantVol(0.60),
        forward_vol_2: PairwiseForwardVolSource::ConstantVol(0.60),
        basket_forward_vol: None,
        correlation: 1.0,
        fixings_1: &[],
        fixings_2: &[],
        spot_1: None,
        spot_2: None,
    };
    let cap_res = swap_capped
        .price_details(as_of, &disc, &dc, &high_mkt)
        .unwrap();
    let cap_var = (1.5 * 0.20_f64).powi(2);
    assert_close(cap_res.final_variance_1, cap_var, 1e-15, "capped var1");
    assert_close(cap_res.final_variance_2, cap_var, 1e-15, "capped var2");
    assert_close(
        cap_res.final_basket_variance,
        cap_var,
        1e-15,
        "capped bsk var",
    );

    // Low vols => floor multiplier 0.5 floors variance at (0.5 * K)^2.
    let low_mkt = PairwiseVarianceSwapMarket {
        forward_vol_1: PairwiseForwardVolSource::ConstantVol(0.05),
        forward_vol_2: PairwiseForwardVolSource::ConstantVol(0.05),
        basket_forward_vol: None,
        correlation: 1.0,
        fixings_1: &[],
        fixings_2: &[],
        spot_1: None,
        spot_2: None,
    };
    let floor_res = swap_capped
        .price_details(as_of, &disc, &dc, &low_mkt)
        .unwrap();
    let floor_var = (0.5 * 0.20_f64).powi(2);
    assert_close(floor_res.final_variance_1, floor_var, 1e-15, "floored var1");
    assert_close(
        floor_res.final_basket_variance,
        floor_var,
        1e-15,
        "floored bsk var",
    );

    // Payoff limit clamps net equity amount symmetrically to +-L * (|N1| + |N2|).
    let swap_limited = swap_capped.with_payoff_limit(Some(2.0)).unwrap();
    let lim_hi = swap_limited
        .price_details(as_of, &disc, &dc, &high_mkt)
        .unwrap();
    let lim_lo = swap_limited
        .price_details(as_of, &disc, &dc, &low_mkt)
        .unwrap();
    let expected_cap = 2.0 * (10_000.0 + 10_000.0);
    assert!(lim_hi.pairwise_equity_amount > expected_cap);
    assert_close(
        lim_hi.final_equity_amount,
        expected_cap,
        1e-12,
        "upper payoff limit",
    );
    assert_close(lim_hi.npv, expected_cap, 1e-12, "upper payoff limit npv");
    assert!(lim_lo.pairwise_equity_amount < -expected_cap);
    assert_close(
        lim_lo.final_equity_amount,
        -expected_cap,
        1e-12,
        "lower payoff limit",
    );

    // Missing historical fixing returns `MissingFixing(date)`:
    let err = AnalyticPairwiseVarianceSwapEngine::price(
        &swap_limited,
        lvs[0],
        &FlatYield::new(lvs[0], 0.0),
        &dc,
        &high_mkt,
    );
    assert!(matches!(err, Err(PairwiseVarOutperformanceError::MissingFixing(dt)) if dt == vs[0]));
}

// =============================================================================
// 2. General N-Constituent DispersionSwapSpec & PSD Checks
// =============================================================================

#[test]
fn dispersion_swap_n_constituents_and_psd_no_arbitrage() {
    let weights = vec![0.15, 0.20, 0.25, 0.10, 0.30];
    let vols = vec![0.22, 0.28, 0.19, 0.35, 0.24];
    let rho = 0.40;
    let n = weights.len();

    let mut corr_mat = vec![rho; n * n];
    for i in 0..n {
        corr_mat[i * n + i] = 1.0;
    }

    let spec_equi = DispersionSwapSpec {
        position: PairwisePosition::Long,
        payoff_kind: DispersionPayoffKind::VarianceDispersion,
        weights: weights.clone(),
        constituent_vols: vols.clone(),
        index_input: DispersionIndexInput::Equicorrelation(rho),
        strike: -0.02,
        notional: 1_000_000.0,
        discount_factor: 0.96,
    };
    let val_equi = spec_equi.price_details().unwrap();

    let spec_mat = DispersionSwapSpec {
        index_input: DispersionIndexInput::CorrelationMatrix(corr_mat),
        ..spec_equi.clone()
    };
    let val_mat = spec_mat.price_details().unwrap();

    let spec_var = DispersionSwapSpec {
        index_input: DispersionIndexInput::IndexVariance(val_equi.index_variance),
        ..spec_equi.clone()
    };
    let val_var = spec_var.price_details().unwrap();

    assert_close(
        val_mat.index_variance,
        val_equi.index_variance,
        1e-15,
        "mat vs equi idx var",
    );
    assert_close(val_mat.npv, val_equi.npv, 1e-10, "mat vs equi npv");
    assert_close(val_var.implied_correlation, rho, 1e-14, "var implied rho");
    assert_close(
        val_mat.weighted_average_correlation.unwrap(),
        rho,
        1e-14,
        "weighted avg rho",
    );
    assert_close(
        val_equi.variance_dispersion,
        val_equi.index_variance - val_equi.weighted_constituent_variance,
        1e-15,
        "index_var - sum_i w_i var_i",
    );

    // Correlation swap at fair strike has zero NPV:
    let corr_swap = DispersionSwapSpec {
        payoff_kind: DispersionPayoffKind::CorrelationSwap,
        strike: val_equi.implied_correlation,
        ..spec_equi.clone()
    };
    assert_close(
        corr_swap.price().unwrap(),
        0.0,
        1e-14,
        "par correlation swap",
    );

    // Exact PSD boundary for N=5 equicorrelation is rho = -1/(N-1) = -0.25:
    let boundary_ok = DispersionSwapSpec {
        index_input: DispersionIndexInput::Equicorrelation(-0.25),
        ..spec_equi.clone()
    }
    .price_details()
    .unwrap();
    assert_close(
        boundary_ok.min_psd_eigenvalue,
        0.0,
        1e-14,
        "exact PSD boundary",
    );

    // Below -1/(N-1) is rejected:
    let bad_equi = DispersionSwapSpec {
        index_input: DispersionIndexInput::Equicorrelation(-0.26),
        ..spec_equi.clone()
    };
    assert!(matches!(
        price_dispersion_swap(&bad_equi),
        Err(PairwiseVarOutperformanceError::NoArbitrageViolation(_))
    ));

    // Non-PSD 3x3 correlation matrix (rho12=0.9, rho13=0.9, rho23=-0.9) rejected:
    let bad_3x3 = DispersionSwapSpec {
        position: PairwisePosition::Long,
        payoff_kind: DispersionPayoffKind::CorrelationSwap,
        weights: vec![1.0 / 3.0; 3],
        constituent_vols: vec![0.20, 0.25, 0.30],
        index_input: DispersionIndexInput::CorrelationMatrix(vec![
            1.0, 0.9, 0.9, //
            0.9, 1.0, -0.9, //
            0.9, -0.9, 1.0,
        ]),
        strike: 0.0,
        notional: 10_000.0,
        discount_factor: 1.0,
    };
    assert!(matches!(
        price_dispersion_swap(&bad_3x3),
        Err(PairwiseVarOutperformanceError::NoArbitrageViolation(_))
    ));

    // Index variance exceeding Cauchy-Schwarz upper bound rejected:
    let sum_u: f64 = weights.iter().zip(&vols).map(|(w, s)| w * s).sum();
    let bad_var = DispersionSwapSpec {
        index_input: DispersionIndexInput::IndexVariance(sum_u * sum_u + 1e-4),
        ..spec_equi
    };
    assert!(matches!(
        price_dispersion_swap(&bad_var),
        Err(PairwiseVarOutperformanceError::NoArbitrageViolation(_))
    ));
}

// =============================================================================
// 3. Outperformance Option: Margrabe vs GL/GH, Put-Call Parity, KI + KO == Vanilla
// =============================================================================

#[test]
fn deterministic_outperformance_distinguishes_contact_from_a_nearby_live_mark() {
    let c = Dual::<1>::from_value;
    let option =
        DatedOutperformanceOption::new(OptionType::Call, c(0.), c(1.), c(1.), c(1.), d(2027, 1, 2))
            .unwrap();
    let mut m = OutperformanceScalarMarket {
        spot_1: Dual::variable(1., 0),
        spot_2: c(1.),
        rate_dom: c(0.),
        rate_1: c(0.),
        rate_2: c(0.),
        div_1: c(0.),
        div_2: c(0.),
        vol_1: c(0.),
        vol_2: c(0.),
        expiry: c(1.),
        correlations: OutperformanceCorrelations::simple(c(0.)),
    };
    let engine = AnalyticOutperformanceOptionEngine::default();
    assert_eq!(
        engine.price_scalar(&option, &m),
        Err(PairwiseVarOutperformanceError::DeterministicKink)
    );
    m.spot_1 = Dual::variable(1_f64.next_up(), 0);
    let v = engine.price_scalar(&option, &m).unwrap();
    assert_eq!((v.val, v.d[0]), (f64::EPSILON, 1.));
    let gated = option.with_knock_in_price(Some(c(1.))).unwrap();
    m.spot_1 = c(1.5);
    m.spot_2 = Dual::variable(1., 0);
    assert_eq!(
        engine.price_scalar(&gated, &m),
        Err(PairwiseVarOutperformanceError::DeterministicKink)
    );
    m.spot_2 = Dual::variable(1_f64.next_up(), 0);
    assert_eq!(engine.price_scalar(&gated, &m).unwrap().d[0], -1.);
}

#[test]
fn common_fx_cancels_before_narrowing_the_relative_variance() {
    let exp = d(2027, 1, 2);
    let engine = AnalyticOutperformanceOptionEngine::default();
    let mut m = OutperformanceScalarMarket {
        spot_1: 1.,
        spot_2: 1.,
        rate_dom: 0.,
        rate_1: 0.,
        rate_2: 0.,
        div_1: 0.,
        div_2: 0.,
        vol_1: 0.2,
        vol_2: 0.2,
        expiry: 1.,
        correlations: OutperformanceCorrelations::shared_fx(1., 0., 0.),
    };
    let call = DatedOutperformanceOption::new(OptionType::Call, 0., 1., 1., 1., exp).unwrap();
    for fx_vol in [0.2, 100., 1e10] {
        let fx = OutperformanceFxAdjustment::Composite {
            fx_spot: 1.,
            fx_vol,
            rho_asset_fx: 0.,
            initial_value_in_foreign_ccy: true,
        };
        let converted = call.with_fx_adjustments(fx, fx).unwrap();
        for diff in [0., 1e-8, 1e-12] {
            m.vol_2 = 0.2 + diff;
            let price = engine.price_scalar_details(&converted, &m).unwrap();
            let vanilla = engine.price_scalar_details(&call, &m).unwrap();
            assert_eq!(price.standard_deviation, m.vol_2 - m.vol_1);
            assert_eq!(price.npv, vanilla.npv);
        }
    }

    m.rate_1 = 0.7;
    m.rate_2 = 0.7;
    m.correlations = OutperformanceCorrelations::simple(0.4);
    let reference = engine.price_scalar(&call, &m).unwrap();
    m.spot_1 = 1e308;
    m.spot_2 = 1e308;
    let scaled =
        DatedOutperformanceOption::new(OptionType::Call, 0., 1e308, 1e308, 1., exp).unwrap();
    assert_close(
        engine.price_scalar(&scaled, &m).unwrap(),
        reference,
        1e-14,
        "relative quote",
    );
}

#[test]
fn common_factor_exercise_root_carries_the_boundary_gamma() {
    let c = Dual2::<1>::from_value;
    let opt = DatedOutperformanceOption::new(
        OptionType::Call,
        c(0.1),
        c(1.),
        c(1.),
        c(1.),
        d(2027, 1, 2),
    )
    .unwrap();
    let m = OutperformanceScalarMarket {
        spot_1: Dual2::variable(1.1, 0),
        spot_2: c(1.),
        rate_dom: c(0.),
        rate_1: c(0.),
        rate_2: c(0.),
        div_1: c(0.),
        div_2: c(0.),
        vol_1: c(0.2),
        vol_2: c(0.20001),
        expiry: c(1.),
        correlations: OutperformanceCorrelations::simple(c(1.)),
    };
    let v = AnalyticOutperformanceOptionEngine::default()
        .price_scalar(&opt, &m)
        .unwrap();
    let z = 0.09994997276167757_f64;
    let x = (0.2 * (z - 0.1)).exp();
    let y = (0.20001 * (z - 0.100005)).exp();
    let slope = 0.2 * 1.1 * x - 0.20001 * y;
    assert_close(
        v.d1[0],
        (0.2 - z).norm_cdf(),
        2e-14,
        "tilted exercise probability",
    );
    assert_close(
        v.d2[0][0],
        (0.2 - z).norm_pdf() * x / slope,
        2e-12,
        "exercise gamma",
    );
}

#[test]
fn outperformance_keeps_the_near_root_and_remote_barriers() {
    let engine = AnalyticOutperformanceOptionEngine::default();
    let opt =
        DatedOutperformanceOption::new(OptionType::Call, 0.1, 1., 1., 1., d(2027, 1, 2)).unwrap();
    let mut m = OutperformanceScalarMarket {
        spot_1: 1.1,
        spot_2: 1.,
        rate_dom: 0.,
        rate_1: 0.,
        rate_2: 0.,
        div_1: 0.,
        div_2: 0.,
        vol_1: 0.2,
        vol_2: 0.20001,
        expiry: 1.,
        correlations: OutperformanceCorrelations::simple(1.),
    };
    // Independent integration of the positive spread over [0.09994997276167757, 14].
    let price = engine.price_scalar(&opt, &m).unwrap();
    assert_close(price, 0.007961597941846, 2e-14, "common-factor spread");
    let put = DatedOutperformanceOption {
        option_type: OptionType::Put,
        ..opt
    };
    assert_close(
        engine.price_scalar(&put, &m).unwrap(),
        price,
        1e-14,
        "at-forward put",
    );
    let van = DatedOutperformanceOption {
        strike_return: 0.,
        ..opt
    };
    for vol in [1e-4, 1e-8, 1e-12] {
        m.vol_2 = vol;
        m.correlations = OutperformanceCorrelations::simple(0.35);
        for barrier in [0.9, 1., 1.1] {
            let ki = van.with_knock_in_price(Some(barrier)).unwrap();
            let ko = van.with_knock_out_price(Some(barrier)).unwrap();
            let combined =
                engine.price_scalar(&ki, &m).unwrap() + engine.price_scalar(&ko, &m).unwrap();
            assert_close(
                combined,
                engine.price_scalar(&van, &m).unwrap(),
                2e-13,
                "partition",
            );
        }
    }
}

#[test]
fn outperformance_positive_variance_and_strike_are_not_deterministic_ties() {
    let opt =
        DatedOutperformanceOption::new(OptionType::Call, 0., 1., 1., 1., d(2027, 1, 2)).unwrap();
    let mut m = OutperformanceScalarMarket {
        spot_1: 1.,
        spot_2: 1.,
        rate_dom: 0.,
        rate_1: 0.,
        rate_2: 0.,
        div_1: 0.,
        div_2: 0.,
        vol_1: 0.,
        vol_2: 0.,
        expiry: 1.,
        correlations: OutperformanceCorrelations::simple(0.),
    };
    let engine = AnalyticOutperformanceOptionEngine::margrabe();
    for sigma in [1e-16, 1e-20, 1e-200] {
        m.vol_1 = sigma;
        for e in [
            engine,
            AnalyticOutperformanceOptionEngine::gauss_legendre(16, 32),
        ] {
            let v = e.price_scalar_details(&opt, &m).unwrap();
            assert_eq!(v.standard_deviation, sigma);
            assert_close(
                v.npv / sigma,
                1. / (2. * std::f64::consts::PI).sqrt(),
                1e-14,
                "ATM exchange",
            );
        }
    }
    let nonzero = DatedOutperformanceOption {
        strike_return: 1e-18,
        ..opt
    };
    assert!(matches!(
        engine.price_scalar(&nonzero, &m),
        Err(PairwiseVarOutperformanceError::InvalidInput(_))
    ));
}

#[test]
fn outperformance_margrabe_vs_gauss_legendre_and_hermite() {
    let exp = d(2026, 7, 1);
    let eng_m = AnalyticOutperformanceOptionEngine::margrabe();
    let eng_gl = AnalyticOutperformanceOptionEngine::gauss_legendre(16, 32);
    let eng_gh = AnalyticOutperformanceOptionEngine::gauss_hermite(64);
    let eng_auto = AnalyticOutperformanceOptionEngine::default();

    for &opt_type in &[OptionType::Call, OptionType::Put] {
        let opt = DatedOutperformanceOption::new(opt_type, 0.0, 98.0, 105.0, 1_000.0, exp).unwrap();
        for &rho in &[-0.99, -0.75, -0.30, 0.0, 0.45, 0.85, 0.99, 0.999] {
            let mkt = OutperformanceScalarMarket {
                spot_1: 102.5,
                spot_2: 101.0,
                rate_dom: 0.045,
                rate_1: 0.045,
                rate_2: 0.045,
                div_1: 0.015,
                div_2: 0.025,
                vol_1: 0.24,
                vol_2: 0.31,
                correlations: OutperformanceCorrelations::simple(rho),
                expiry: 1.5,
            };
            let v_m = eng_m.price_scalar(&opt, &mkt).unwrap();
            let v_gl = eng_gl.price_scalar(&opt, &mkt).unwrap();
            let v_auto = eng_auto.price_scalar(&opt, &mkt).unwrap();
            assert_close(v_m, v_auto, 1e-15, "Margrabe vs Auto at k=0");
            assert_close(
                v_m,
                v_gl,
                1e-12,
                &format!("Margrabe vs 1D GL ({opt_type:?}, rho={rho})"),
            );
            if rho.abs() <= 0.85 {
                let v_gh = eng_gh.price_scalar(&opt, &mkt).unwrap();
                assert_close(
                    v_m,
                    v_gh,
                    1e-7 * v_m.abs().max(1.0),
                    &format!("Margrabe vs GH(64) ({opt_type:?}, rho={rho})"),
                );
            }
        }

        // Exact comonotonic / countermonotonic boundaries rho = +-1 match Margrabe:
        for &rho in &[-1.0, 1.0] {
            let mkt = OutperformanceScalarMarket {
                spot_1: 104.0,
                spot_2: 99.0,
                rate_dom: 0.04,
                rate_1: 0.04,
                rate_2: 0.04,
                div_1: 0.01,
                div_2: 0.02,
                vol_1: 0.22,
                vol_2: 0.35,
                correlations: OutperformanceCorrelations::simple(rho),
                expiry: 1.25,
            };
            let v_m = eng_m.price_scalar(&opt, &mkt).unwrap();
            let v_gl = eng_gl.price_scalar(&opt, &mkt).unwrap();
            assert_close(
                v_m,
                v_gl,
                1e-13,
                &format!("exact rho={rho} boundary vs Margrabe"),
            );
        }
    }
}

#[test]
fn outperformance_put_call_parity_and_barriers_ki_plus_ko() {
    let as_of = d(2025, 1, 2);
    let exp = d(2026, 7, 2);
    let pay = d(2026, 7, 6);
    let dc = DayCounter::Act365Fixed;
    let c_dom = FlatYield::new(as_of, 0.045);
    let c_q1 = FlatYield::new(as_of, 0.012);
    let c_q2 = FlatYield::new(as_of, 0.028);
    let tau = dc.year_fraction(as_of, exp, None, None);
    let df_pay = c_dom.discount_factor(dc.year_fraction(as_of, pay, None, None));
    let df_exp = c_dom.discount_factor(tau);
    let f1 = 103.0 * (c_q1.discount_factor(tau) / df_exp);
    let f2 = 97.5 * (c_q2.discount_factor(tau) / df_exp);
    let vc1 = EquityVarianceCurve::new(as_of, dc.clone(), vec![(exp, 0.23 * 0.23 * tau)]).unwrap();
    let surf2 = PiecewiseBlackVarianceSurface::from_tenor_slices(
        97.5,
        &[tau],
        &[f2],
        &[vec![70.0, f2, 130.0]],
        &[vec![0.29, 0.29, 0.29]],
        PiecewiseSurfaceConfig {
            smile_interpolation: SliceSmileInterpolation::SmoothLogMoneynessVariance,
            ..Default::default()
        },
    )
    .unwrap();
    let (i1, i2, notional) = (100.0, 95.0, 250_000.0);

    let eng = AnalyticOutperformanceOptionEngine::default();
    let mkt = OutperformanceDatedMarket {
        domestic_discount: &c_dom,
        asset_1_risk_free: &c_dom,
        asset_1_dividend: &c_q1,
        asset_2_risk_free: &c_dom,
        asset_2_dividend: &c_q2,
        spot_1: 103.0,
        spot_2: 97.5,
        vol_1: OutperformanceVolInput::VarianceCurve(&vc1),
        vol_2: OutperformanceVolInput::VolSurface(&surf2),
        correlations: OutperformanceCorrelations::simple(0.55),
    };

    // 1. Vanilla Put-Call Parity across negative, zero, and positive strike returns (< 1e-12):
    for &k in &[-0.25, -0.05, 0.0, 0.05, 0.18, 0.40] {
        let call = DatedOutperformanceOption::new(OptionType::Call, k, i1, i2, notional, exp)
            .unwrap()
            .with_payment_date(pay)
            .unwrap();
        let put = DatedOutperformanceOption::new(OptionType::Put, k, i1, i2, notional, exp)
            .unwrap()
            .with_payment_date(pay)
            .unwrap();
        let c_val = eng.price_dated(&call, as_of, &dc, &mkt).unwrap();
        let p_val = eng.price_dated(&put, as_of, &dc, &mkt).unwrap();
        let parity_rhs = df_pay * notional * (f1 / i1 - f2 / i2 - k);
        assert_close(
            c_val - p_val,
            parity_rhs,
            1e-12 * notional,
            &format!("PCP k={k}"),
        );
    }

    // 2. KnockIn(B) + KnockOut(B) == Vanilla (< 1e-11) & Double-Barrier Decomposition:
    for &opt_type in &[OptionType::Call, OptionType::Put] {
        for &k in &[-0.08, 0.0, 0.12] {
            for &rho in &[-0.65, 0.0, 0.60, 0.98] {
                let mkt_r = OutperformanceDatedMarket {
                    correlations: OutperformanceCorrelations::simple(rho),
                    ..mkt
                };
                let van = DatedOutperformanceOption::new(opt_type, k, i1, i2, 1_000.0, exp)
                    .unwrap()
                    .with_payment_date(pay)
                    .unwrap();
                let v_van = eng.price_dated(&van, as_of, &dc, &mkt_r).unwrap();

                for &barrier in &[72.0, 98.0, 128.0] {
                    let ki = van.with_knock_in_price(Some(barrier)).unwrap();
                    let ko = van.with_knock_out_price(Some(barrier)).unwrap();
                    let v_ki = eng.price_dated(&ki, as_of, &dc, &mkt_r).unwrap();
                    let v_ko = eng.price_dated(&ko, as_of, &dc, &mkt_r).unwrap();
                    assert_close(
                        v_ki + v_ko,
                        v_van,
                        1e-11,
                        &format!("KI+KO==Vanilla ({opt_type:?}, k={k}, rho={rho}, B={barrier})"),
                    );
                }

                // Double barrier partition: KO(80) + [80, 120] + KI(120) == Vanilla:
                let ko80 = eng
                    .price_dated(
                        &van.with_knock_out_price(Some(80.0)).unwrap(),
                        as_of,
                        &dc,
                        &mkt_r,
                    )
                    .unwrap();
                let mid = eng
                    .price_dated(
                        &van.with_knock_in_price(Some(80.0))
                            .unwrap()
                            .with_knock_out_price(Some(120.0))
                            .unwrap(),
                        as_of,
                        &dc,
                        &mkt_r,
                    )
                    .unwrap();
                let ki120 = eng
                    .price_dated(
                        &van.with_knock_in_price(Some(120.0)).unwrap(),
                        as_of,
                        &dc,
                        &mkt_r,
                    )
                    .unwrap();
                assert_close(ko80 + mid + ki120, v_van, 1e-11, "double barrier partition");
            }
        }
    }

    // 3. Truncated barrier Put-Call Parity on [B_in, B_out]:
    let (b_in, b_out, k_bar) = (82.0, 118.0, 0.06);
    let call_b = DatedOutperformanceOption::new(OptionType::Call, k_bar, i1, i2, 1_000.0, exp)
        .unwrap()
        .with_payment_date(pay)
        .unwrap()
        .with_knock_in_price(Some(b_in))
        .unwrap()
        .with_knock_out_price(Some(b_out))
        .unwrap();
    let put_b = DatedOutperformanceOption::new(OptionType::Put, k_bar, i1, i2, 1_000.0, exp)
        .unwrap()
        .with_payment_date(pay)
        .unwrap()
        .with_knock_in_price(Some(b_in))
        .unwrap()
        .with_knock_out_price(Some(b_out))
        .unwrap();
    let cb = eng.price_dated(&call_b, as_of, &dc, &mkt).unwrap();
    let pb = eng.price_dated(&put_b, as_of, &dc, &mkt).unwrap();
    let (s1, s2, rho) = (0.23 * tau.sqrt(), 0.29 * tau.sqrt(), 0.55);
    let (fr1, fr2) = (f1 / i1, f2 / i2);
    let z_lo = ((b_in / i2 / fr2).ln() + 0.5 * s2 * s2) / s2;
    let z_hi = ((b_out / i2 / fr2).ln() + 0.5 * s2 * s2) / s2;
    let expected_trunc_diff = df_pay
        * 1_000.0
        * (fr1 * ((z_hi - rho * s1).norm_cdf() - (z_lo - rho * s1).norm_cdf())
            - fr2 * ((z_hi - s2).norm_cdf() - (z_lo - s2).norm_cdf())
            - k_bar * (z_hi.norm_cdf() - z_lo.norm_cdf()));
    assert_close(cb - pb, expected_trunc_diff, 1e-11, "truncated barrier PCP");

    // 4. Lifecycle dates (at expiry, between expiry & payment, and after payment) + zero-vol barriers:
    let exp_mkt = OutperformanceDatedMarket {
        domestic_discount: &FlatYield::new(exp, 0.045),
        asset_1_risk_free: &FlatYield::new(exp, 0.045),
        asset_1_dividend: &FlatYield::new(exp, 0.012),
        asset_2_risk_free: &FlatYield::new(exp, 0.045),
        asset_2_dividend: &FlatYield::new(exp, 0.028),
        spot_1: 120.0,
        spot_2: 100.0,
        vol_1: OutperformanceVolInput::Constant(0.25),
        vol_2: OutperformanceVolInput::Constant(0.25),
        correlations: OutperformanceCorrelations::simple(0.5),
    };
    let df_exp_to_pay = (-0.045 * dc.year_fraction(exp, pay, None, None)).exp();
    let v_at_exp = eng.price_dated(&call_b, exp, &dc, &exp_mkt).unwrap();
    let expected_intr = df_exp_to_pay * 1_000.0 * (120.0 / i1 - 100.0 / i2 - k_bar).max(0.0);
    assert_close(v_at_exp, expected_intr, 1e-12, "at expiry inside barrier");
    let v_expired = eng
        .price_dated(
            &call_b,
            pay.add_days(1),
            &dc,
            &OutperformanceDatedMarket {
                domestic_discount: &FlatYield::new(pay.add_days(1), 0.045),
                asset_1_risk_free: &FlatYield::new(pay.add_days(1), 0.045),
                asset_1_dividend: &FlatYield::new(pay.add_days(1), 0.012),
                asset_2_risk_free: &FlatYield::new(pay.add_days(1), 0.045),
                asset_2_dividend: &FlatYield::new(pay.add_days(1), 0.028),
                ..exp_mkt
            },
        )
        .unwrap();
    assert_eq!(v_expired, 0.0);

    // Zero vol on leg 1 with active barrier matches KI + KO == Vanilla:
    let z1_mkt = OutperformanceScalarMarket {
        spot_1: 112.0,
        spot_2: 100.0,
        rate_dom: 0.04,
        rate_1: 0.04,
        rate_2: 0.04,
        div_1: 0.01,
        div_2: 0.02,
        vol_1: 0.0,
        vol_2: 0.28,
        correlations: OutperformanceCorrelations::simple(0.4),
        expiry: 1.0,
    };
    let z1_van =
        DatedOutperformanceOption::new(OptionType::Call, 0.02, 100.0, 100.0, 1_000.0, exp).unwrap();
    let z1_v = eng.price_scalar(&z1_van, &z1_mkt).unwrap();
    let z1_ki = eng
        .price_scalar(&z1_van.with_knock_in_price(Some(96.0)).unwrap(), &z1_mkt)
        .unwrap();
    let z1_ko = eng
        .price_scalar(&z1_van.with_knock_out_price(Some(96.0)).unwrap(), &z1_mkt)
        .unwrap();
    assert_close(
        z1_ki + z1_ko,
        z1_v,
        1e-12,
        "vol_1=0 truncated barrier KI+KO==Vanilla",
    );
}

// =============================================================================
// 4. Cross-Currency Composite Vol Invariance & Quanto Equivalence
// =============================================================================

#[test]
fn outperformance_cross_currency_composite_and_quanto_invariance() {
    let exp = d(2026, 6, 15);
    let eng = AnalyticOutperformanceOptionEngine::default();

    // A. Shared-FX Composite Vol Invariance at k = 0:
    // Both assets in the same foreign currency translated by X(T) => Margrabe price is
    // identically invariant to fx_spot, fx_vol, rho_s1_x, rho_s2_x, and foreign rate r_f!
    let base_opt =
        DatedOutperformanceOption::new(OptionType::Call, 0.0, 100.0, 100.0, 10_000.0, exp).unwrap();
    let dom_ref_mkt = OutperformanceScalarMarket {
        spot_1: 105.0,
        spot_2: 98.0,
        rate_dom: 0.04,
        rate_1: 0.04,
        rate_2: 0.04,
        div_1: 0.015,
        div_2: 0.020,
        vol_1: 0.22,
        vol_2: 0.28,
        correlations: OutperformanceCorrelations::simple(0.45),
        expiry: 1.5,
    };
    let ref_price = eng.price_scalar(&base_opt, &dom_ref_mkt).unwrap();

    for &(fx_spot, fx_vol, r_for, rho_1x, rho_2x) in &[
        (1.12, 0.00, 0.01, 0.0, 0.0),
        (1.12, 0.14, 0.02, -0.35, -0.25),
        (0.83, 0.30, 0.07, 0.40, 0.20),
    ] {
        let comp_opt = base_opt
            .with_fx_adjustments(
                OutperformanceFxAdjustment::Composite {
                    fx_spot,
                    fx_vol,
                    rho_asset_fx: rho_1x,
                    initial_value_in_foreign_ccy: true,
                },
                OutperformanceFxAdjustment::Composite {
                    fx_spot,
                    fx_vol,
                    rho_asset_fx: rho_2x,
                    initial_value_in_foreign_ccy: true,
                },
            )
            .unwrap();
        let comp_mkt = OutperformanceScalarMarket {
            rate_1: r_for,
            rate_2: r_for,
            correlations: OutperformanceCorrelations::shared_fx(0.45, rho_1x, rho_2x),
            ..dom_ref_mkt
        };
        let p = eng.price_scalar(&comp_opt, &comp_mkt).unwrap();
        assert_close(
            p,
            ref_price,
            1e-12,
            &format!("shared-FX composite invariance (fx_vol={fx_vol}, r_for={r_for})"),
        );
    }

    // B. Single-leg Composite exact equivalence to a domestic asset with composite vol & corr
    //    (with k != 0 AND terminal knock-in barrier active!):
    let (s1, fx_spot, vol_s1, fx_vol, rho_1x, rho_12, rho_x1_s2) =
        (100.0, 1.15, 0.22, 0.12, -0.30, 0.50, 0.15);
    let comp_vol_1 = (vol_s1 * vol_s1 + fx_vol * fx_vol + 2.0 * rho_1x * vol_s1 * fx_vol).sqrt();
    let comp_rho = (rho_12 * vol_s1 + rho_x1_s2 * fx_vol) / comp_vol_1;

    let opt_comp =
        DatedOutperformanceOption::new(OptionType::Call, 0.07, 110.0, 100.0, 5_000.0, exp)
            .unwrap()
            .with_knock_in_price(Some(92.0))
            .unwrap()
            .with_fx_adjustments(
                OutperformanceFxAdjustment::Composite {
                    fx_spot,
                    fx_vol,
                    rho_asset_fx: rho_1x,
                    initial_value_in_foreign_ccy: false,
                },
                OutperformanceFxAdjustment::None,
            )
            .unwrap();
    let mkt_comp = OutperformanceScalarMarket {
        spot_1: s1,
        spot_2: 102.0,
        rate_dom: 0.045,
        rate_1: 0.010, // foreign rate must drop out under Composite!
        rate_2: 0.045,
        div_1: 0.015,
        div_2: 0.020,
        vol_1: vol_s1,
        vol_2: 0.26,
        correlations: OutperformanceCorrelations {
            rho_s1_s2: rho_12,
            rho_s1_x2: 0.0,
            rho_x1_s2,
            rho_x1_x2: 0.0,
        },
        expiry: 1.25,
    };
    let opt_equiv_dom =
        DatedOutperformanceOption::new(OptionType::Call, 0.07, 110.0, 100.0, 5_000.0, exp)
            .unwrap()
            .with_knock_in_price(Some(92.0))
            .unwrap();
    let mkt_equiv_dom = OutperformanceScalarMarket {
        spot_1: s1 * fx_spot,
        rate_1: 0.045,
        vol_1: comp_vol_1,
        correlations: OutperformanceCorrelations::simple(comp_rho),
        ..mkt_comp
    };
    assert_close(
        eng.price_scalar(&opt_comp, &mkt_comp).unwrap(),
        eng.price_scalar(&opt_equiv_dom, &mkt_equiv_dom).unwrap(),
        1e-12,
        "composite single-leg == equivalent domestic with composite vol & corr",
    );

    // C. Quanto drift equivalence (`q_eff = q + rho * sigma_s * sigma_x`):
    let opt_quanto =
        DatedOutperformanceOption::new(OptionType::Put, 0.05, 100.0, 100.0, 5_000.0, exp)
            .unwrap()
            .with_fx_adjustments(
                OutperformanceFxAdjustment::Quanto {
                    fx_spot: 1.20,
                    fx_vol: 0.14,
                    rho_asset_fx: -0.40,
                    scale_initial_by_fx_spot: false,
                },
                OutperformanceFxAdjustment::None,
            )
            .unwrap();
    let mkt_quanto = OutperformanceScalarMarket {
        spot_1: 103.0,
        spot_2: 101.0,
        rate_dom: 0.045,
        rate_1: 0.020,
        rate_2: 0.045,
        div_1: 0.015,
        div_2: 0.020,
        vol_1: 0.25,
        vol_2: 0.30,
        correlations: OutperformanceCorrelations::simple(0.40),
        expiry: 1.0,
    };
    let opt_q_ref =
        DatedOutperformanceOption::new(OptionType::Put, 0.05, 100.0, 100.0, 5_000.0, exp).unwrap();
    let mkt_q_ref = OutperformanceScalarMarket {
        div_1: 0.015 + (-0.40) * 0.25 * 0.14,
        ..mkt_quanto
    };
    assert_close(
        eng.price_scalar(&opt_quanto, &mkt_quanto).unwrap(),
        eng.price_scalar(&opt_q_ref, &mkt_q_ref).unwrap(),
        1e-12,
        "quanto leg == shifted dividend yield",
    );

    // StaticInitialConversion matches ORE `InitialPriceFXTerms` scaling:
    let opt_static =
        DatedOutperformanceOption::new(OptionType::Call, 0.04, 80.0, 90.0, 1_000.0, exp)
            .unwrap()
            .with_knock_out_price(Some(110.0))
            .unwrap()
            .with_fx_adjustments(
                OutperformanceFxAdjustment::StaticInitialConversion { fx_spot: 1.25 },
                OutperformanceFxAdjustment::StaticInitialConversion { fx_spot: 1.10 },
            )
            .unwrap();
    let opt_static_ref = DatedOutperformanceOption::new(
        OptionType::Call,
        0.04,
        80.0 * 1.25,
        90.0 * 1.10,
        1_000.0,
        exp,
    )
    .unwrap()
    .with_knock_out_price(Some(110.0 * 1.10))
    .unwrap();
    assert_close(
        eng.price_scalar(&opt_static, &mkt_quanto).unwrap(),
        eng.price_scalar(&opt_static_ref, &mkt_quanto).unwrap(),
        1e-12,
        "ORE StaticInitialConversion == scaled initial values & barriers",
    );

    // Non-PSD 4-factor composite correlation matrix rejected:
    let bad_4x4 = OutperformanceScalarMarket {
        correlations: OutperformanceCorrelations {
            rho_s1_s2: 0.9,
            rho_s1_x2: 0.9,
            rho_x1_s2: 0.9,
            rho_x1_x2: -0.9,
        },
        ..mkt_comp
    };
    let both_comp = base_opt
        .with_fx_adjustments(
            OutperformanceFxAdjustment::Composite {
                fx_spot: 1.1,
                fx_vol: 0.1,
                rho_asset_fx: 0.9,
                initial_value_in_foreign_ccy: true,
            },
            OutperformanceFxAdjustment::Composite {
                fx_spot: 1.2,
                fx_vol: 0.1,
                rho_asset_fx: 0.9,
                initial_value_in_foreign_ccy: true,
            },
        )
        .unwrap();
    assert!(matches!(
        eng.price_scalar(&both_comp, &bad_4x4),
        Err(PairwiseVarOutperformanceError::NoArbitrageViolation(_))
    ));
}

// =============================================================================
// 5. Dual / Dual2 Greeks vs FD (< 1e-7) Across All Regimes & Edge Limits
// =============================================================================

#[test]
fn ad_dual_dual2_greeks_vs_fd_pairwise_dispersion_and_outperformance() {
    let as_of = d(2025, 1, 2);
    let (vs, lvs) = make_daily_schedule(as_of, 8, 1);
    let settle = lvs.last().unwrap().add_days(2);
    let dc = DayCounter::Act365Fixed;

    // 1. Pairwise variance swap Dual & Dual2 vs central FD (seasoned + forward):
    let as_of_s = lvs[2];
    check_ad_vs_fd!(
        [0.24, 0.31, 0.42, 0.22, 0.35, 102.5],
        [1e-4, 1e-4, 1e-4, 4e-5, 1e-4, 2e-3],
        |p| {
            let disc = FlatYield::new(as_of_s, Real::from_f64(0.035));
            let swap = DatedPairwiseVarianceSwap::new(
                PairwisePosition::Long,
                Real::from_f64(0.20),
                Real::from_f64(0.28),
                p[3],
                Real::from_f64(-25.0),
                Real::from_f64(-25.0),
                Real::from_f64(50.0),
                vs.clone(),
                lvs.clone(),
                settle,
            )
            .unwrap()
            .with_weights(p[4], -p[4] + 1.0)
            .unwrap();
            let fix1 = [
                (vs[0], Real::from_f64(100.0)),
                (lvs[0], Real::from_f64(101.2)),
                (lvs[1], p[5]),
                (lvs[2], Real::from_f64(99.4)),
            ];
            let fix2 = [
                (vs[0], Real::from_f64(50.0)),
                (lvs[0], Real::from_f64(50.8)),
                (lvs[1], Real::from_f64(51.4)),
                (lvs[2], Real::from_f64(49.9)),
            ];
            let mkt = PairwiseVarianceSwapMarket {
                forward_vol_1: PairwiseForwardVolSource::ConstantVol(p[0]),
                forward_vol_2: PairwiseForwardVolSource::ConstantVol(p[1]),
                basket_forward_vol: None,
                correlation: p[2],
                fixings_1: &fix1,
                fixings_2: &fix2,
                spot_1: None,
                spot_2: None,
            };
            swap.price_details(as_of_s, &disc, &dc, &mkt).unwrap().npv
        },
        1e-7,
        1e-5,
        "PairwiseVarianceSwap seasoned AD",
    );

    // 2. Dispersion swap Dual & Dual2 vs central FD:
    check_ad_vs_fd!(
        [0.21, 0.27, 0.33, 0.35, 0.045],
        [1e-4, 1e-4, 1e-4, 1e-4, 1e-4],
        |p| {
            let spec = DispersionSwapSpec {
                position: PairwisePosition::Long,
                payoff_kind: DispersionPayoffKind::CorrelationSwap,
                weights: vec![
                    Real::from_f64(0.30),
                    Real::from_f64(0.35),
                    Real::from_f64(0.35),
                ],
                constituent_vols: vec![p[0], p[1], p[2]],
                index_input: DispersionIndexInput::IndexVariance(p[4]),
                strike: p[3],
                notional: Real::from_f64(100.0),
                discount_factor: Real::from_f64(0.95),
            };
            spec.price().unwrap()
        },
        1e-7,
        1e-5,
        "DispersionSwap CorrelationSwap AD",
    );

    // 3. Outperformance Option k != 0 + terminal KnockIn & KnockOut barriers Dual & Dual2 vs FD:
    let exp = d(2026, 7, 1);
    let eng = AnalyticOutperformanceOptionEngine::default();
    check_ad_vs_fd!(
        [104.0, 99.0, 0.24, 0.29, 0.45, 0.06, 84.0, 122.0],
        [1e-2, 1e-2, 1e-4, 1e-4, 1e-4, 1e-4, 1e-2, 1e-2],
        |p| {
            let opt = DatedOutperformanceOption::new(
                OptionType::Call,
                p[5],
                Real::from_f64(100.0),
                Real::from_f64(100.0),
                Real::from_f64(1_000.0),
                exp,
            )
            .unwrap()
            .with_knock_in_price(Some(p[6]))
            .unwrap()
            .with_knock_out_price(Some(p[7]))
            .unwrap();
            let mkt = OutperformanceScalarMarket {
                spot_1: p[0],
                spot_2: p[1],
                rate_dom: Real::from_f64(0.04),
                rate_1: Real::from_f64(0.04),
                rate_2: Real::from_f64(0.04),
                div_1: Real::from_f64(0.01),
                div_2: Real::from_f64(0.02),
                vol_1: p[2],
                vol_2: p[3],
                correlations: OutperformanceCorrelations::simple(p[4]),
                expiry: Real::from_f64(1.25),
            };
            eng.price_scalar(&opt, &mkt).unwrap()
        },
        1e-7,
        5e-5,
        "Outperformance double-barrier k!=0 AD",
    );

    // 4. Outperformance Option k = 0 with `k` seeded (`Dual::variable(0.0, ..)`) & Composite FX:
    check_ad_vs_fd!(
        [103.0, 98.0, 0.0, 1.15, 0.14, -0.25],
        [1e-2, 1e-2, 1e-4, 1e-4, 1e-4, 1e-4],
        |p| {
            let opt = DatedOutperformanceOption::new(
                OptionType::Put,
                p[2],
                Real::from_f64(110.0),
                Real::from_f64(100.0),
                Real::from_f64(1_000.0),
                exp,
            )
            .unwrap()
            .with_fx_adjustments(
                OutperformanceFxAdjustment::Composite {
                    fx_spot: p[3],
                    fx_vol: p[4],
                    rho_asset_fx: p[5],
                    initial_value_in_foreign_ccy: false,
                },
                OutperformanceFxAdjustment::None,
            )
            .unwrap();
            let mkt = OutperformanceScalarMarket {
                spot_1: p[0],
                spot_2: p[1],
                rate_dom: Real::from_f64(0.04),
                rate_1: Real::from_f64(0.015),
                rate_2: Real::from_f64(0.04),
                div_1: Real::from_f64(0.01),
                div_2: Real::from_f64(0.02),
                vol_1: Real::from_f64(0.22),
                vol_2: Real::from_f64(0.28),
                correlations: OutperformanceCorrelations {
                    rho_s1_s2: Real::from_f64(0.45),
                    rho_s1_x2: Real::zero(),
                    rho_x1_s2: Real::from_f64(0.10),
                    rho_x1_x2: Real::zero(),
                },
                expiry: Real::from_f64(1.0),
            };
            eng.price_scalar(&opt, &mkt).unwrap()
        },
        1e-7,
        5e-5,
        "Outperformance composite seeded k=0 AD",
    );

    // 5. Leibniz barrier cancellation check: `Dual(KI) + Dual(KO) == Dual(Vanilla)` including w.r.t. B!
    let eval_bar_dual = |ki: Option<Dual<4>>, ko: Option<Dual<4>>| {
        let opt = DatedOutperformanceOption::new(
            OptionType::Call,
            Dual::from_value(0.05),
            Dual::from_value(100.0),
            Dual::from_value(100.0),
            Dual::from_value(1_000.0),
            exp,
        )
        .unwrap()
        .with_knock_in_price(ki)
        .unwrap()
        .with_knock_out_price(ko)
        .unwrap();
        let mkt = OutperformanceScalarMarket {
            spot_1: Dual::variable(104.0, 0),
            spot_2: Dual::variable(98.0, 1),
            rate_dom: Dual::from_value(0.04),
            rate_1: Dual::from_value(0.04),
            rate_2: Dual::from_value(0.04),
            div_1: Dual::from_value(0.01),
            div_2: Dual::from_value(0.02),
            vol_1: Dual::from_value(0.24),
            vol_2: Dual::variable(0.30, 2),
            correlations: OutperformanceCorrelations::simple(Dual::from_value(0.50)),
            expiry: Dual::from_value(1.25),
        };
        eng.price_scalar(&opt, &mkt).unwrap()
    };
    let b_var = Dual::<4>::variable(102.0, 3);
    let d_ki = eval_bar_dual(Some(b_var), None);
    let d_ko = eval_bar_dual(None, Some(b_var));
    let d_van = eval_bar_dual(None, None);
    assert_close(d_ki.val + d_ko.val, d_van.val, 1e-11, "Dual KI+KO primal");
    for lane in 0..4 {
        assert_close(
            d_ki.d[lane] + d_ko.d[lane],
            d_van.d[lane],
            1e-10,
            &format!("Dual KI+KO grad lane {lane} (Leibniz cancellation)"),
        );
    }

    // 6. Zero-vol AD preservation (`vol_1 = 0` and `vol_2 = 0` with nonzero rho):
    let eval_v2_zero = |v2: f64| {
        let opt =
            DatedOutperformanceOption::new(OptionType::Call, 0.04, 100.0, 100.0, 1_000.0, exp)
                .unwrap();
        let mkt = OutperformanceScalarMarket {
            spot_1: 105.0,
            spot_2: 100.0,
            rate_dom: 0.04,
            rate_1: 0.04,
            rate_2: 0.04,
            div_1: 0.01,
            div_2: 0.02,
            vol_1: 0.25,
            vol_2: v2,
            correlations: OutperformanceCorrelations::simple(0.60),
            expiry: 1.0,
        };
        eng.price_scalar(&opt, &mkt).unwrap()
    };
    let dv2_zero = {
        let opt = DatedOutperformanceOption::new(
            OptionType::Call,
            Dual2::<1>::from_value(0.04),
            Dual2::from_value(100.0),
            Dual2::from_value(100.0),
            Dual2::from_value(1_000.0),
            exp,
        )
        .unwrap();
        let mkt = OutperformanceScalarMarket {
            spot_1: Dual2::from_value(105.0),
            spot_2: Dual2::from_value(100.0),
            rate_dom: Dual2::from_value(0.04),
            rate_1: Dual2::from_value(0.04),
            rate_2: Dual2::from_value(0.04),
            div_1: Dual2::from_value(0.01),
            div_2: Dual2::from_value(0.02),
            vol_1: Dual2::from_value(0.25),
            vol_2: Dual2::variable(0.0, 0),
            correlations: OutperformanceCorrelations::simple(Dual2::from_value(0.60)),
            expiry: Dual2::from_value(1.0),
        };
        eng.price_scalar(&opt, &mkt).unwrap()
    };
    let h = 1e-5;
    let fd_right_v2 =
        (-3.0 * eval_v2_zero(0.0) + 4.0 * eval_v2_zero(h) - eval_v2_zero(2.0 * h)) / (2.0 * h);
    assert!(dv2_zero.all_lanes_finite());
    assert_close(
        dv2_zero.d1[0],
        fd_right_v2,
        1e-6 * fd_right_v2.abs().max(1.0),
        "vol_2=0 right deriv",
    );

    let eval_v1_zero = |v1: f64| {
        let opt =
            DatedOutperformanceOption::new(OptionType::Call, 0.04, 100.0, 100.0, 1_000.0, exp)
                .unwrap();
        let mkt = OutperformanceScalarMarket {
            spot_1: 105.0,
            spot_2: 100.0,
            rate_dom: 0.04,
            rate_1: 0.04,
            rate_2: 0.04,
            div_1: 0.01,
            div_2: 0.02,
            vol_1: v1,
            vol_2: 0.25,
            correlations: OutperformanceCorrelations::simple(0.60),
            expiry: 1.0,
        };
        eng.price_scalar(&opt, &mkt).unwrap()
    };
    let dv1_zero = {
        let opt = DatedOutperformanceOption::new(
            OptionType::Call,
            Dual2::<1>::from_value(0.04),
            Dual2::from_value(100.0),
            Dual2::from_value(100.0),
            Dual2::from_value(1_000.0),
            exp,
        )
        .unwrap();
        let mkt = OutperformanceScalarMarket {
            spot_1: Dual2::from_value(105.0),
            spot_2: Dual2::from_value(100.0),
            rate_dom: Dual2::from_value(0.04),
            rate_1: Dual2::from_value(0.04),
            rate_2: Dual2::from_value(0.04),
            div_1: Dual2::from_value(0.01),
            div_2: Dual2::from_value(0.02),
            vol_1: Dual2::variable(0.0, 0),
            vol_2: Dual2::from_value(0.25),
            correlations: OutperformanceCorrelations::simple(Dual2::from_value(0.60)),
            expiry: Dual2::from_value(1.0),
        };
        eng.price_scalar(&opt, &mkt).unwrap()
    };
    let fd_right_v1 =
        (-3.0 * eval_v1_zero(0.0) + 4.0 * eval_v1_zero(h) - eval_v1_zero(2.0 * h)) / (2.0 * h);
    assert!(dv1_zero.all_lanes_finite());
    assert_close(
        dv1_zero.d1[0],
        fd_right_v1,
        1e-6 * fd_right_v1.abs().max(1.0),
        "vol_1=0 right deriv",
    );

    // 7. Exact comonotonic boundary rho = 1.0 with k != 0 Dual & Dual2 via IFT root lifting:
    check_ad_vs_fd!(
        [104.0, 99.0, 0.22, 0.34, 0.05],
        [1e-2, 1e-2, 1e-4, 1e-4, 1e-4],
        |p| {
            let opt = DatedOutperformanceOption::new(
                OptionType::Call,
                p[4],
                Real::from_f64(100.0),
                Real::from_f64(100.0),
                Real::from_f64(1_000.0),
                exp,
            )
            .unwrap();
            let mkt = OutperformanceScalarMarket {
                spot_1: p[0],
                spot_2: p[1],
                rate_dom: Real::from_f64(0.04),
                rate_1: Real::from_f64(0.04),
                rate_2: Real::from_f64(0.04),
                div_1: Real::from_f64(0.01),
                div_2: Real::from_f64(0.02),
                vol_1: p[2],
                vol_2: p[3],
                correlations: OutperformanceCorrelations::simple(Real::one()),
                expiry: Real::from_f64(1.2),
            };
            eng.price_scalar(&opt, &mkt).unwrap()
        },
        1e-7,
        5e-5,
        "Outperformance exact rho=1 IFT root-lifted AD",
    );
}

// =============================================================================
// 6. ArenaTape Reverse-Mode AD & Rollback-on-Error Invariance
// =============================================================================

#[test]
fn arena_tape_reverse_ad_and_rollback_on_error_invariance() {
    let as_of = d(2025, 1, 2);
    let (vs, lvs) = make_daily_schedule(as_of, 6, 1);
    let settle = lvs.last().unwrap().add_days(2);
    let exp = d(2026, 7, 1);
    let dc = DayCounter::Act365Fixed;
    let eng = AnalyticOutperformanceOptionEngine::default();

    let guard = TapeScope::guard();
    let x_out = [104.0, 98.0, 0.24, 0.29, 0.45, 0.06, 85.0, 120.0];
    let tv: [TapeVar; 8] =
        core::array::from_fn(|i| TapeScope::with_active(|t| t.variable(x_out[i])));

    // A. Rollback-on-error checks across PairwiseVarianceSwap, DispersionSwap, and Outperformance:
    // Capture `len_before` AFTER preparing input expressions so only internal call allocations are checked.
    let neg_strike = -tv[2];
    let len0 = TapeScope::with_active(|t| t.len());
    assert!(
        DatedPairwiseVarianceSwap::new(
            PairwisePosition::Long,
            neg_strike,
            tv[3],
            tv[2],
            Real::from_f64(1000.0),
            Real::from_f64(1000.0),
            Real::from_f64(2000.0),
            vs.clone(),
            lvs.clone(),
            settle,
        )
        .is_err()
    );
    assert_eq!(
        TapeScope::with_active(|t| t.len()),
        len0,
        "rollback on bad pairwise strike"
    );

    let good_swap = DatedPairwiseVarianceSwap::new(
        PairwisePosition::Long,
        tv[2],
        tv[3],
        tv[2],
        Real::from_f64(1000.0),
        Real::from_f64(1000.0),
        Real::from_f64(2000.0),
        vs.clone(),
        lvs.clone(),
        settle,
    )
    .unwrap();
    let partial_fix1 = [(vs[0], tv[0]), (lvs[0], tv[0] * 1.01)];
    let partial_fix2 = [(vs[0], tv[1]), (lvs[0], tv[1] * 0.99)];
    let bad_fix_mkt = PairwiseVarianceSwapMarket {
        forward_vol_1: PairwiseForwardVolSource::ConstantVol(tv[2]),
        forward_vol_2: PairwiseForwardVolSource::ConstantVol(tv[3]),
        basket_forward_vol: None,
        correlation: tv[4],
        fixings_1: &partial_fix1,
        fixings_2: &partial_fix2,
        spot_1: None,
        spot_2: None,
    };
    let disc_lvs1 = FlatYield::new(lvs[1], Real::from_f64(0.03));
    let len1 = TapeScope::with_active(|t| t.len());
    assert!(matches!(
        good_swap.price_details(lvs[1], &disc_lvs1, &dc, &bad_fix_mkt),
        Err(PairwiseVarOutperformanceError::MissingFixing(_))
    ));
    assert_eq!(
        TapeScope::with_active(|t| t.len()),
        len1,
        "rollback on missing historical fixing"
    );

    let r_big = tv[4] * 2.0;
    let bad_disp = DispersionSwapSpec {
        position: PairwisePosition::Long,
        payoff_kind: DispersionPayoffKind::CorrelationSwap,
        weights: vec![
            Real::from_f64(0.3),
            Real::from_f64(0.3),
            Real::from_f64(0.4),
        ],
        constituent_vols: vec![tv[2], tv[3], tv[2]],
        index_input: DispersionIndexInput::CorrelationMatrix(vec![
            Real::one(),
            r_big,
            r_big,
            r_big,
            Real::one(),
            -r_big,
            r_big,
            -r_big,
            Real::one(),
        ]),
        strike: Real::from_f64(0.2),
        notional: Real::from_f64(10_000.0),
        discount_factor: Real::from_f64(0.95),
    };
    let len2 = TapeScope::with_active(|t| t.len());
    assert!(matches!(
        price_dispersion_swap(&bad_disp),
        Err(PairwiseVarOutperformanceError::NoArbitrageViolation(_))
    ));
    assert_eq!(
        TapeScope::with_active(|t| t.len()),
        len2,
        "rollback on non-PSD dispersion matrix"
    );

    let opt_bad = DatedOutperformanceOption::new(
        OptionType::Call,
        tv[5],
        Real::from_f64(100.0),
        Real::from_f64(100.0),
        Real::from_f64(1_000.0),
        exp,
    )
    .unwrap();
    let opt_ki_hi = opt_bad.with_knock_in_price(Some(tv[7])).unwrap();
    let len4 = TapeScope::with_active(|t| t.len());
    assert!(opt_ki_hi.with_knock_out_price(Some(tv[6])).is_err());
    assert_eq!(
        TapeScope::with_active(|t| t.len()),
        len4,
        "rollback on ki >= ko"
    );

    let mkt_tv = OutperformanceScalarMarket {
        spot_1: tv[0],
        spot_2: tv[1],
        rate_dom: Real::from_f64(0.04),
        rate_1: Real::from_f64(0.04),
        rate_2: Real::from_f64(0.04),
        div_1: Real::from_f64(0.01),
        div_2: Real::from_f64(0.02),
        vol_1: tv[2],
        vol_2: tv[3],
        correlations: OutperformanceCorrelations::simple(tv[4]),
        expiry: Real::from_f64(1.25),
    };
    assert!(
        AnalyticOutperformanceOptionEngine::margrabe()
            .price_scalar(&opt_bad, &mkt_tv)
            .is_err()
    );
    assert_eq!(
        TapeScope::with_active(|t| t.len()),
        len4,
        "rollback on Margrabe with k!=0"
    );

    // B. Reverse-mode TapeVar gradients match forward-mode Dual<8> gradients (< 1e-10):
    let opt_tv = opt_bad
        .with_knock_in_price(Some(tv[6]))
        .unwrap()
        .with_knock_out_price(Some(tv[7]))
        .unwrap();
    let out_tv = eng.price_scalar(&opt_tv, &mkt_tv).unwrap();

    let pw_mkt_tv = PairwiseVarianceSwapMarket {
        forward_vol_1: PairwiseForwardVolSource::ConstantVol(tv[2]),
        forward_vol_2: PairwiseForwardVolSource::ConstantVol(tv[3]),
        basket_forward_vol: None,
        correlation: tv[4],
        fixings_1: &partial_fix1,
        fixings_2: &partial_fix2,
        spot_1: None,
        spot_2: None,
    };
    let pw_out_tv = good_swap
        .price_details(
            lvs[0],
            &FlatYield::new(lvs[0], Real::from_f64(0.03)),
            &dc,
            &pw_mkt_tv,
        )
        .unwrap()
        .npv;

    let disp_tv = DispersionSwapSpec {
        position: PairwisePosition::Long,
        payoff_kind: DispersionPayoffKind::VarianceDispersion,
        weights: vec![Real::from_f64(0.4), Real::from_f64(0.6)],
        constituent_vols: vec![tv[2], tv[3]],
        index_input: DispersionIndexInput::Equicorrelation(tv[4]),
        strike: Real::from_f64(-0.01),
        notional: Real::from_f64(50_000.0),
        discount_factor: Real::from_f64(0.96),
    };
    let disp_out_tv = disp_tv.price().unwrap();

    let mut tape: ArenaTape = guard.stop().unwrap();
    let adj_out = tape.gradient_from(out_tv);
    let adj_pw = tape.gradient_from(pw_out_tv);
    let adj_disp = tape.gradient_from(disp_out_tv);

    let d_in: [Dual<8>; 8] = core::array::from_fn(|i| Dual::variable(x_out[i], i));
    let opt_d = DatedOutperformanceOption::new(
        OptionType::Call,
        d_in[5],
        Dual::from_value(100.0),
        Dual::from_value(100.0),
        Dual::from_value(1_000.0),
        exp,
    )
    .unwrap()
    .with_knock_in_price(Some(d_in[6]))
    .unwrap()
    .with_knock_out_price(Some(d_in[7]))
    .unwrap();
    let mkt_d = OutperformanceScalarMarket {
        spot_1: d_in[0],
        spot_2: d_in[1],
        rate_dom: Dual::from_value(0.04),
        rate_1: Dual::from_value(0.04),
        rate_2: Dual::from_value(0.04),
        div_1: Dual::from_value(0.01),
        div_2: Dual::from_value(0.02),
        vol_1: d_in[2],
        vol_2: d_in[3],
        correlations: OutperformanceCorrelations::simple(d_in[4]),
        expiry: Dual::from_value(1.25),
    };
    let out_d = eng.price_scalar(&opt_d, &mkt_d).unwrap();
    assert_close(
        out_tv.val(),
        out_d.val,
        1e-12,
        "Outperformance TapeVar vs Dual primal",
    );
    for i in 0..8 {
        assert_close(
            adj_out.gradient(tv[i]),
            out_d.d[i],
            1e-10 * out_d.d[i].abs().max(1.0),
            &format!("Outperformance TapeVar adjoint vs Dual[{i}]"),
        );
    }

    let pw_swap_d = DatedPairwiseVarianceSwap::new(
        PairwisePosition::Long,
        d_in[2],
        d_in[3],
        d_in[2],
        Dual::from_value(1000.0),
        Dual::from_value(1000.0),
        Dual::from_value(2000.0),
        vs,
        lvs.clone(),
        settle,
    )
    .unwrap();
    let fix1_d = [
        (pw_swap_d.valuation_schedule[0], d_in[0]),
        (lvs[0], d_in[0] * 1.01),
    ];
    let fix2_d = [
        (pw_swap_d.valuation_schedule[0], d_in[1]),
        (lvs[0], d_in[1] * 0.99),
    ];
    let pw_mkt_d = PairwiseVarianceSwapMarket {
        forward_vol_1: PairwiseForwardVolSource::ConstantVol(d_in[2]),
        forward_vol_2: PairwiseForwardVolSource::ConstantVol(d_in[3]),
        basket_forward_vol: None,
        correlation: d_in[4],
        fixings_1: &fix1_d,
        fixings_2: &fix2_d,
        spot_1: None,
        spot_2: None,
    };
    let pw_out_d = pw_swap_d
        .price_details(
            lvs[0],
            &FlatYield::new(lvs[0], Dual::from_value(0.03)),
            &dc,
            &pw_mkt_d,
        )
        .unwrap()
        .npv;
    for i in 0..5 {
        assert_close(
            adj_pw.gradient(tv[i]),
            pw_out_d.d[i],
            1e-10 * pw_out_d.d[i].abs().max(1.0),
            &format!("PairwiseVarianceSwap TapeVar adjoint vs Dual[{i}]"),
        );
    }

    let disp_out_d = DispersionSwapSpec {
        position: PairwisePosition::Long,
        payoff_kind: DispersionPayoffKind::VarianceDispersion,
        weights: vec![Dual::from_value(0.4), Dual::from_value(0.6)],
        constituent_vols: vec![d_in[2], d_in[3]],
        index_input: DispersionIndexInput::Equicorrelation(d_in[4]),
        strike: Dual::from_value(-0.01),
        notional: Dual::from_value(50_000.0),
        discount_factor: Dual::from_value(0.96),
    }
    .price()
    .unwrap();
    for i in 2..5 {
        assert_close(
            adj_disp.gradient(tv[i]),
            disp_out_d.d[i],
            1e-10 * disp_out_d.d[i].abs().max(1.0),
            &format!("DispersionSwap TapeVar adjoint vs Dual[{i}]"),
        );
    }
    tape.clear();
}

#[test]
fn pairwise_and_outperformance_rolled_surfaces_use_the_surface_clock() {
    let (base, today, end) = (d(2025, 1, 2), d(2026, 1, 2), d(2027, 1, 2));
    let date = |y| ql_vol::SurfaceDate::from_ymd(y, 1, 2).unwrap();
    let surface = PiecewiseBlackVarianceSurface::from_dated_grid(
        date(2025),
        &[date(2026), date(2027)],
        100.,
        &[100., 100.],
        &[90., 100., 110.],
        &std::array::from_fn::<_, 3, _>(|_| vec![0.1, 0.05_f64.sqrt()]),
        Default::default(),
    )
    .unwrap();
    let curve = EquityVarianceCurve::new(
        base,
        DayCounter::Act365Fixed,
        vec![(today, 0.01), (end, 0.1)],
    )
    .unwrap();
    let flat = FlatYield::new(today, 0.);
    let engine = AnalyticOutperformanceOptionEngine::default();
    let opt = DatedOutperformanceOption::new(OptionType::Call, 0., 100., 100., 100., end).unwrap();
    let swap = DatedPairwiseVarianceSwap::new(
        PairwisePosition::Long,
        0.2,
        0.2,
        0.2,
        100.,
        0.,
        0.,
        vec![today],
        vec![end],
        end,
    )
    .unwrap();
    let market = OutperformanceDatedMarket {
        domestic_discount: &flat,
        asset_1_risk_free: &flat,
        asset_1_dividend: &flat,
        asset_2_risk_free: &flat,
        asset_2_dividend: &flat,
        spot_1: 100.,
        spot_2: 100.,
        vol_1: OutperformanceVolInput::VolSurface(&surface),
        vol_2: OutperformanceVolInput::Constant(0.),
        correlations: OutperformanceCorrelations::simple(0.),
    };
    let vm = PairwiseVarianceSwapMarket {
        forward_vol_1: PairwiseForwardVolSource::AtmVolSurface(&surface),
        forward_vol_2: PairwiseForwardVolSource::ConstantVol(0.2),
        basket_forward_vol: None,
        correlation: 0.,
        fixings_1: &[],
        fixings_2: &[],
        spot_1: None,
        spot_2: None,
    };
    for clock in [
        DayCounter::Act365Fixed,
        DayCounter::Act360,
        DayCounter::Act360IncludeLast,
        DayCounter::OneDayCounter,
    ] {
        let tau = clock.year_fraction(today, end, None, None);
        let expected = ql_vol::black76_undiscounted(100., 100., 0.3, 1., true);
        let p = engine.price_dated(&opt, today, &clock, &market).unwrap();
        assert_close(
            p,
            expected,
            2e-13,
            "outperformance from annual variance increment",
        );
        for vol in [
            vm.forward_vol_1,
            PairwiseForwardVolSource::VarianceCurve(&curve),
        ] {
            let swap_market = PairwiseVarianceSwapMarket {
                forward_vol_1: vol,
                ..vm
            };
            let pw = swap
                .price_details(today, &flat, &clock, &swap_market)
                .unwrap();
            assert_close(
                pw.future_variance_1,
                0.09 / tau,
                1e-15,
                "annualized forward variance",
            );
            assert_close(
                pw.npv,
                25_000. * (0.09 / tau - 0.04),
                2e-12,
                "pairwise payoff",
            );
        }
    }
    let early = base.add_days(-1);
    let flat = FlatYield::new(early, 0.);
    let before = OutperformanceDatedMarket {
        domestic_discount: &flat,
        asset_1_risk_free: &flat,
        asset_1_dividend: &flat,
        asset_2_risk_free: &flat,
        asset_2_dividend: &flat,
        ..market
    };
    assert!(matches!(
        engine.price_dated(&opt, early, &DayCounter::Act365Fixed, &before),
        Err(PairwiseVarOutperformanceError::Surface(_))
    ));
}

#[test]
fn static_initial_conversion_also_converts_outperformance_barriers() {
    let engine = AnalyticOutperformanceOptionEngine::default();
    let opt = DatedOutperformanceOption::new(OptionType::Call, 0., 100., 100., 100., d(2027, 1, 2))
        .unwrap()
        .with_fx_adjustments(
            OutperformanceFxAdjustment::None,
            OutperformanceFxAdjustment::StaticInitialConversion { fx_spot: 1.25 },
        )
        .unwrap();
    let market = OutperformanceScalarMarket {
        spot_1: 150.,
        spot_2: 100.,
        rate_dom: 0.,
        rate_1: 0.,
        rate_2: 0.,
        div_1: 0.,
        div_2: 0.,
        vol_1: 0.,
        vol_2: 0.,
        correlations: OutperformanceCorrelations::simple(0.),
        expiry: 1.,
    };
    for (level, expected) in [(80., 70.), (80_f64.next_up(), 0.)] {
        let gated = opt.with_knock_in_price(Some(level)).unwrap();
        assert_close(
            engine.price_scalar(&gated, &market).unwrap(),
            expected,
            1e-13,
            "scaled knock-in",
        );
    }
}

#[test]
fn pairwise_forward_variance_excludes_gaps_and_merges_overlaps() {
    let base = d(2025, 1, 2);
    let at = |i| base.add_days(i);
    let date = |i| {
        let (y, m, d) = at(i).ymd();
        ql_vol::SurfaceDate::from_ymd(y, m, d).unwrap()
    };
    let dc = DayCounter::Act365Fixed;
    let knots = [
        (10, 0.001),
        (30, 0.021),
        (40, 0.025),
        (90, 0.055),
        (120, 0.064),
    ];
    let vc = EquityVarianceCurve::new(base, dc.clone(), knots.map(|(i, v)| (at(i), v)).to_vec())
        .unwrap();
    let vols = knots.map(|(i, v)| (v * 365. / i as f64).sqrt());
    let surface = PiecewiseBlackVarianceSurface::from_dated_grid(
        date(0),
        &knots.map(|(i, _)| date(i)),
        100.,
        &[100.; 5],
        &[95., 100., 105.],
        &[vols.to_vec(), vols.to_vec(), vols.to_vec()],
        Default::default(),
    )
    .unwrap();
    let fixings = [0, 10, 30, 40, 90, 120].map(|i| (at(i), 100.));
    let live = PairwiseVarianceSwapMarket {
        forward_vol_1: PairwiseForwardVolSource::VarianceCurve(&vc),
        forward_vol_2: PairwiseForwardVolSource::AtmVolSurface(&surface),
        basket_forward_vol: None,
        correlation: 0.5,
        fixings_1: &fixings,
        fixings_2: &fixings,
        spot_1: None,
        spot_2: None,
    };
    let trade = |starts: [i32; 3], ends: [i32; 3]| {
        DatedPairwiseVarianceSwap::new(
            PairwisePosition::Long,
            0.2,
            0.2,
            0.2,
            100.,
            0.,
            0.,
            starts.map(at).to_vec(),
            ends.map(at).to_vec(),
            at(125),
        )
        .unwrap()
    };
    let swap = trade([0, 30, 90], [10, 40, 120]);
    for (today, n, expected) in [
        (0, 0, 0.014 * 365. / 50.),
        (10, 1, 0.013 * 365. / 40.),
        (20, 1, 0.013 * 365. / 40.),
        (30, 1, 0.013 * 365. / 40.),
        (40, 2, 0.009 * 365. / 30.),
        (90, 2, 0.009 * 365. / 30.),
        (120, 3, 0.),
    ] {
        let v = swap
            .price_details(at(today), &FlatYield::new(at(today), 0.), &dc, &live)
            .unwrap();
        assert_eq!(v.realized_observations, n);
        assert_close(v.future_variance_1, expected, 2e-15, "curve");
        assert_close(v.future_variance_2, expected, 2e-15, "dated surface");
        assert_close(
            v.variance_1,
            expected * ((3 - n) as f64 / 3.),
            2e-15,
            "weight by pairs",
        );
    }
    let overlap = trade([0, 10, 90], [30, 40, 120]);
    let v = overlap
        .price_details(base, &FlatYield::new(base, 0.), &dc, &live)
        .unwrap();
    assert_close(
        v.future_variance_1,
        0.034 * 365. / 70.,
        2e-15,
        "union of overlapping windows",
    );
}

#[test]
fn pairwise_vega_amounts_retain_the_original_quoted_units() {
    let today = d(2025, 1, 2);
    let end = today.add_days(365);
    let flat = FlatYield::new(today, 0.);
    let dc = DayCounter::Act365Fixed;
    for (n, k, vol) in [
        (1e308, 0.2, 0.20001),
        (1., 1e-310, 0.),
        (1e-200, 1e200, 0.),
        (1e100, 1e-200, 0.),
        (1e-300, 1e150, 0.),
    ] {
        let trade = DatedPairwiseVarianceSwap::new(
            PairwisePosition::Long,
            k,
            0.2,
            0.2,
            n,
            0.,
            0.,
            vec![today],
            vec![end],
            end,
        )
        .unwrap();
        let market = PairwiseVarianceSwapMarket {
            forward_vol_1: PairwiseForwardVolSource::ConstantVol(vol),
            forward_vol_2: PairwiseForwardVolSource::ConstantVol(0.2),
            basket_forward_vol: None,
            correlation: 0.,
            fixings_1: &[],
            fixings_2: &[],
            spot_1: None,
            spot_2: None,
        };
        let report = trade.price_details(today, &flat, &dc, &market).unwrap();
        let expected = if vol == 0. {
            -n * k * 50.
        } else {
            n * ((vol * vol - k * k) * 50. / k)
        };
        assert_close(
            report.equity_amount_1 / expected,
            1.,
            1e-14,
            "quoted amount",
        );
        assert_eq!(report.npv, report.equity_amount_1);
    }
}

#[test]
fn pairwise_cap_floor_and_limit_use_the_final_payment_units() {
    type D = Dual2<1>;
    let c = D::from_value;
    let today = d(2025, 1, 2);
    let end = today.add_days(365);
    let flat = FlatYield::new(today, c(0.));
    let dc = DayCounter::Act365Fixed;
    let market = PairwiseVarianceSwapMarket {
        forward_vol_1: PairwiseForwardVolSource::ConstantVol(c(0.20001)),
        forward_vol_2: PairwiseForwardVolSource::ConstantVol(c(0.20001)),
        basket_forward_vol: None,
        correlation: c(0.),
        fixings_1: &[],
        fixings_2: &[],
        spot_1: None,
        spot_2: None,
    };
    let trade = |k, n| {
        DatedPairwiseVarianceSwap::new(
            PairwisePosition::Long,
            c(k),
            c(k),
            c(k),
            c(n),
            c(n),
            c(0.),
            vec![today],
            vec![end],
            end,
        )
        .unwrap()
    };
    let move_by = D::variable(1., 0);
    for k in [1e-200, 1e-160, 1e200] {
        let multiple = Some(move_by * (1. / k));
        let p = trade(k, 1e-200)
            .with_cap_floor(multiple, multiple)
            .unwrap()
            .price_details(today, &flat, &dc, &market)
            .unwrap();
        let v = p.final_variance_1;
        assert_close(v.val, 1., 1e-15, "squared scaled strike");
        assert_close(v.d1[0], 2., 2e-15, "scaled strike delta");
        assert_close(v.d2[0][0], 2., 2e-15, "scaled strike gamma");
    }
    let p = trade(0.2, 1e308)
        .with_payoff_limit(Some(move_by * 1e-4))
        .unwrap()
        .price_details(today, &flat, &dc, &market)
        .unwrap();
    assert!(p.pairwise_equity_amount.val > 2e304);
    assert_close(p.npv.val / 2e304, 1., 1e-15, "payoff limit");
    assert_eq!(p.npv.d1, [p.npv.val]);
    assert_eq!(p.npv.d2, [[0.]]);

    // At rho=1 with identical constituents a short basket offsets one leg.
    let mut offset = trade(0.2, 1e307);
    offset.basket_notional = move_by * -1e307;
    let quote = PairwiseForwardVolSource::ConstantVol(c(0.28));
    let equal = PairwiseVarianceSwapMarket {
        forward_vol_1: quote,
        forward_vol_2: quote,
        correlation: c(1.),
        ..market
    };
    let p = offset.price_details(today, &flat, &dc, &equal).unwrap();
    assert_eq!(p.npv.val, p.equity_amount_1.val);
    assert_eq!(p.npv.d1, [-p.npv.val]);
}

#[test]
fn nearly_offsetting_exposures_keep_the_index_variance_and_its_risk() {
    type D = Dual2<1>;
    let c = D::from_value;
    for y in [0.1, 0.1 + 1e-12] {
        for rho in [-1., (-1_f64).next_up()] {
            for index_input in [
                DispersionIndexInput::Equicorrelation(c(rho)),
                DispersionIndexInput::CorrelationMatrix([1., rho, rho, 1.].map(c).to_vec()),
            ] {
                let v = DispersionSwapSpec {
                    position: PairwisePosition::Long,
                    payoff_kind: DispersionPayoffKind::VarianceDispersion,
                    weights: vec![c(1.), c(1.)],
                    constituent_vols: vec![c(0.1), D::variable(y, 0)],
                    index_input,
                    strike: c(0.),
                    notional: c(1.),
                    discount_factor: c(1.),
                }
                .price_details()
                .unwrap()
                .index_variance;
                let expected = (0.1 - y).powi(2) + 0.2 * y * (rho + 1.);
                let delta = 2. * (y - 0.1) + 0.2 * (rho + 1.);
                assert_close(v.val, expected, expected * 1e-14, "index variance");
                assert_close(v.d1[0], delta, delta * 1e-14, "index delta");
                assert_eq!(v.d2, [[2.]]);
            }
        }
    }
    for n in [7, 10] {
        let rho = -1. / (n as f64 - 1.);
        let mut matrix = vec![rho; n * n];
        for i in 0..n {
            matrix[i * n + i] = 1.;
        }
        for index_input in [
            DispersionIndexInput::Equicorrelation(rho),
            DispersionIndexInput::CorrelationMatrix(matrix),
        ] {
            let v = DispersionSwapSpec {
                position: PairwisePosition::Long,
                payoff_kind: DispersionPayoffKind::VarianceDispersion,
                weights: vec![1. / n as f64; n],
                constituent_vols: vec![0.1; n],
                index_input,
                strike: 0.,
                notional: 1.,
                discount_factor: 1.,
            }
            .price_details()
            .unwrap()
            .index_variance;
            assert!((0.0..1e-18).contains(&v), "{n} names, variance {v:e}");
        }
    }
}
