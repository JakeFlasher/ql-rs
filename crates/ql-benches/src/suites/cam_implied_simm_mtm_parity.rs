//! Extended R13 statistical timing and hard numerical/AD parity benchmark suites (R13-01..05):
//! CAM implied term structures, LGM-EQ, and DEJD PDE/FP; dynamic SIMM V2.8, SA-CVA CRIF, SMRC,
//! and multi-state Euler/AD; option surface stripper Halley/IFT, commodity APO, and average basis;
//! MtM-reset xccy AD-IFT bootstrap, FX KIKO, and vol time weighting; and LGM callable bond IFT,
//! knock-out swap, rate digital, strike-resettable, and FVA.
//!
//! Extends [`crate::extended_parity_suite_registry`] from 15 to 20 suites (210-suite registry untouched).

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::hint::black_box;
use std::sync::Arc;

use crate::harness::{
    BenchConfig, ComparisonRow, configured_counts, def_ordered_forwarders, patch_row_parity,
    run_comparison_ordered, zero_sample_row,
};
use ql_ad::{ArenaTape, Dual, Real, TapeScope, TapeVar, try_ift_lift_1d};
use ql_commodities::{
    CommodityApoFixing as ApoFix, CommodityApoModel as ApoModel, CommodityApoObservation as ApoObs,
    CommodityApoPayoff as ApoPayoff, CommodityApoPeriod as ApoPer, CommodityApoSurface as ApoSurf,
    CommodityApoSurfaceConfig as ApoCfg, CommodityAverageBasisCurveConfig as AvgBasisCfg,
    CommodityAverageBasisPillar as AvgBasisPillar,
    CommodityAverageBasisPriceCurve as AvgBasisCurve, CommodityBaseForwardCurve as BaseFwd,
    CommodityBasisInterpolation as BasisInterp, CommodityFuturesCurve as FutCurve,
    CommoditySurfaceBasisError as BasisErr, DatedCommodityApo as DatedApo,
};
use ql_curves::{FlatForwardCurve, TodayFixing, YieldTermStructure, ZeroCurve};
use ql_exotics::{
    DatedForwardVolatilityAgreement as Fva, DatedStrikeResettableOption as StrikeReset, FvaMarket,
    FvaPayoffStyle as FvaStyle, FvaPosition, FvaStrikeBasis, FvaVolInput, StrikeResetDirection,
    StrikeResetGridConfig,
};
use ql_fixed_income::{
    BondCreditCurve, LgmCallPutPriceQuote as BondQuote, LgmCallableBondCallPutEvent as BondEvent,
    LgmCallableBondSpec as BondSpec, NumericLgmCallableBondConfig as BondCfg,
    NumericLgmCallableBondEngine as BondEng, solve_implied_bond_spread,
};
use ql_fx::{
    DatedFxKikoBarrierOption as KikoOpt, DatedMtmResetXccyBasisSwap as MtmSwap,
    FxKikoTriggerStyle as KikoStyle, FxOptionSide, FxVolTimeWeighting,
    MtmResetLegScheduleConfig as MtmLegCfg, MtmResetSwapScheduleSpec as MtmSwapSpec,
    MtmResetXccyBasisHelper as MtmHelper, MtmResetXccyBasisQuoteSide as MtmSide,
    MtmResetXccyDirection as MtmDir, MtmResetXccyMarket as MtmMkt,
};
use ql_instruments::{
    DatedEquityMarket, EquityDiscountCurve, EquityVarianceCurve, OptionType, SwapType,
};
use ql_math::PhiloxRng;
use ql_mc::SobolGenerator;
use ql_models::{
    AnalyticCrossAssetLgmEqEngine as LgmEqEng, CrCirppComponent,
    CrossAssetImpliedTermStructures as CamImpliedTs, CrossAssetLgmEqPayoffMode as EqPayoffMode,
    CrossAssetModel, CrossAssetStepPropagator, DefaultableEquityJumpDiffusion as Dejd,
    DejdGridConfig, DividendYieldSpec as DivSpec, EqBsComponent, FxBsComponent, InfJyComponent,
    IrLgm1fParametrization as Lgm1f, price_lgm1f_european_swaption,
};
use ql_portfolio::{
    MultiStateCsaSpec as MsCsa, MultiStateNettingSetConfig as MsCfg,
    MultiStateNpvAggregator as MsAgg, MultiStatePortfolioCube as MsCube,
    MultiStateTradeValuation as MsVal, MultiStateTransitionInput as MsTrans,
    SmrcCapitalCalculator as SmrcCalc, SmrcCapitalConfig as SmrcCfg, SmrcTradeInput as SmrcTrade,
    SmrcTradeKind as SmrcKind,
};
use ql_rates::{
    DatedKnockOutSwap as KoSwap, DatedRateDigitalOption as DigOpt, KnockOutDirection as KoDir,
    KnockOutSwapBarrierSpec as KoSpec, KnockOutSwapGridConfig as KoCfg,
    KnockOutSwapObservable as KoObs, RateDigitalCallSpreadEngine as DigEng,
    RateDigitalKind as DigKind, RateDigitalSmile as DigSmile, RateDigitalSmileModel as DigModel,
    RateDigitalSwaptionSettlement as DigSettle,
};
use ql_time::{
    BitsetCalendar, BusinessDayConvention as Bdc, Date, DayCounter as Dc, Frequency, Period,
    ScheduleBuilder,
};
use ql_vol::{
    AdSabrSmile, OptionPriceSlice as OptSlice, OptionSurfaceStripper as Stripper,
    OptionSurfaceStripperConfig as StripperCfg, black76_price, black76_with_difference,
};
use ql_xva::{
    CrifRiskType as RType, PathwiseDynamicSimmCalculator as DynSimm,
    PathwiseDynamicSimmConfig as DynSimmCfg, SaCcrSaCvaCrifGenerator as CrifGen, SaCvaInput,
    SaCvaWorkspace, SimmMvaQuadrature, SimmProductClass, SimmSide, SimmVersion,
    TradeRiskSensitivity as TradeSens, TradeSensitivitySnapshot as TradeSnap, prepare_sa_cva,
    try_evaluate_sa_cva,
};

fn ymd(y: i32, m: u8, d: u8) -> Date {
    Date::from_ymd(y, m, d).expect("valid date")
}

fn wsum(xs: &[f64], step: f64) -> f64 {
    xs.iter()
        .enumerate()
        .map(|(i, &x)| (1.0 + step * i as f64) * x)
        .sum()
}

fn max_rel_diff(sota: &[f64], base: &[f64], lim: f64, tag: &str) -> f64 {
    assert_eq!(sota.len(), base.len(), "{tag} observation count");
    let mut md = 0.0_f64;
    for (i, (&s, &b)) in sota.iter().zip(base).enumerate() {
        let rel = (s - b).abs() / b.abs().max(1.0);
        assert!(rel < lim, "{tag}[{i}] rel={rel:.3e} >= {lim:.3e}");
        md = md.max(rel);
    }
    md
}

fn bench_pair<B: Default, S: Default>(
    id: &'static str,
    desc: &'static str,
    tol: f64,
    rev: bool,
    base: impl Fn() -> (B, f64),
    sota: impl Fn() -> (S, f64),
) -> Option<(ComparisonRow, B, S)> {
    let (warmup_iters, samples) = configured_counts(1, 5);
    if samples == 0 {
        return None;
    }
    let (lb, ls) = (RefCell::new(B::default()), RefCell::new(S::default()));
    let row = run_comparison_ordered(
        id,
        desc,
        BenchConfig {
            warmup_iters,
            samples,
            iters_per_sample: 1,
        },
        tol,
        rev,
        || {
            let (t, s) = base();
            *lb.borrow_mut() = t;
            s
        },
        || {
            let (t, s) = sota();
            *ls.borrow_mut() = t;
            s
        },
    );
    Some((row, lb.into_inner(), ls.into_inner()))
}

struct PhiloxStream(PhiloxRng, u64, [f64; 4], usize);

impl PhiloxStream {
    fn new(seed: u64) -> Self {
        Self(PhiloxRng::new(seed), 0, [0.0; 4], 4)
    }
    #[inline]
    fn next(&mut self) -> f64 {
        if self.3 == 4 {
            self.2 = self.0.normal4(self.1, 0);
            self.1 += 1;
            self.3 = 0;
        }
        let x = self.2[self.3];
        self.3 += 1;
        x
    }
}

fn central_fd<const N: usize>(x0: [f64; N], h: [f64; N], f: impl Fn([f64; N]) -> f64) -> [f64; N] {
    std::array::from_fn(|i| {
        let (mut up, mut dn) = (x0, x0);
        (up[i], dn[i]) = (up[i] + h[i], dn[i] - h[i]);
        (f(up) - f(dn)) / (2.0 * h[i])
    })
}

fn central_fd_vec(
    x0: &[f64],
    hf: impl Fn(usize, f64) -> f64,
    f: impl Fn(&[f64]) -> f64,
) -> Vec<f64> {
    let mut b = x0.to_vec();
    let mut out = Vec::with_capacity(b.len());
    for i in 0..b.len() {
        let (o, h) = (b[i], hf(i, b[i]));
        b[i] = o + h;
        let up = f(&b);
        b[i] = o - h;
        let dn = f(&b);
        b[i] = o;
        out.push((up - dn) / (2.0 * h));
    }
    out
}

fn tape_grad2<const N: usize>(
    cap: usize,
    x0: [f64; N],
    f: impl Fn([TapeVar; N]) -> (TapeVar, TapeVar),
) -> (f64, f64, [f64; N]) {
    let guard = TapeScope::guard_with_capacity(cap);
    let vs = std::array::from_fn(|i| TapeScope::with_active(|t| t.input(x0[i])));
    let (a, b) = f(vs);
    let mut tape: ArenaTape = guard.stop().expect("ArenaTape");
    let adj = tape.gradient_from(a);
    let gs = std::array::from_fn(|i| adj.gradient(vs[i]));
    tape.clear();
    (a.val(), b.val(), gs)
}

fn tape_grad<const N: usize>(
    cap: usize,
    x0: [f64; N],
    f: impl Fn([TapeVar; N]) -> TapeVar,
) -> (f64, [f64; N]) {
    let (v, _, g) = tape_grad2(cap, x0, |vs| (f(vs), TapeVar::zero()));
    (v, g)
}

fn tape_grad_vec(cap: usize, x0: &[f64], f: impl Fn(&[TapeVar]) -> TapeVar) -> (f64, Vec<f64>) {
    let guard = TapeScope::guard_with_capacity(cap);
    let vs: Vec<_> = x0
        .iter()
        .map(|&v| TapeScope::with_active(|t| t.input(v)))
        .collect();
    let out = f(&vs);
    let mut tape: ArenaTape = guard.stop().expect("ArenaTape");
    let adj = tape.gradient_from(out);
    let gs = vs.iter().map(|&v| adj.gradient(v)).collect();
    tape.clear();
    (out.val(), gs)
}

fn cholesky_lower(mat: &[f64], n: usize) -> Vec<f64> {
    let mut l = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..=i {
            let s = mat[i * n + j] - (0..j).map(|k| l[i * n + k] * l[j * n + k]).sum::<f64>();
            let diag = l[j * n + j];
            l[i * n + j] = if i == j {
                s.max(0.0).sqrt()
            } else if diag > 1e-15 {
                s / diag
            } else {
                0.0
            };
        }
    }
    l
}

// ============================================================================
// Suite 1: CrossAssetImpliedTermStructures + LGM-EQ + DEJD PDE/FP vs CAM/RB-MC
// ============================================================================

fn cam_curves<T: Real>() -> (ZeroCurve<T>, ZeroCurve<T>, ZeroCurve<T>) {
    let ts = vec![0.5, 1.0, 2.0, 3.0, 5.0, 10.0];
    let mk = |r: [f64; 6]| ZeroCurve::new(Date(0), ts.clone(), r.map(T::from_f64).to_vec());
    let d = mk([0.032, 0.034, 0.036, 0.038, 0.041, 0.043]);
    let f = mk([0.018, 0.020, 0.022, 0.024, 0.026, 0.028]);
    let r = mk([0.010, 0.011, 0.012, 0.013, 0.014, 0.015]);
    (d, f, r)
}

fn cam_hw<T: Real>(t: &[f64], a: [f64; 3], s: [f64; 3]) -> Lgm1f<T> {
    let av = a.map(T::from_f64).to_vec();
    let sv = s.map(T::from_f64).to_vec();
    Lgm1f::from_hull_white_piecewise(t.to_vec(), av, sv).unwrap()
}

fn cam_model<T: Real>(ev: T, fv: T, rho: T) -> CrossAssetModel<T> {
    let (c, o) = (T::from_f64, T::one());
    let ir = vec![
        cam_hw(&[1.0, 3.0], [0.04, 0.03, 0.025], [0.009, 0.011, 0.010]),
        cam_hw(&[1.5, 4.0], [0.05, 0.035, 0.03], [0.008, 0.0095, 0.009]),
    ];
    let fx = vec![
        FxBsComponent::piecewise(c(1.12), vec![1.0, 3.0], vec![fv * 0.9, fv * 1.1, fv]).unwrap(),
    ];
    let v0 = vec![ev * 0.95, ev * 1.1, ev];
    let v1 = vec![ev * 1.05, ev * 0.92, ev];
    let eq = vec![
        EqBsComponent::piecewise(0, c(100.0), DivSpec::Flat(c(0.015)), vec![1.0, 2.5], v0).unwrap(),
        EqBsComponent::piecewise(1, c(85.0), DivSpec::Flat(c(0.022)), vec![1.25, 3.0], v1).unwrap(),
    ];
    let corr = vec![
        vec![o, c(0.45), c(0.20), c(-0.15), c(-0.10)],
        vec![c(0.45), o, c(-0.25), c(-0.08), c(-0.22)],
        vec![c(0.20), c(-0.25), o, c(0.18), rho],
        vec![c(-0.15), c(-0.08), c(0.18), o, c(0.55)],
        vec![c(-0.10), c(-0.22), rho, c(0.55), o],
    ];
    CrossAssetModel::try_new(ir, fx, vec![], vec![], eq, vec![], corr).unwrap()
}

fn cam_jy_cirpp<T: Real>() -> (InfJyComponent<T>, CrCirppComponent<T>) {
    let c = T::from_f64;
    let nom = cam_hw(&[1.0, 3.0], [0.04, 0.03, 0.025], [0.009, 0.011, 0.010]);
    let rl = cam_hw(&[0.5, 2.5], [0.05, 0.035, 0.03], [0.006, 0.0075, 0.007]);
    let sig = [0.020, 0.024, 0.022].map(c).to_vec();
    let jy = InfJyComponent::try_new(
        nom,
        rl,
        c(110.0),
        vec![1.5, 4.0],
        sig,
        c(0.45),
        c(0.30),
        c(-0.25),
    )
    .unwrap();
    let ps = vec![0.5, 1.0, 2.0, 3.0, 5.0];
    let (mut pt, mut ch, mut probs) = (0.0, 0.0, Vec::with_capacity(5));
    for (&t, &h) in ps.iter().zip(&[0.015, 0.019, 0.023, 0.026, 0.030]) {
        ch += h * (t - pt);
        probs.push(c((-ch).exp()));
        pt = t;
    }
    let cr = CrCirppComponent::try_new(c(0.35), c(0.025), c(0.11), c(0.018), ps, probs).unwrap();
    (jy, cr)
}

fn eval_cam_eq<T: Real>(p: [T; 3]) -> T {
    let (dc, fc, _) = cam_curves::<T>();
    let cs: [&dyn YieldTermStructure<T>; 2] = [&dc, &fc];
    let eng = LgmEqEng::try_new(cam_model(p[0], p[1], p[2]), 1, 0).unwrap();
    let q = EqPayoffMode::Quanto {
        fx_conversion_rate: T::from_f64(1.12),
    };
    let c_px = eng
        .price(&cs, 2.0, T::from_f64(98.0), true, EqPayoffMode::Composite)
        .unwrap();
    c_px + eng.price(&cs, 2.0, T::from_f64(88.0), false, q).unwrap()
}

fn eval_dejd_fp<T: Real>(p: [T; 2], cfg: &DejdGridConfig) -> T {
    let p1 = |r: f64| FlatForwardCurve::new(Date(0), T::from_f64(r));
    let dj = Dejd::constant(T::from_f64(100.0), p[0], p[1], T::from_f64(1.4), T::one()).unwrap();
    dj.european_option_price_fp(
        &p1(0.032),
        &DivSpec::Flat(T::from_f64(0.012)),
        T::from_f64(75.0),
        1.5,
        false,
        cfg,
    )
    .unwrap()
}

fn sum7(v: &[f64; 7]) -> f64 {
    (0.01 * (v[0] + v[1] + v[2] + v[3] + v[5] + v[6]) + v[4]) / 7.0
}

fn cam_dejd_baseline(
    cam: &CrossAssetModel<f64>,
    dom: &ZeroCurve<f64>,
    for_c: &ZeroCurve<f64>,
    drc: &FlatForwardCurve<f64>,
    dfwd: f64,
    dims: [usize; 3],
) -> ([f64; 7], f64) {
    let cs: [&dyn YieldTermStructure<f64>; 2] = [dom, for_c];
    let prop = CrossAssetStepPropagator::new(cam, &cs, &[0.0, 0.5, 1.0, 1.5, 2.0]).unwrap();
    let d = cam.state_dim();
    let (iz0, ifx) = (cam.ir_state_idx(0), cam.fx_state_idx(0));
    let (ie0, ie1) = (cam.eq_state_idx(0), cam.eq_state_idx(1));
    let mut rng = PhiloxStream::new(0x2026_1301);
    let (mut zp, mut zn) = (vec![0.0; d], vec![0.0; d]);
    let (mut cp, mut np) = (vec![0.0; d], vec![0.0; d]);
    let (mut cn, mut nn) = (vec![0.0; d], vec![0.0; d]);
    let (mut sm, mut cv0, mut cv1) = ([0.0; 4], 0.0, 0.0);
    for _ in 0..dims[0] {
        cp.copy_from_slice(prop.initial_state());
        cn.copy_from_slice(prop.initial_state());
        for s in 0..prop.num_steps() {
            for r in 0..prop.step(s).active_rank {
                let g = rng.next();
                (zp[r], zn[r]) = (g, -g);
            }
            prop.advance_step(s, &cp, &zp, &mut np);
            prop.advance_step(s, &cn, &zn, &mut nn);
            std::mem::swap(&mut cp, &mut np);
            std::mem::swap(&mut cn, &mut nn);
        }
        let ip = 1.0 / cam.ir[0].numeraire(dom, 2.0, cp[iz0]);
        let in_ = 1.0 / cam.ir[0].numeraire(dom, 2.0, cn[iz0]);
        let (fxp, fxn) = (cp[ifx].exp(), cn[ifx].exp());
        let (s0p, s0n) = (cp[ie0].exp(), cn[ie0].exp());
        let (s1p, s1n) = (cp[ie1].exp(), cn[ie1].exp());
        sm[0] += 0.5 * ((s0p - 102.0).max(0.0) * ip + (s0n - 102.0).max(0.0) * in_);
        sm[1] += 0.5 * (fxp * (s1p - 88.0).max(0.0) * ip + fxn * (s1n - 88.0).max(0.0) * in_);
        sm[2] += 0.5 * ((fxp * s1p - 98.0).max(0.0) * ip + (fxn * s1n - 98.0).max(0.0) * in_);
        sm[3] += 0.5 * 1.12 * ((88.0 - s1p).max(0.0) * ip + (88.0 - s1n).max(0.0) * in_);
        cv0 += 0.5 * (s0p * ip + s0n * in_);
        cv1 += 0.5 * (fxp * s1p * ip + fxn * s1n * in_);
    }
    let ic = 1.0 / (dims[0] as f64);
    let adj0 = cv0 * ic - 100.0 * (-0.03_f64).exp();
    let adj1 = cv1 * ic - 1.12 * 85.0 * (-0.044_f64).exp();

    let mut rng_d = PhiloxStream::new(0x2026_1302);
    let dt = 1.5 / (dims[2] as f64);
    let sdt = dt.sqrt();
    let dfd = drc.discount_factor(1.5);
    let bdr = 0.02 - 0.5 * 0.24 * 0.24;
    let (mut qa, mut pa, mut ca) = (0.0, 0.0, 0.0);
    for _ in 0..dims[1] {
        let (mut xp, mut xn, mut ap, mut an) = (0.0_f64, 0.0_f64, 1.0, 1.0);
        for _ in 0..dims[2] {
            let z = rng_d.next();
            let hp = (0.032 * (-1.4 * xp).min(20.0).exp()).min(25.0);
            let hn = (0.032 * (-1.4 * xn).min(20.0).exp()).min(25.0);
            (ap, an) = (ap * (-hp * dt).exp(), an * (-hn * dt).exp());
            xp += (bdr + hp) * dt + 0.24 * sdt * z;
            xn += (bdr + hn) * dt - 0.24 * sdt * z;
        }
        qa += 0.5 * (ap + an);
        let (sp, sn) = (100.0 * xp.exp(), 100.0 * xn.exp());
        let p_p = ap * (75.0 - sp).max(0.0) + (1.0 - ap) * 75.0;
        let p_n = an * (75.0 - sn).max(0.0) + (1.0 - an) * 75.0;
        pa += 0.5 * dfd * (p_p + p_n);
        ca += 0.5 * dfd * (ap * (sp - dfwd).max(0.0) + an * (sn - dfwd).max(0.0));
    }
    let id_ = 1.0 / (dims[1] as f64);
    let v = [
        sm[0] * ic - 0.52 * adj0,
        sm[1] * ic - 0.5 * adj1,
        sm[2] * ic - 0.5 * adj1,
        sm[3] * ic,
        qa * id_,
        pa * id_,
        ca * id_,
    ];
    (v, sum7(&v))
}

type CamModels<'a> = (
    &'a CrossAssetModel<f64>,
    &'a InfJyComponent<f64>,
    &'a CrCirppComponent<f64>,
);
type CamCurves<'a> = (&'a ZeroCurve<f64>, &'a ZeroCurve<f64>, &'a ZeroCurve<f64>);
type DejdCtx<'a> = (
    &'a Dejd<f64>,
    &'a FlatForwardCurve<f64>,
    &'a DivSpec<f64>,
    &'a DejdGridConfig,
    f64,
);

fn cam_dejd_sota(m: CamModels<'_>, c: CamCurves<'_>, dj: DejdCtx<'_>) -> (([f64; 7], bool), f64) {
    let ((cam, jy, cirpp), (dom, for_c, real), (dejd, drc, dds, dcfg, dfwd)) = (m, c, dj);
    let cs: [&dyn YieldTermStructure<f64>; 2] = [dom, for_c];
    let ts = CamImpliedTs::try_new(cam.clone(), vec![jy.clone()], vec![cirpp.clone()]).unwrap();
    let (pay, acc, d) = ([1.5, 2.0, 2.5, 3.0, 3.5, 4.0], [0.5; 6], dom);
    let ok1 =
        (ts.discount_factor(0, d, 0.0, 3.0, 0.0).unwrap() - d.discount_factor(3.0)).abs() < 1e-13;
    let ok2 = ts
        .swap_par_rate_and_annuity(0, d, 0.0, 1.0, &pay, &acc, 0.0)
        .unwrap()
        .par_rate
        > 0.0;
    let ok3 = ts
        .jy_yoy_ratio(0, d, real, 0.0, 2.0, 3.0, 0.0, 0.0)
        .unwrap()
        > 1.0;
    let ok4 = ts
        .cirpp_survival_probability(0, 0.0, 3.0, cirpp.y0())
        .unwrap()
        > 0.0;
    let ok5 = ts.fx_vol(0, 0.0).unwrap().implied_vol(2.0).unwrap() > 0.0;
    let ok6 = ts.eq_vol(0, 0.0).unwrap().implied_vol(2.0).unwrap() > 0.0;
    let sv = ts.swaption_vol(0, d, 0.0, 0.0).unwrap();
    let ok7 = sv.normal_vol(1.0, 1.0, &pay, &acc, None).unwrap() > 0.0;
    let cond_ok = ok1 && ok2 && ok3 && ok4 && ok5 && ok6 && ok7;
    let e0 = LgmEqEng::try_native(cam.clone(), 0).unwrap();
    let e1 = LgmEqEng::try_new(cam.clone(), 1, 0).unwrap();
    let fp = dejd.fokker_planck_density(drc, dds, 1.5, dcfg).unwrap();
    let dfd = drc.discount_factor(1.5);
    let qm = EqPayoffMode::Quanto {
        fx_conversion_rate: 1.12,
    };
    let pe = |e: &LgmEqEng<_>, k, ic, m| e.price(&cs, 2.0, k, ic, m).unwrap();
    let pf = |k, ic| fp.european_option_price(100.0, dfd, k, 1.0, ic).unwrap();
    let v = [
        pe(&e0, 102.0, true, EqPayoffMode::Native),
        pe(&e1, 88.0, true, EqPayoffMode::Native),
        pe(&e1, 98.0, true, EqPayoffMode::Composite),
        pe(&e1, 88.0, false, qm),
        fp.survival_probability,
        pf(75.0, false),
        pf(dfwd, true),
    ];
    ((v, cond_ok), sum7(&v))
}

pub fn benchmark_cam_implied_ts_lgm_eq_and_dejd_parity_ordered(
    scale: usize,
    reversed: bool,
) -> ComparisonRow {
    let id = "r13_01_cam_implied_ts_lgm_eq_and_dejd_parity";
    let desc = "CrossAssetImpliedTermStructures + AnalyticCrossAssetLgmEqEngine (Native/Composite/Quanto) + DEJD Scharfetter-Gummel PDE/FP vs CrossAssetStepPropagator & Rao-Blackwellized MC";
    let tol = 3.5e-3;
    let wide = scale >= 5;
    let (dom, for_c, real) = cam_curves::<f64>();
    let cam = cam_model::<f64>(0.22, 0.11, -0.40);
    let (jy, cirpp) = cam_jy_cirpp::<f64>();
    let drc = FlatForwardCurve::new(Date(0), 0.032);
    let dds = DivSpec::Flat(0.012);
    let dfwd = 100.0 * dds.discount_factor(1.5) / drc.discount_factor(1.5);
    let dejd = Dejd::constant(100.0, 0.032, 0.24, 1.4, 1.0).unwrap();
    let dcfg = DejdGridConfig {
        space_steps: [141, 181][usize::from(wide)],
        time_steps_per_year: [36, 48][usize::from(wide)],
        ..DejdGridConfig::default()
    };
    let dims = [[7_000, 6_000, 56], [14_000, 12_000, 80]][usize::from(wide)];
    let b = || cam_dejd_baseline(black_box(&cam), black_box(&dom), &for_c, &drc, dfwd, dims);
    let s = || {
        cam_dejd_sota(
            (black_box(&cam), &jy, &cirpp),
            (&dom, &for_c, &real),
            (&dejd, &drc, &dds, &dcfg, dfwd),
        )
    };
    let Some((mut row, mc, (an, cond_ok))) = bench_pair(id, desc, tol, reversed, b, s) else {
        return zero_sample_row(id, desc, tol);
    };

    assert!(cond_ok);
    let pde_p = dejd
        .european_option_price_pde(&drc, &dds, 75.0, 1.5, false, &dcfg)
        .unwrap();
    let pde_q = dejd
        .survival_probability_pde(&drc, &dds, 1.5, &dcfg)
        .unwrap();
    assert!((pde_p - an[5]).abs() < 1.5e-2 && (pde_q - an[4]).abs() < 5e-4);

    // Dual<1> & ArenaTape AD parity on LGM-EQ & DEJD Fokker-Planck
    let c1 = Dual::<1>::from_value;
    let fd_eq = central_fd([0.22, 0.11, -0.40], [1e-6; 3], eval_cam_eq);
    let (_, tv_eq) = tape_grad(16_384, [0.22, 0.11, -0.40], eval_cam_eq);
    let d1_eq = eval_cam_eq([Dual::variable(0.22, 0), c1(0.11), c1(-0.40)]).d[0];
    assert!((d1_eq - tv_eq[0]).abs() < 1e-10 && (0..3).all(|i| (tv_eq[i] - fd_eq[i]).abs() < 1e-5));

    let ad_cfg = DejdGridConfig {
        space_steps: 91,
        time_steps_per_year: 24,
        log_spot_bounds: Some((-3.0, 3.0)),
        ..DejdGridConfig::default()
    };
    let fd_dj = central_fd([0.032, 0.24], [1e-5; 2], |p| eval_dejd_fp(p, &ad_cfg));
    let (_, tv_dj) = tape_grad(65_536, [0.032, 0.24], |p| eval_dejd_fp(p, &ad_cfg));
    let d1_dj = eval_dejd_fp([Dual::variable(0.032, 0), c1(0.24)], &ad_cfg).d[0];
    assert!(
        (d1_dj - tv_dj[0]).abs() < 1e-9
            && (tv_dj[0] - fd_dj[0]).abs() < 5e-4
            && (tv_dj[1] - fd_dj[1]).abs() < 5e-4
    );

    let sc = [100.0, 100.0, 100.0, 100.0, 1.0, 100.0, 100.0];
    let max_diff = (0..7).fold(0.0_f64, |md, i| {
        let d = (an[i] - mc[i]).abs() / sc[i];
        assert!(d < tol, "Suite 1 obs[{i}] diff={d:.3e} >= {tol:.3e}");
        md.max(d)
    });
    patch_row_parity(&mut row, max_diff);
    row
}

// ============================================================================
// Suite 2: Dynamic SIMM V2.8 + SA-CVA CRIF + SMRC + Multi-State Euler/AD
// ============================================================================

const SIMM_N: usize = 16;
type S = &'static str;
type CrifRow = (RType, S, S, S, S, S, f64);

const SIMM_RFX: [CrifRow; 9] = [
    (RType::IRCurve, "USD", "1", "1y", "OIS", "USD", 110e3),
    (RType::IRCurve, "USD", "1", "5y", "OIS", "USD", 240e3),
    (RType::IRCurve, "USD", "1", "10y", "Libor3m", "USD", -145e3),
    (RType::IRCurve, "EUR", "1", "5y", "OIS", "EUR", 185e3),
    (RType::IRCurve, "EUR", "1", "10y", "OIS", "EUR", 130e3),
    (RType::IRCurve, "GBP", "1", "5y", "OIS", "GBP", -120e3),
    (RType::IRVol, "USD", "", "5y", "", "USD", 95e3),
    (RType::FX, "EUR", "", "", "", "USD", 310e3),
    (RType::FXVol, "EURUSD", "", "1y", "", "USD", 42e3),
];
const SIMM_EQC: [CrifRow; 5] = [
    (RType::Equity, "SX5E", "11", "", "", "EUR", 110e3),
    (RType::Equity, "AAPL", "8", "", "", "USD", 85e3),
    (RType::EquityVol, "SX5E", "11", "1y", "", "EUR", 36e3),
    (RType::CreditQ, "ACME", "1", "5y", "SNRFOR", "USD", 85e3),
    (RType::CreditQ, "BETA", "3", "10y", "SNRFOR", "USD", -45e3),
];
const MS_PROBS: [f64; 6] = [0.03, 0.08, 0.76, 0.07, 0.035, 0.025];

struct SimmSmrcFx {
    scales: Vec<Vec<f64>>,
    simm_p0: [f64; SIMM_N],
    smrc_x0: Vec<f64>,
    ms_states: Vec<Vec<f64>>,
}

#[derive(Default)]
struct SimmTrace([f64; 4], [f64; SIMM_N], Vec<f64>, Vec<f64>);

impl SimmTrace {
    fn summary(&self) -> f64 {
        let p = &self.0;
        (p[0] + p[1] + p[2] + wsum(&self.1, 0.04) + wsum(&self.2, 0.02)) * 1e-6
            + (p[3] + self.3.iter().sum::<f64>()) * 1e-3
    }
}

impl SimmSmrcFx {
    fn new(wide: bool) -> Self {
        let np = if wide { 10 } else { 5 };
        let scales = [1.0, 0.85, 0.65, 0.35]
            .iter()
            .enumerate()
            .map(|(k, &d)| {
                (0..np)
                    .map(|p| {
                        d * if k == 0 {
                            1.0
                        } else {
                            0.72 + 0.56 * p as f64 / (np - 1) as f64
                        }
                    })
                    .collect()
            })
            .collect();
        let mut smrc_x0: Vec<f64> = (0..if wide { 44 } else { 28 })
            .map(|i| (4e6 + 750e3 * (i % 5) as f64) * if i % 3 == 2 { -0.55 } else { 1.0 })
            .collect();
        smrc_x0.extend_from_slice(&[1.12, 1.27]);
        let ms_states = (0..if wide { 48 } else { 32 })
            .map(|i| {
                let w = (1.0 + 0.14 * (i % 7) as f64) * if i % 5 == 4 { -0.35 } else { 1.0 };
                [112.0, 105.0, 100.0, 86.0, 64.0, 32.0]
                    .map(|v| w * v)
                    .to_vec()
            })
            .collect();
        let mut simm_p0 = [1.0; SIMM_N];
        (simm_p0[14], simm_p0[15]) = (1.12, 1.27);
        Self {
            scales,
            simm_p0,
            smrc_x0,
            ms_states,
        }
    }

    fn eval_simm_sacva<T: Real>(&self, p: &[T; SIMM_N], after_cva: impl FnOnce()) -> (T, T) {
        let c = T::from_f64;
        let fx = BTreeMap::from([
            ("EUR".into(), p[14]),
            ("GBP".into(), p[15]),
            ("JPY".into(), c(1.0 / 148.0)),
        ]);
        let cg = CrifGen::try_new("USD", SimmSide::Call).unwrap();
        let mk = |rows: &[CrifRow], off: usize, sc: f64| -> Vec<_> {
            rows.iter()
                .enumerate()
                .map(|(j, &(rt, q, b, l1, l2, cc, a))| {
                    TradeSens::new(rt, q, b, l1, l2, cc, p[off + j] * c(a * sc))
                })
                .collect()
        };
        let snap = |id: &str, pc, notl, pv, cc: &str, s| TradeSnap {
            trade_id: id.into(),
            netting_set_id: "NS1".into(),
            product_class: pc,
            notional: Some(c(notl)),
            notional_ccy: Some(cc.into()),
            present_value: Some(c(pv)),
            pv_ccy: Some(cc.into()),
            sensitivities: s,
        };
        let mut grid = Vec::with_capacity(self.scales.len());
        for r in &self.scales {
            let row: Vec<_> = r
                .iter()
                .map(|&sc| {
                    let (s0, s1) = (mk(&SIMM_RFX, 0, sc), mk(&SIMM_EQC, 9, sc));
                    let t0 = snap(
                        "IRFX",
                        SimmProductClass::RatesFx,
                        20e6 * sc,
                        180e3 * sc,
                        "USD",
                        s0,
                    );
                    let t1 = snap(
                        "EQCR",
                        SimmProductClass::Equity,
                        8e6 * sc,
                        65e3 * sc,
                        "EUR",
                        s1,
                    );
                    cg.try_generate(&[t0, t1], &fx).unwrap()
                })
                .collect();
            grid.push(row);
        }
        let prep = prepare_sa_cva(&grid[0][0].sa_cva_spec).unwrap();
        let mut ws = SaCvaWorkspace::<T>::new(&prep);
        let inp = SaCvaInput {
            cva: &grid[0][0].sa_cva_cva_sensitivities,
            hedges: &[],
        };
        let cva = try_evaluate_sa_cva(&prep, inp, &mut ws).unwrap().total;
        after_cva();
        let cfg = DynSimmCfg {
            version: SimmVersion::V2_8,
            side: SimmSide::Call,
            calc_ccy: "USD".into(),
            quantile: 0.95,
            quadrature: SimmMvaQuadrature::Trapezoidal,
            anchor_im_t0: None,
            anchor_zero_guard: 1e-12,
            crif_already_side_signed: true,
        };
        let (ts, sp) = ([0.0, 0.5, 1.0, 2.0], [c(0.0085); 4]);
        let (dfs, surv) = (
            [1.0, 0.982, 0.963, 0.925].map(c),
            [1.0, 0.996, 0.991, 0.979].map(c),
        );
        let calc = DynSimm::try_new(cfg, fx).unwrap();
        let rep = calc
            .try_evaluate_from_generated_crif_paths(&ts, &grid, None, &sp, &dfs, &surv)
            .unwrap();
        (rep.mva, cva)
    }

    fn eval_smrc<T: Real>(&self, all: &[T]) -> T {
        let n = all.len() - 2;
        let fx = BTreeMap::from([("EUR".into(), all[n]), ("GBP".into(), all[n + 1])]);
        let sp = [
            (SmrcKind::IrSwap, "EUR-ESTR", "EUR", 7.0),
            (SmrcKind::FxForward, "EURUSD", "EUR", 1.5),
            (SmrcKind::EquityOption, "SX5E", "EUR", 1.0),
            (SmrcKind::CommoditySwap, "WTI", "USD", 2.0),
            (SmrcKind::CreditDefaultSwap, "ACME", "GBP", 5.0),
        ];
        let mut trades = Vec::with_capacity(n);
        for (i, &notl) in all[..n].iter().enumerate() {
            let (k, u, cc, m) = sp[i % 5];
            let mut tr = SmrcTrade::new(format!("T{i}"), ["NSA", "NSB"][i & 1], k, u, notl, cc, m);
            if matches!(k, SmrcKind::FxForward) {
                tr = tr.with_secondary_ccy("USD");
            }
            trades.push(tr);
        }
        let calc = SmrcCalc::try_new(SmrcCfg::default()).unwrap();
        calc.try_evaluate(&trades, &fx).unwrap().total_capital
    }

    fn eval_ms_cube<T: Real>(&self, mults: &[T]) -> (T, Vec<T>) {
        let mut h_tr = Vec::with_capacity(3);
        for sh in [1.0, 0.85, 0.65] {
            let row = self
                .ms_states
                .iter()
                .enumerate()
                .map(|(i, st)| {
                    let vs = st.iter().map(|&v| T::from_f64(v * sh)).collect();
                    MsVal::from_full_states(format!("M{i}"), "NS0", vs).with_multiplier(mults[i])
                })
                .collect();
            h_tr.push(row);
        }
        let cube = MsCube::try_new(vec![0.5, 1.0, 2.0], 6, None, h_tr).unwrap();
        let tr = MsTrans::ProbabilityVector(MS_PROBS.map(T::from_f64).to_vec());
        let mc = MsCfg {
            initial_state: 2,
            transition: tr,
            csa: None,
        };
        let cfg = BTreeMap::from([("NS0".into(), mc)]);
        let cfgs = [cfg.clone(), cfg.clone(), cfg];
        let rep = MsAgg::<T>::try_new(6, 0.95, None, None)
            .unwrap()
            .try_aggregate_cube(&cube, &cfgs)
            .unwrap();
        let ns = &rep.horizons[0].netting_sets["NS0"];
        let attrs = ns
            .trade_attributions
            .iter()
            .map(|a| a.expected_shortfall_attribution)
            .collect();
        (rep.sum_expected_shortfall_profile[0], attrs)
    }

    fn run_baseline(&self) -> (SimmTrace, f64) {
        let (mva, cva) = self.eval_simm_sacva(&self.simm_p0, || {});
        let simm_g = central_fd(self.simm_p0, [1e-5; SIMM_N], |p| {
            let (m, c) = self.eval_simm_sacva(&p, || {});
            m + c
        });
        let smrc = self.eval_smrc(&self.smrc_x0);
        let n_tr = self.smrc_x0.len() - 2;
        let smrc_h = |i, x: f64| {
            if i < n_tr {
                1e-4 * x.abs().max(1.0)
            } else {
                1e-5
            }
        };
        let smrc_g = central_fd_vec(&self.smrc_x0, smrc_h, |xs| self.eval_smrc(xs));
        let mults = vec![1.0; self.ms_states.len()];
        let ms_es = self.eval_ms_cube(&mults).0;
        let ms_attr = central_fd_vec(&mults, |_, _| 1e-5, |ms| self.eval_ms_cube(ms).0);
        let tr = SimmTrace([mva, cva, smrc, ms_es], simm_g, smrc_g, ms_attr);
        let s = tr.summary();
        (tr, s)
    }

    fn run_sota(&self) -> (SimmTrace, f64) {
        // Keep wide jet propagation local to SA-CVA in the single reverse sweep.
        let guard = TapeScope::guard_with_capacity(65_536);
        let inputs = TapeScope::with_active(|t| self.simm_p0.map(|x| t.input(x)));
        let (mva, cva) = self.eval_simm_sacva(&inputs, TapeScope::set_mark);
        let objective = mva + cva;
        let mut tape = guard.stop().expect("ArenaTape");
        let mut adjoints = vec![0.0; tape.len()];
        adjoints[objective.idx as usize] = 1.0;
        tape.propagate_to_mark(&mut adjoints);
        tape.propagate_mark_to_start(&mut adjoints);
        let simm_g = inputs.map(|v| adjoints[v.idx as usize]);
        tape.clear();
        let (mva, cva) = (mva.val(), cva.val());
        let (smrc, smrc_g) = tape_grad_vec(8_192, &self.smrc_x0, |xs| self.eval_smrc(xs));
        let (ms_es, ms_attr) = self.eval_ms_cube(&vec![1.0; self.ms_states.len()]);
        let tr = SimmTrace([mva, cva, smrc, ms_es], simm_g, smrc_g, ms_attr);
        let s = tr.summary();
        (tr, s)
    }
}

pub fn benchmark_pathwise_dynamic_simm_smrc_and_multistate_parity_ordered(
    scale: usize,
    reversed: bool,
) -> ComparisonRow {
    let id = "r13_02_pathwise_dynamic_simm_smrc_and_multistate_parity";
    let desc = "PathwiseDynamicSimmCalculator V2.8 + SaCcrSaCvaCrifGenerator + SmrcCapitalCalculator + MultiStateNpvAggregator single-pass ArenaTape AD & Euler attribution vs brute-force FD bump-and-revalue";
    let tol = 5e-5;
    let fx = SimmSmrcFx::new(scale >= 5);
    let b = || black_box(&fx).run_baseline();
    let s = || black_box(&fx).run_sota();
    let Some((mut row, base, sota)) = bench_pair(id, desc, tol, reversed, b, s) else {
        return zero_sample_row(id, desc, tol);
    };

    let mut max_diff = max_rel_diff(&sota.0, &base.0, 1e-12, "Suite 2 primal");
    max_diff = max_diff.max(max_rel_diff(&sota.1, &base.1, tol, "Suite 2 SIMM"));
    max_diff = max_diff.max(max_rel_diff(&sota.2, &base.2, tol, "Suite 2 SMRC"));
    max_diff = max_diff.max(max_rel_diff(&sota.3, &base.3, tol, "Suite 2 Euler"));
    assert!((sota.3.iter().sum::<f64>() - sota.0[3]).abs() < 1e-11);

    // CSA collateralization + Dual<1> differentiability check
    let c1 = Dual::<1>::from_value;
    let csa_tr: Vec<_> = fx
        .ms_states
        .iter()
        .take(6)
        .enumerate()
        .map(|(i, st)| {
            let vs = st.iter().copied().map(c1).collect();
            MsVal::from_full_states(format!("C{i}"), "NC", vs)
        })
        .collect();
    let csa = MsCsa::new(Dual::variable(80.0, 0), c1(80.0), c1(20.0), Dual::zero());
    let tr = MsTrans::ProbabilityVector(MS_PROBS.map(c1).to_vec());
    let mc = MsCfg {
        initial_state: 2,
        transition: tr,
        csa: Some(csa),
    };
    let cfg = BTreeMap::from([("NC".into(), mc)]);
    let agg = MsAgg::<Dual<1>>::try_new(6, 0.95, None, None).unwrap();
    let rep = agg.try_aggregate_snapshot(&csa_tr, &cfg).unwrap();
    let ns = &rep.netting_sets["NC"];
    let csa_s: f64 = ns
        .trade_attributions
        .iter()
        .map(|a| a.expected_shortfall_attribution.val())
        .sum();
    let es = ns.migration_expected_shortfall;
    assert!((csa_s - es.val()).abs() < 1e-11 && es.d[0].is_finite());

    patch_row_parity(&mut row, max_diff);
    row
}

// ============================================================================
// Suite 3: OptionSurfaceStripper + try_ift_lift_1d + CommodityApoSurface + Basis
// ============================================================================

fn brent_black76_iv(fwd: f64, k: f64, t: f64, df: f64, target: f64, is_call: bool) -> f64 {
    let f = |s: f64| black76_price(fwd, k, s, t, df, is_call) - target;
    let (mut lo, mut hi) = (1e-6, 4.0);
    let (mut flo, mut fhi) = (f(lo), f(hi));
    for _ in 0..80 {
        let mid = 0.5 * (lo + hi);
        let mut m = if (fhi - flo).abs() > 1e-16 {
            hi - fhi * (hi - lo) / (fhi - flo)
        } else {
            mid
        };
        if m <= lo + 0.05 * (hi - lo) || m >= hi - 0.05 * (hi - lo) {
            m = mid;
        }
        let fm = f(m);
        if fm.abs() <= 1e-14 || (hi - lo) <= 1e-13 * m.max(1.0) {
            return m;
        }
        if (flo > 0.0) == (fm > 0.0) {
            (lo, flo) = (m, fm);
        } else {
            (hi, fhi) = (m, fm);
        }
    }
    0.5 * (lo + hi)
}

struct StripperApoFx {
    expiries: [f64; 3],
    forwards: [f64; 3],
    dfs: [f64; 3],
    moneyness: Vec<f64>,
    quotes: Vec<Vec<(f64, f64, f64)>>, // (k, call_px, put_px)
    periods: Vec<ApoPer>,
    basis_p0: [f64; 8],
    mc_pairs: usize,
}

#[derive(Default)]
struct StripTrace(Vec<f64>, Vec<f64>, [f64; 3], [f64; 8]); // (vols, sens, [apo_c, apo_p, basis_px], basis_g)

impl StripTrace {
    fn summary(&self) -> f64 {
        let nv = self.0.len().max(1) as f64;
        self.0.iter().sum::<f64>() / nv
            + 0.05 * self.1.iter().sum::<f64>() / nv
            + 0.01 * (self.2[0] + self.2[1] + self.2[2] + wsum(&self.3, 0.03))
    }
}

impl StripperApoFx {
    fn new(wide: bool) -> Self {
        let expiries = [0.25, 0.75, 1.50];
        let forwards = [74.0, 77.5, 81.2];
        let dfs = expiries.map(|t| (-0.042 * t).exp());
        let moneyness = if wide {
            vec![0.84, 0.89, 0.94, 0.97, 1.00, 1.04, 1.09, 1.14, 1.18]
        } else {
            vec![0.86, 0.92, 0.96, 1.00, 1.05, 1.10, 1.16]
        };
        let quotes = (0..3)
            .map(|i| {
                let (t, f, df) = (expiries[i], forwards[i], dfs[i]);
                let a = (0.25 + 0.015 * i as f64) * f.powf(0.2);
                let sm = AdSabrSmile::new(f, t, a, 0.8, -0.25, 0.35);
                moneyness
                    .iter()
                    .map(|&m| {
                        let (k, v) = (f * m, sm.vol(f * m));
                        let c = black76_price(f, k, v, t, df, true);
                        (k, c, black76_price(f, k, v, t, df, false))
                    })
                    .collect()
            })
            .collect();
        let mk_p = |te: f64, n: usize| {
            let obs = (1..=n)
                .map(|j| {
                    ApoObs::future(
                        te * j as f64 / n as f64,
                        te * j as f64 / n as f64 + 0.08,
                        1.0 / n as f64,
                    )
                })
                .collect();
            ApoPer::from_observations(te, obs)
        };
        let periods = vec![
            mk_p(0.25, 3),
            mk_p(0.75, 6),
            mk_p(1.50, [8, 12][usize::from(wide)]),
        ];
        Self {
            expiries,
            forwards,
            dfs,
            moneyness,
            quotes,
            periods,
            basis_p0: [72.0, 76.0, 80.5, -2.40, -1.55, -0.45, 1.15, 0.045],
            mc_pairs: if wide { 12_000 } else { 5_000 },
        }
    }

    fn eval_basis<T: Real>(&self, p: [T; 8]) -> T {
        let base = BaseFwd::linear(vec![0.0, 0.5, 1.2], vec![p[0], p[1], p[2]]).unwrap();
        let mut pillars = Vec::with_capacity(4);
        for (i, em) in [1usize, 3, 6, 12].into_iter().enumerate() {
            let obs: Vec<f64> = (1..=em).map(|m| m as f64 / 12.0).collect();
            let dfs: Vec<T> = obs.iter().map(|&t| (-p[7] * t).exp()).collect();
            let pl = AvgBasisPillar::from_observations(0.0, em as f64 / 12.0, obs, p[3 + i]);
            pillars.push(pl.with_discount_factors(dfs));
        }
        let cfg = AvgBasisCfg::default().with_interpolation(BasisInterp::PiecewiseLinear);
        AvgBasisCurve::bootstrap(base, &pillars, cfg)
            .unwrap()
            .price(0.85)
            .unwrap()
    }

    fn run_baseline(&self) -> (StripTrace, f64) {
        let nk = self.moneyness.len();
        let (mut vols, mut sens) = (Vec::with_capacity(3 * nk), Vec::with_capacity(3 * nk));
        for si in 0..3 {
            let (t, fwd, df) = (self.expiries[si], self.forwards[si], self.dfs[si]);
            for &(k, cpx, ppx) in &self.quotes[si] {
                let put = k < fwd - 1e-9;
                let (ic, px) = (!put, [cpx, ppx][usize::from(put)]);
                vols.push(brent_black76_iv(fwd, k, t, df, px, ic));
                let up = brent_black76_iv(fwd, k, t, df, px + 1e-5, ic);
                let dn = brent_black76_iv(fwd, k, t, df, px - 1e-5, ic);
                sens.push((up - dn) / 2e-5);
            }
        }
        let fc = FutCurve::new(self.expiries.to_vec(), self.forwards.to_vec()).unwrap();
        let fut = BaseFwd::from_futures_curve(fc);
        let obs = &self.periods[2].observations;
        let m = obs.len();
        let f_obs: Vec<f64> = obs
            .iter()
            .map(|o| fut.price(o.contract_maturity).unwrap())
            .collect();
        let w_obs: Vec<f64> = obs.iter().map(|o| o.weight).collect();
        let f_avg: f64 = f_obs.iter().zip(&w_obs).map(|(&a, &b)| a * b).sum();
        let sl_v = |si: usize| {
            let (qs, vs) = (&self.quotes[si], &vols[(si * nk)..((si + 1) * nk)]);
            if 78.0 <= qs[0].0 {
                return vs[0];
            }
            if 78.0 >= qs[nk - 1].0 {
                return vs[nk - 1];
            }
            let j = qs
                .partition_point(|&(ki, _, _)| ki <= 78.0)
                .saturating_sub(1)
                .min(nk - 2);
            vs[j] + (78.0 - qs[j].0) / (qs[j + 1].0 - qs[j].0) * (vs[j + 1] - vs[j])
        };
        let s_obs: Vec<f64> = obs
            .iter()
            .map(|o| {
                let i = usize::from(o.fixing_time > self.expiries[0])
                    + usize::from(o.fixing_time > self.expiries[1]);
                if i == 0 {
                    return sl_v(0);
                }
                let (t0, t1, v0, v1) =
                    (self.expiries[i - 1], self.expiries[i], sl_v(i - 1), sl_v(i));
                let w = (o.fixing_time - t0) / (t1 - t0);
                ((v0 * v0 * t0 + (v1 * v1 * t1 - v0 * v0 * t0) * w) / o.fixing_time).sqrt()
            })
            .collect();
        let mut cov = vec![0.0; m * m];
        for i in 0..m {
            for j in 0..m {
                let tm = obs[i].fixing_time.min(obs[j].fixing_time);
                let dm = (obs[i].contract_maturity - obs[j].contract_maturity).abs();
                cov[i * m + j] = (-0.55 * dm).exp() * s_obs[i] * s_obs[j] * tm;
            }
        }
        let chol = cholesky_lower(&cov, m);
        let mut rng = PhiloxStream::new(0x2026_1303);
        let (mut z, mut ca, mut pa, mut cva) = (vec![0.0; m], 0.0, 0.0, 0.0);
        for _ in 0..self.mc_pairs {
            z.iter_mut().for_each(|s| *s = rng.next());
            let (mut ap, mut an) = (0.0, 0.0);
            for i in 0..m {
                let g: f64 = (0..=i).map(|j| chol[i * m + j] * z[j]).sum();
                let dr = -0.5 * cov[i * m + i];
                ap += w_obs[i] * f_obs[i] * (dr + g).exp();
                an += w_obs[i] * f_obs[i] * (dr - g).exp();
            }
            ca += 0.5 * ((ap - 78.0).max(0.0) + (an - 78.0).max(0.0));
            pa += 0.5 * ((78.0 - ap).max(0.0) + (78.0 - an).max(0.0));
            cva += 0.5 * (ap + an);
        }
        let (imc, dfq) = (1.0 / self.mc_pairs as f64, (-0.042 * 1.5_f64).exp());
        let cv = cva * imc - f_avg;
        let (ac, ap) = (dfq * (ca * imc - 0.5 * cv), dfq * (pa * imc + 0.5 * cv));
        let basis_px = self.eval_basis(self.basis_p0);
        let basis_g = central_fd(self.basis_p0, [1e-6; 8], |p| self.eval_basis(p));
        let tr = StripTrace(vols, sens, [ac, ap, basis_px], basis_g);
        let s = tr.summary();
        (tr, s)
    }

    fn run_sota(&self) -> (StripTrace, f64) {
        let (nk, tv) = (self.moneyness.len(), TapeVar::from_f64);
        let guard = TapeScope::guard_with_capacity(3 * nk * 16);
        let (mut active, mut slices) = (Vec::with_capacity(3 * nk), Vec::with_capacity(3));
        for si in 0..3 {
            let (t, fwd, df) = (self.expiries[si], self.forwards[si], self.dfs[si]);
            let (mut cs, mut ps) = (Vec::with_capacity(nk), Vec::with_capacity(nk));
            for &(k, cpx, ppx) in &self.quotes[si] {
                let (ct, pt) = if k < fwd - 1e-9 {
                    let pv = TapeScope::with_active(|tp| tp.input(ppx));
                    active.push(pv);
                    (tv(cpx), pv)
                } else {
                    let cv = TapeScope::with_active(|tp| tp.input(cpx));
                    active.push(cv);
                    (cv, tv(ppx))
                };
                cs.push((tv(k), ct));
                ps.push((tv(k), pt));
            }
            let sl = OptSlice::with_discount_and_forward(tv(t), tv(df), tv(fwd), cs, ps);
            slices.push(sl);
        }
        let st = Stripper::new(StripperCfg::default())
            .unwrap()
            .strip(&slices)
            .unwrap();
        let vsum = st
            .slices()
            .iter()
            .flat_map(|sl| &sl.implied_vols)
            .copied()
            .fold(TapeVar::zero(), |a, v| a + v);
        let mut tape: ArenaTape = guard.stop().expect("st tape");
        let g = tape.gradient_from(vsum);
        let sens = active.iter().map(|&v| g.gradient(v)).collect();
        // Only stripped quote sensitivities enter the trace. Price both APO legs on the
        // same calibrated surface without recording the moment-matching calculation.
        let st = st.into_primal();
        tape.clear();
        let vols = st
            .slices()
            .iter()
            .flat_map(|sl| &sl.implied_vols)
            .copied()
            .collect();
        let fc = FutCurve::new(self.expiries.to_vec(), self.forwards.to_vec()).unwrap();
        let fut = BaseFwd::from_futures_curve(fc);
        let apo = ApoSurf::from_stripped_vol_surface(
            &self.periods,
            &self.moneyness,
            &fut,
            |t| Ok((-0.042 * t).exp()),
            &st,
            ApoCfg::default().with_beta(0.55),
        )
        .unwrap();
        let apo_c = apo.price_apo_option(1.5, 78.0, true).unwrap();
        let apo_p = apo.price_apo_option(1.5, 78.0, false).unwrap();
        let (basis_px, basis_g) = tape_grad(8_192, self.basis_p0, |p| self.eval_basis(p));
        let tr = StripTrace(vols, sens, [apo_c, apo_p, basis_px], basis_g);
        let s = tr.summary();
        (tr, s)
    }
}

pub fn benchmark_option_stripper_apo_surface_and_basis_curve_parity_ordered(
    scale: usize,
    reversed: bool,
) -> ComparisonRow {
    let id = "r13_03_option_stripper_apo_surface_and_basis_curve_parity";
    let desc = "OptionSurfaceStripper Halley + try_ift_lift_1d + Turnbull-Wakeman CommodityApoSurface + CommodityAverageBasisPriceCurve AD vs Brent FD sensitivity & correlated multi-contract MC APO";
    let tol = 3.0e-3;
    let fx = StripperApoFx::new(scale >= 5);
    let b = || black_box(&fx).run_baseline();
    let s = || black_box(&fx).run_sota();
    let Some((mut row, base, sota)) = bench_pair(id, desc, tol, reversed, b, s) else {
        return zero_sample_row(id, desc, tol);
    };

    // Direct try_ift_lift_1d Dual<1> check
    let (f0, k0, t0, s0) = (77.5, 80.0, 0.75, 0.255);
    let df0 = (-0.042_f64 * t0).exp();
    let c1 = Dual::<1>::from_value;
    let pxd = Dual::<1>::variable(black76_price(f0, k0, s0, t0, df0, true), 0);
    let b76 = |sig| black76_with_difference(c1(f0), c1(k0), c1(f0 - k0), sig, c1(t0), true);
    let vg = b76(Dual::variable(s0, 0)).d[0] * df0;
    let lft = try_ift_lift_1d(s0, |sig| c1(df0) * b76(sig) - pxd, c1(vg), 0.0).unwrap();
    assert!((lft.d[0] - 1.0 / vg).abs() < 1e-12);

    let mut max_diff = max_rel_diff(&sota.1, &base.1, 1e-6, "Suite 3 sens");
    assert_eq!(sota.0.len(), base.0.len(), "stripped volatility count");
    for (&sv, &bv) in sota.0.iter().zip(&base.0) {
        assert!((sv - bv).abs() < 1e-11);
        max_diff = max_diff.max((sv - bv).abs());
    }
    let acr = (sota.2[0] - base.2[0]).abs() / fx.forwards[2];
    let apr = (sota.2[1] - base.2[1]).abs() / fx.forwards[2];
    assert!(acr < tol && apr < tol && (sota.2[2] - base.2[2]).abs() < 1e-12);
    max_diff = max_diff.max(acr).max(apr);
    max_diff = max_diff.max(max_rel_diff(&sota.3, &base.3, 1e-7, "Suite 3 basis"));

    // Exact DatedCommodityApo Turnbull-Wakeman cross-check (< 1e-12)
    let (as_of, dc, d1, d2) = (
        ymd(2025, 1, 2),
        Dc::Act365Fixed,
        ymd(2025, 5, 2),
        ymd(2025, 9, 2),
    );
    let mut fxs = vec![
        ApoFix::future(d1, d1.add_days(30), 1.0, 76.0, Some(0.27)),
        ApoFix::future(d2, d2.add_days(30), 1.0, 79.0, Some(0.25)),
    ];
    ApoFix::normalize_weights(&mut fxs).unwrap();
    let t1 = dc.year_fraction(as_of, d1, None, None);
    let t2 = dc.year_fraction(as_of, d2, None, None);
    let obs = vec![
        ApoObs::future(t1, t1 + 30.0 / 365.0, 0.5),
        ApoObs::future(t2, t2 + 30.0 / 365.0, 0.5),
    ];
    let bv = |tf: f64, _: f64| {
        if tf <= t2 + 1e-9 {
            Ok([0.25, 0.27][usize::from(tf < t1 + 0.1)])
        } else {
            Err(BasisErr::InvalidInput("tf"))
        }
    };
    let bf = |tau: f64| Ok([79.0, 76.0][usize::from(tau < t1 + 0.15)]);
    let per = [ApoPer::from_observations(t2, obs)];
    let df_fn = |t: f64| Ok((-0.042 * t).exp());
    let sc = ApoSurf::build(
        &per,
        &[0.9, 1.0, 1.1],
        bf,
        df_fn,
        bv,
        ApoCfg::default().with_beta(0.55),
    )
    .unwrap();
    let kc = sc.average_forward(t2).unwrap();
    let disc = FlatForwardCurve::with_day_counter(as_of, 0.042, dc.clone());
    let mdl = ApoModel::TermFuturesVol {
        decorrelation_beta: 0.55,
    };
    let po = ApoPayoff::default();
    let apo = DatedApo::new(fxs, 1.0, 0.0, kc, 1.0, OptionType::Call, d2, po, None).unwrap();
    let tw = apo.price_turnbull_wakeman(as_of, &dc, &disc, &mdl).unwrap();
    assert!((sc.price_apo_option(t2, kc, true).unwrap() - tw.npv).abs() < 1e-12);

    patch_row_parity(&mut row, max_diff);
    row
}

// ============================================================================
// Suite 4: MtmResetXccyBasisHelper AD-IFT + FX KIKO + FxVolTimeWeighting
// ============================================================================

fn bgk_markov_chain_kiko(opt: &KikoOpt<f64>, n_steps: usize) -> f64 {
    const BGK: f64 = 0.582_597_157_939_010_7;
    let (s, k, bki, bko) = (
        opt.spot,
        opt.strike,
        opt.knock_in_barrier,
        opt.knock_out_barrier,
    );
    let (vol, t) = (opt.volatility, opt.time_to_expiry().unwrap());
    let dt = t / n_steps as f64;
    let rd = -opt.domestic_df.ln() / t;
    let rf = -opt.foreign_df.ln() / t;
    let sd = vol * dt.sqrt();
    let dr = (rd - rf - 0.5 * vol * vol) * dt;
    let sh = BGK * sd;
    let (x0, xkir, xkor) = (s.ln(), bki.ln(), bko.ln());
    let adj = |x: f64, up: bool| if up { x - sh } else { x + sh };
    let (xkie, xkos) = (adj(xkir, bki > s), adj(xkor, bko > s));
    let (xkoki, xkiko) = (adj(xkor, bko > bki), adj(xkir, bki > bko));
    let xmin = x0.min(xkir).min(xkor) - 5.5 * vol * t.sqrt();
    let xmax = x0.max(xkir).max(xkor) + 5.5 * vol * t.sqrt();
    let (ca, cb) = match opt.trigger_style {
        KikoStyle::IndependentKiAndKo => (xkie, xkos),
        KikoStyle::SequentialKiThenKo => (xkie, xkoki),
        KikoStyle::SequentialKoThenKi => (xkos, xkiko),
    };
    let mut cuts = vec![xmin, ca, cb, k.ln(), xmax];
    cuts.sort_by(f64::total_cmp);
    cuts.dedup_by(|a, b| (*a - *b).abs() < 1e-12);
    let (mut nodes, mut reg) = (Vec::new(), Vec::new());
    for w in cuts.windows(2) {
        let (a, b) = (w[0], w[1]);
        let h = [0.005, 0.0025][usize::from(a >= ca.min(cb) - 1e-12 && b <= ca.max(cb) + 1e-12)];
        let ns = (((b - a) / h).ceil() as usize).max(2);
        for j in 0..=ns {
            nodes.push(a + (b - a) * j as f64 / ns as f64);
            reg.push(0.5 * (a + b));
        }
    }
    let nx = nodes.len();
    let sgn = [-1.0, 1.0][usize::from(opt.side == FxOptionSide::Call)];
    let pay: Vec<f64> = nodes
        .iter()
        .map(|&x| (sgn * (x.exp() - k)).max(0.0))
        .collect();
    let mk_row = |xf: f64| -> Vec<(usize, f64)> {
        let (mean, mut d) = (xf + dr, vec![0.0; nx]);
        for i in 0..(nx - 1) {
            let (xl, xr) = (nodes[i], nodes[i + 1]);
            if xr <= xl || xr < mean - 6.0 * sd || xl > mean + 6.0 * sd {
                continue;
            }
            let (zl, zr) = ((xl - mean) / sd, (xr - mean) / sd);
            let p = zr.norm_cdf() - zl.norm_cdf();
            if p > 0.0 {
                let wr = ((sd * (zl.norm_pdf() - zr.norm_pdf()) + (mean - xl) * p) / (xr - xl))
                    .clamp(0.0, p);
                d[i] += p - wr;
                d[i + 1] += wr;
            }
        }
        d[0] += ((xmin - mean) / sd).norm_cdf();
        d[nx - 1] += 1.0 - ((xmax - mean) / sd).norm_cdf();
        d.into_iter()
            .enumerate()
            .filter(|&(_, w)| w > 0.0)
            .collect()
    };
    let rows: Vec<_> = nodes.iter().map(|&x| mk_row(x)).collect();
    let ev = |v: &[f64]| -> Vec<f64> {
        rows.iter()
            .map(|r| r.iter().map(|&(j, w)| w * v[j]).sum())
            .collect()
    };
    let hit = |r: f64, thr: f64, up: bool| (up && r >= thr) || (!up && r <= thr);
    let sel = |c: bool, a: f64, b: f64| if c { a } else { b };
    let (mut v0, mut v1, mut v2) = match opt.trigger_style {
        KikoStyle::SequentialKoThenKi => (pay.clone(), vec![0.0; nx], pay),
        _ => (vec![0.0; nx], pay, vec![]),
    };
    for st in 0..n_steps {
        let (e0, e1) = if st > 0 {
            (ev(&v0), ev(&v1))
        } else {
            (v0.clone(), v1.clone())
        };
        let e2 = matches!(opt.trigger_style, KikoStyle::SequentialKoThenKi)
            .then(|| if st > 0 { ev(&v2) } else { v2.clone() });
        for i in 0..nx {
            match opt.trigger_style {
                KikoStyle::IndependentKiAndKo => {
                    let ko = hit(reg[i], xkos, bko > s);
                    v1[i] = sel(ko, 0.0, e1[i]);
                    v0[i] = sel(ko, 0.0, sel(hit(reg[i], xkie, bki > s), v1[i], e0[i]));
                }
                KikoStyle::SequentialKiThenKo => {
                    v1[i] = sel(hit(reg[i], xkoki, bko > bki), 0.0, e1[i]);
                    v0[i] = sel(hit(reg[i], xkie, bki > s), v1[i], e0[i]);
                }
                KikoStyle::SequentialKoThenKi => {
                    v2[i] = e2.as_ref().unwrap()[i];
                    v1[i] = sel(hit(reg[i], xkiko, bki > bko), v2[i], e1[i]);
                    v0[i] = sel(hit(reg[i], xkos, bko > s), v1[i], e0[i]);
                }
            }
        }
    }
    opt.domestic_df * mk_row(x0).iter().map(|&(j, w)| w * v0[j]).sum::<f64>()
}

struct MtmKikoFx {
    as_of: Date,
    expiry: Date,
    cal: Arc<BitsetCalendar>,
    boot_p0: [f64; 7],
    vw: FxVolTimeWeighting,
    vw_t: [f64; 3],
    vw_s0: [f64; 2],
    bgk_steps: usize,
}

#[derive(Default)]
struct MtmTrace(f64, [f64; 7], f64, [f64; 2], [f64; 3]); // (df25, df_g, vw, vw_g, kiko)

impl MtmTrace {
    fn summary(&self) -> f64 {
        self.0
            + 0.01 * wsum(&self.1, 0.04)
            + self.2
            + 0.1 * (self.3[0] + self.3[1])
            + self.4.iter().sum::<f64>()
    }
}

const KIKO_STYLES: [KikoStyle; 3] = [
    KikoStyle::IndependentKiAndKo,
    KikoStyle::SequentialKiThenKo,
    KikoStyle::SequentialKoThenKi,
];

impl MtmKikoFx {
    fn new(wide: bool) -> Self {
        let (as_of, expiry, dc) = (ymd(2025, 5, 19), ymd(2026, 5, 19), Dc::Act365Fixed);
        let events = BTreeMap::from([(ymd(2025, 6, 18), 3.0), (ymd(2025, 9, 17), 2.5)]);
        let hols = vec![
            (BitsetCalendar::target(), 0.5),
            (BitsetCalendar::us_sofr(), 0.5),
        ];
        let w = [1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0];
        let vw = FxVolTimeWeighting::try_new(as_of, dc.clone(), w, hols, events).unwrap();
        let vw_t = [ymd(2025, 11, 19), ymd(2026, 11, 19), expiry]
            .map(|d| dc.year_fraction(as_of, d, None, None));
        Self {
            as_of,
            expiry,
            cal: Arc::new(BitsetCalendar::target()),
            boot_p0: [-0.0018, -0.0022, -0.0025, -0.0029, 0.042, 0.046, 0.029],
            vw,
            vw_t,
            vw_s0: [0.165, 0.185],
            bgk_steps: if wide { 100 } else { 72 },
        }
    }

    fn boot_dfs<T: Real>(&self, p: [T; 7]) -> (T, T) {
        let empty = BTreeMap::new();
        let dd = FlatForwardCurve::new(self.as_of, p[4]);
        let dp = FlatForwardCurve::new(self.as_of, p[5]);
        let fp = FlatForwardCurve::new(self.as_of, p[6]);
        let mkt = MtmMkt {
            as_of: self.as_of,
            spot_date: self.as_of,
            spot_fx: T::from_f64(1.10),
            domestic_discount: &dd,
            domestic_discount_dc: Dc::Act365Fixed,
            domestic_projection: &dp,
            domestic_projection_dc: Dc::Act365Fixed,
            foreign_xccy_discount: &fp,
            foreign_xccy_discount_dc: Dc::Act365Fixed,
            foreign_projection: &fp,
            foreign_projection_dc: Dc::Act365Fixed,
            fx_fixings: &empty,
            domestic_rate_fixings: &empty,
            foreign_rate_fixings: &empty,
            today_fixing: TodayFixing::Forecast,
            include_settlement_payments: true,
        };
        let lc = MtmLegCfg {
            accrual_dc: Dc::Act360,
            rate_fixing_days: 0,
            rate_fixing_calendar: &self.cal,
            payment_lag_days: 0,
            payment_calendar: &self.cal,
            payment_bdc: Bdc::ModifiedFollowing,
        };
        let mut hs = Vec::with_capacity(4);
        let (p3m, dir, o, z) = (
            Period::Months(3),
            MtmDir::PayForeignReceiveDomestic,
            T::one(),
            T::zero(),
        );
        for (i, y) in [1, 2, 3, 5].into_iter().enumerate() {
            let sb =
                ScheduleBuilder::from_tenor(self.as_of, Period::Years(y), p3m, self.cal.clone())
                    .unwrap();
            let sch = sb.convention(Bdc::ModifiedFollowing).try_build().unwrap();
            let sp = MtmSwapSpec {
                foreign_schedule: &sch,
                foreign_cfg: &lc,
                domestic_schedule: &sch,
                domestic_cfg: &lc,
                fx_fixing_days: 0,
                fx_fixing_calendar: &self.cal,
            };
            let swp = MtmSwap::try_new(dir, o, z, z, &sp).unwrap();
            hs.push(MtmHelper::try_new(swp, MtmSide::ForeignLeg, p[i]).unwrap());
        }
        let c = MtmHelper::bootstrap_foreign_xccy_curve(&hs, &mkt).unwrap();
        (c.discount_factor(2.5), c.discount_factor(1.0))
    }

    fn kiko<T: Real>(&self, style: KikoStyle, ddf: T, fdf: T, vol: T) -> KikoOpt<T> {
        KikoOpt {
            as_of: self.as_of,
            expiry_date: self.expiry,
            day_counter: Dc::Act365Fixed,
            side: FxOptionSide::Call,
            trigger_style: style,
            spot: T::from_f64(1.10),
            strike: T::from_f64(1.11),
            knock_in_barrier: T::from_f64(0.98),
            knock_out_barrier: T::from_f64(1.24),
            domestic_df: ddf,
            foreign_df: fdf,
            volatility: vol,
            notional_foreign: T::one(),
            already_knocked_in: false,
            already_knocked_out: false,
        }
    }

    fn interp_vw<T: Real>(&self, s: [T; 2]) -> T {
        self.vw
            .interpolate_fx_black_vol(self.vw_t[0], s[0], self.vw_t[1], s[1], self.vw_t[2])
            .unwrap()
    }

    fn run_baseline(&self) -> (MtmTrace, f64) {
        let (df25, df1) = self.boot_dfs(self.boot_p0);
        let df_g = central_fd(self.boot_p0, [1e-6; 7], |p| self.boot_dfs(p).0);
        let (vw, vw_g) = (
            self.interp_vw(self.vw_s0),
            central_fd(self.vw_s0, [1e-6; 2], |s| self.interp_vw(s)),
        );
        let ddf = (-self.boot_p0[4] * self.vw_t[2]).exp();
        let kiko = KIKO_STYLES
            .map(|st| bgk_markov_chain_kiko(&self.kiko(st, ddf, df1, vw), self.bgk_steps));
        let tr = MtmTrace(df25, df_g, vw, vw_g, kiko);
        let s = tr.summary();
        (tr, s)
    }

    fn run_sota(&self) -> (MtmTrace, f64) {
        let (df25, df1, df_g) = tape_grad2(16_384, self.boot_p0, |p| self.boot_dfs(p));
        let (vw, vw_g) = tape_grad(1_024, self.vw_s0, |s| self.interp_vw(s));
        let ddf = (-self.boot_p0[4] * self.vw_t[2]).exp();
        let kiko = KIKO_STYLES.map(|st| self.kiko(st, ddf, df1, vw).price().unwrap().price);
        let tr = MtmTrace(df25, df_g, vw, vw_g, kiko);
        let s = tr.summary();
        (tr, s)
    }
}

pub fn benchmark_mtm_reset_xccy_kiko_and_vol_weight_parity_ordered(
    scale: usize,
    reversed: bool,
) -> ComparisonRow {
    let id = "r13_04_mtm_reset_xccy_kiko_and_vol_weight_parity";
    let desc = "MtmResetXccyBasisHelper AD-IFT foreign bootstrap + FxVolTimeWeighting + Strong-Markov inverse-Gaussian DatedFxKikoBarrierOption vs FD re-bootstrap & BGK Markov chain";
    let tol = 5.0e-4;
    let fx = MtmKikoFx::new(scale >= 5);
    let b = || black_box(&fx).run_baseline();
    let s = || black_box(&fx).run_sota();
    let Some((mut row, base, sota)) = bench_pair(id, desc, tol, reversed, b, s) else {
        return zero_sample_row(id, desc, tol);
    };

    let mut max_diff = (sota.0 - base.0).abs();
    assert!(max_diff < 1e-12 && (sota.2 - base.2).abs() < 1e-14);
    for (&sv, &bv) in sota.1.iter().zip(&base.1) {
        assert!((sv - bv).abs() < 1e-7);
        max_diff = max_diff.max((sv - bv).abs());
    }
    for (&sv, &bv) in sota.3.iter().zip(&base.3) {
        assert!((sv - bv).abs() < 1e-8);
        max_diff = max_diff.max((sv - bv).abs());
    }
    for i in 0..3 {
        let d = (sota.4[i] - base.4[i]).abs();
        assert!(d < tol, "Suite 4 KIKO[{i}] diff={d:.3e} >= {tol:.3e}");
        max_diff = max_diff.max(d);
    }

    // Static replication, KIKO/KOKI duality, Dual<1> spot delta, weekend variance flattening
    let df1 = fx.boot_dfs(fx.boot_p0).1;
    let ddf = (-fx.boot_p0[4] * fx.vw_t[2]).exp();
    let c1 = Dual::<1>::from_value;
    let ind = fx.kiko(KIKO_STYLES[0], ddf, df1, sota.2).price().unwrap();
    assert!((ind.price - (ind.single_knock_out_price - ind.double_knock_out_price)).abs() < 1e-13);
    let mut sw = fx.kiko(KIKO_STYLES[2], ddf, df1, sota.2);
    std::mem::swap(&mut sw.knock_in_barrier, &mut sw.knock_out_barrier);
    assert!((sota.4[1] + sw.price().unwrap().price - ind.vanilla_price).abs() < 1e-12);
    let mut kd = fx.kiko(KIKO_STYLES[1], c1(ddf), c1(df1), c1(sota.2));
    kd.spot = Dual::variable(1.10, 0);
    let mut kp = fx.kiko(KIKO_STYLES[1], ddf, df1, sota.2);
    let mut km = kp.clone();
    (kp.spot, km.spot) = (1.10 + 1e-6, 1.10 - 1e-6);
    let fd_delta = (kp.price().unwrap().price - km.price().unwrap().price) / 2e-6;
    assert!((kd.price().unwrap().price.d[0] - fd_delta).abs() < 1e-4);
    assert!(
        (fx.vw.effective_time(ymd(2025, 7, 4)).unwrap()
            - fx.vw.effective_time(ymd(2025, 7, 6)).unwrap())
        .abs()
            < 1e-15
    );

    patch_row_parity(&mut row, max_diff);
    row
}

// ============================================================================
// Suite 5: LGM Callable Bond + KO Swap + Rate Digital + Strike Reset + FVA
// ============================================================================

struct StructuredFx {
    as_of: Date,
    bond_p0: [f64; 8],
    ko_p0: [f64; 5],
    dig_p0: [f64; 5],
    fva_p0: [f64; 5],
    bond_cfg: BondCfg,
    ko_cfg: KoCfg,
    mc_pairs: usize,
}

#[derive(Default)]
struct StructTrace([f64; 7], [f64; 8], [f64; 5], [f64; 5], [f64; 5]); // (primals, oas_g, ko_g, dig_g, fva_g)

impl StructTrace {
    fn summary(&self) -> f64 {
        let p = &self.0;
        let g = self.1.iter().sum::<f64>() + self.2.iter().sum::<f64>();
        p[0] + p[1]
            + 0.01 * (p[2] + p[3] + p[4] + p[5] + p[6] + g)
            + 1e-4 * self.3.iter().sum::<f64>()
            + 1e-3 * self.4.iter().sum::<f64>()
    }
}

impl StructuredFx {
    fn new(wide: bool) -> Self {
        let as_of = ymd(2025, 1, 15);
        let bond_cfg = BondCfg {
            nx: if wide { 10 } else { 8 },
            hermite_order: if wide { 21 } else { 17 },
            credit_steps_per_year: 4,
            smooth_exercise_eps: Some(0.05),
            ..BondCfg::default()
        };
        let ko_cfg = KoCfg {
            nx: if wide { 10 } else { 8 },
            gl_order: if wide { 20 } else { 16 },
            ..KoCfg::default()
        };
        let mut fx = Self {
            as_of,
            bond_p0: [0.038, 0.011, 0.012, 0.40, 0.0, 101.0, 100.5, 100.0],
            ko_p0: [0.035, 0.033, 0.042, 0.011, 0.005],
            dig_p0: [0.036, 0.040, 0.045, -0.35, 0.45],
            fva_p0: [100.0, 0.20, 0.25, 0.23, 0.40],
            bond_cfg,
            ko_cfg,
            mc_pairs: if wide { 12_288 } else { 6_144 },
        };
        let (dc, p) = (Dc::Act365Fixed, fx.bond_p0);
        let (eng, bnd, curve, cr) = fx.bond_ctx(p);
        fx.bond_p0[4] = eng
            .price(&bnd, as_of, &curve, &dc, 0.0085, Some(&cr), p[3])
            .unwrap()
            .clean_npv;
        fx
    }

    fn bond_ctx<T: Real>(
        &self,
        p: [T; 8],
    ) -> (
        BondEng<T>,
        BondSpec<T>,
        FlatForwardCurve<T>,
        BondCreditCurve<T>,
    ) {
        let dc = Dc::Act365Fixed;
        let curve = FlatForwardCurve::with_day_counter(self.as_of, p[0], dc.clone());
        let cr = BondCreditCurve::FlatHazardRate {
            reference_date: self.as_of,
            hazard_rate: p[2],
            day_counter: dc,
        };
        let eng = BondEng::from_hull_white(T::from_f64(0.03), p[1], self.bond_cfg).unwrap();
        (eng, self.bond([p[5], p[6], p[7]]), curve, cr)
    }

    fn bond<T: Real>(&self, ks: [T; 3]) -> BondSpec<T> {
        let evs = [ymd(2026, 10, 1), ymd(2027, 10, 1), ymd(2028, 10, 1)]
            .iter()
            .zip(ks)
            .map(|(&dt, k)| BondEvent::bermudan_call(dt, BondQuote::Clean(k)))
            .collect();
        let cal = Arc::new(BitsetCalendar::null_calendar());
        BondSpec::from_fixed_schedule(
            ymd(2024, 10, 1),
            ymd(2029, 10, 1),
            T::from_f64(100.0),
            T::from_f64(0.055),
            Frequency::Semiannual,
            cal,
            Bdc::Unadjusted,
            Dc::Act365Fixed,
            evs,
        )
        .unwrap()
    }

    fn solve_oas<T: Real>(&self, p: [T; 8]) -> T {
        let (dc, q) = (Dc::Act365Fixed, BondQuote::Clean(p[4]));
        let (eng, bnd, curve, cr) = self.bond_ctx(p);
        solve_implied_bond_spread(
            &eng,
            &bnd,
            self.as_of,
            &curve,
            &dc,
            Some(&cr),
            p[3],
            q,
            (-0.15, 0.30),
        )
        .unwrap()
    }

    fn make_ko_swap<T: Real>(&self, strike: T, specs: Vec<KoSpec<T>>) -> KoSwap<T> {
        let (dc, cal) = (Dc::Act365Fixed, BitsetCalendar::null_calendar());
        let (st, mt) = (ymd(2026, 1, 15), ymd(2030, 1, 15));
        let (p1y, p6m) = (Period::Years(1), Period::Months(6));
        KoSwap::vanilla(
            SwapType::Payer,
            T::one(),
            st,
            mt,
            strike,
            p1y,
            p6m,
            &dc,
            &dc,
            &cal,
            Bdc::Unadjusted,
            T::zero(),
            0,
            specs,
        )
        .unwrap()
    }

    fn price_ko<T: Real>(&self, p: [T; 5]) -> T {
        let dc = Dc::Act365Fixed;
        let curve = FlatForwardCurve::with_day_counter(self.as_of, p[0], dc.clone());
        let lgm = Lgm1f::from_hull_white_constant(T::from_f64(0.03), p[3]).unwrap();
        let specs = [ymd(2026, 1, 15), ymd(2027, 1, 15), ymd(2028, 1, 15)]
            .iter()
            .map(|&dt| KoSpec {
                observation_date: dt,
                barrier: p[2],
                direction: KoDir::UpAndOut,
                observable: KoObs::RemainingSwapRate,
                rebate: Some(p[4]),
            })
            .collect();
        self.make_ko_swap(p[1], specs)
            .price_lgm1f(self.as_of, &lgm, &curve, &curve, &dc, &self.ko_cfg)
            .unwrap()
            .npv
    }

    fn price_dig<T: Real>(&self, p: [T; 5], use_cs: bool) -> T {
        let (dc, cal) = (Dc::Act365Fixed, BitsetCalendar::null_calendar());
        let curve = FlatForwardCurve::with_day_counter(self.as_of, p[0], dc.clone());
        let model = DigModel::ShiftedLognormal {
            shift: T::from_f64(0.02),
        };
        let smile = DigSmile::ShiftedSabr {
            alpha: p[2],
            beta: T::from_f64(0.5),
            rho: p[3],
            nu: p[4],
        };
        let eng = DigEng::new(model, smile, 1e-4).unwrap();
        let (st, mt) = (ymd(2027, 1, 15), ymd(2032, 1, 15));
        let (p1y, p6m) = (Period::Years(1), Period::Months(6));
        let kd = DigKind::AssetOrNothingCall;
        let se = DigSettle::CashIrrAnnuity;
        let n = T::from_f64(100.0);
        let opt = DigOpt::swaption_digital(
            kd,
            p[1],
            n,
            true,
            st,
            st,
            st,
            mt,
            p1y,
            p6m,
            &dc,
            &dc,
            &cal,
            Bdc::Unadjusted,
            se,
        )
        .unwrap();
        let res = if use_cs {
            eng.price_via_call_spread(&opt, self.as_of, &curve, &curve, &dc, 1e-5)
        } else {
            eng.price(&opt, self.as_of, &curve, &curve, &dc)
        };
        res.unwrap().npv
    }

    fn eq_mkt<T: Real>(&self, r: T, q: T, vol: T) -> DatedEquityMarket<T> {
        let (dc, hor) = (Dc::Act365Fixed, self.as_of.add_days(400));
        let t = dc.year_fraction(self.as_of, hor, None, None);
        let mk = |x| {
            EquityDiscountCurve::from_log_discounts(self.as_of, dc.clone(), vec![(hor, x)]).unwrap()
        };
        let (rf, cy) = (mk(-r * t), mk(-q * t));
        let variance =
            EquityVarianceCurve::new(self.as_of, dc, vec![(hor, vol * vol * t)]).unwrap();
        DatedEquityMarket {
            risk_free: rf,
            carry: cy,
            variance,
        }
    }

    fn price_fva<T: Real>(&self, p: [T; 5]) -> (T, T) {
        let eq = self.eq_mkt(T::from_f64(0.04), T::from_f64(0.018), p[2]);
        let (fs, fe) = (self.as_of.add_days(180), self.as_of.add_days(365));
        let vi = FvaVolInput::SpotVols {
            vol_start: p[1],
            vol_expiry: p[2],
        };
        let mkt = FvaMarket {
            as_of: self.as_of,
            day_counter: Dc::Act365Fixed,
            spot: p[0],
            discount_curve: &eq.risk_free,
            carry_curve: &eq.carry,
            vol_input: vi,
        };
        let (pos, fb, o) = (FvaPosition::Long, FvaStrikeBasis::Forward, T::one());
        let mk = |st, notl| Fva::new(pos, st, fb, fs, fe, fe, o, p[3], notl).unwrap();
        let s = mk(FvaStyle::ForwardStraddlePriceDiff, o)
            .price(&mkt)
            .unwrap()
            .npv;
        let fv = mk(FvaStyle::ForwardVolDiff, T::from_f64(100.0))
            .with_convexity_vol_of_vol(p[4])
            .unwrap();
        (s, fv.price(&mkt).unwrap().npv)
    }

    fn make_reset(&self, resets: Vec<Date>) -> StrikeReset<f64> {
        let (exp, dir) = (
            self.as_of.add_days(365),
            StrikeResetDirection::MinimumStrike,
        );
        StrikeReset::new(OptionType::Call, dir, 102.0, 1.0, resets, exp, exp).unwrap()
    }

    fn run_baseline(&self) -> (StructTrace, f64) {
        let oas = self.solve_oas(self.bond_p0);
        let bh = [1e-5, 1e-5, 1e-5, 1e-5, 1e-3, 1e-3, 1e-3, 1e-3];
        let oas_g = central_fd(self.bond_p0, bh, |p| self.solve_oas(p));
        let ko = self.price_ko(self.ko_p0);
        let ko_g = central_fd(self.ko_p0, [1e-5; 5], |p| self.price_ko(p));
        let dig = self.price_dig(self.dig_p0, true);
        let dig_g = central_fd(self.dig_p0, [1e-5; 5], |p| self.price_dig(p, true));

        let eq = self.eq_mkt(0.045, 0.015, 0.25);
        let dates = [90, 180, 270, 365].map(|d| self.as_of.add_days(d));
        let dfe = eq
            .risk_free
            .relative_discount(self.as_of, dates[3])
            .unwrap();
        let (mut prev, mut dr, mut sg) = (self.as_of, [0.0; 4], [0.0; 4]);
        for (k, &dt) in dates.iter().enumerate() {
            let dv = eq.variance.variance_increment(prev, dt).unwrap();
            let lc = eq.carry.log_discount_change(prev, dt).unwrap()
                - eq.risk_free.log_discount_change(prev, dt).unwrap();
            (dr[k], sg[k], prev) = (lc - 0.5 * dv, dv.sqrt(), dt);
        }
        let (mut sobol, mut z, mut a1, mut a3) = (SobolGenerator::new(4), [0.0; 4], 0.0, 0.0);
        for _ in 0..self.mc_pairs {
            sobol.try_next_normal_point(&mut z).unwrap();
            for &sgn in &[1.0_f64, -1.0] {
                let (mut s, mut k1, mut k3) = (100.0_f64, 102.0_f64, 102.0_f64);
                for st in 0..4 {
                    s *= (dr[st] + sg[st] * sgn * z[st]).exp();
                    if st == 1 {
                        k1 = k1.min(s);
                    }
                    if st < 3 {
                        k3 = k3.min(s);
                    }
                }
                a1 += 0.5 * dfe * (s - k1).max(0.0);
                a3 += 0.5 * dfe * (s - k3).max(0.0);
            }
        }
        let imc = 1.0 / self.mc_pairs as f64;
        let (fs, fv) = self.price_fva(self.fva_p0);
        let fva_g = central_fd(self.fva_p0, [1e-3, 1e-5, 1e-5, 1e-5, 1e-5], |p| {
            let (s, v) = self.price_fva(p);
            s + v
        });
        let tr = StructTrace(
            [oas, ko, dig, a1 * imc, a3 * imc, fs, fv],
            oas_g,
            ko_g,
            dig_g,
            fva_g,
        );
        let s = tr.summary();
        (tr, s)
    }

    fn run_sota(&self, rgrid: &StrikeResetGridConfig) -> (StructTrace, f64) {
        // Each instrument depends on at most eight inputs. Forward mode avoids
        // recording every quadrature and rollback operation on a reverse tape.
        fn seed<const N: usize>(p: [f64; N]) -> [Dual<N>; N] {
            std::array::from_fn(|i| Dual::variable(p[i], i))
        }
        let oas = self.solve_oas(seed(self.bond_p0));
        let ko = self.price_ko(seed(self.ko_p0));
        let dig = self.price_dig(seed(self.dig_p0), false);
        let eq = self.eq_mkt(0.045, 0.015, 0.25);
        let rs = [90, 180, 270].map(|d| self.as_of.add_days(d));
        let r1 = self
            .make_reset(vec![rs[1]])
            .price_analytic_single_reset(self.as_of, 100.0, &[], &eq)
            .unwrap()
            .price;
        let r3 = self
            .make_reset(rs.to_vec())
            .price_markov_quadrature(self.as_of, 100.0, &[], &eq, rgrid)
            .unwrap()
            .price;
        let (fs, fv) = self.price_fva(seed(self.fva_p0));
        let tr = StructTrace(
            [oas.val, ko.val, dig.val, r1, r3, fs.val, fv.val],
            oas.d,
            ko.d,
            dig.d,
            (fs + fv).d,
        );
        let s = tr.summary();
        (tr, s)
    }
}

pub fn benchmark_lgm_callable_ko_swap_digital_and_worstof_fva_parity_ordered(
    scale: usize,
    reversed: bool,
) -> ComparisonRow {
    let id = "r13_05_lgm_callable_ko_swap_digital_and_worstof_fva_parity";
    let desc = "NumericLgmCallableBondEngine + solve_implied_bond_spread IFT + DatedKnockOutSwap + RateDigitalCallSpreadEngine + DatedStrikeResettableOption + DatedForwardVolatilityAgreement vs FD / call-spread / Sobol MC";
    let tol = 3.0e-3;
    let fx = StructuredFx::new(scale >= 5);
    let rgrid = StrikeResetGridConfig::default();
    let b = || black_box(&fx).run_baseline();
    let s = || black_box(&fx).run_sota(&rgrid);
    let Some((mut row, base, sota)) = bench_pair(id, desc, tol, reversed, b, s) else {
        return zero_sample_row(id, desc, tol);
    };

    assert!((sota.0[0] - 0.0085).abs() < 1e-11 && (sota.0[0] - base.0[0]).abs() < 1e-12);
    assert!(
        (sota.0[1] - base.0[1]).abs() < 1e-12
            && (sota.0[5] - base.0[5]).abs() < 1e-12
            && (sota.0[6] - base.0[6]).abs() < 1e-12
    );
    let mut max_diff = max_rel_diff(&sota.1, &base.1, 5e-4, "Suite 5 OAS");
    max_diff = max_diff.max(max_rel_diff(&sota.2, &base.2, 5e-4, "Suite 5 KO"));
    max_diff = max_diff.max(max_rel_diff(&sota.3, &base.3, 2e-3, "Suite 5 Digital"));
    max_diff = max_diff.max(max_rel_diff(&sota.4, &base.4, 5e-5, "Suite 5 FVA"));

    let dig_r = (sota.0[2] - base.0[2]).abs() / base.0[2].abs().max(1.0);
    let r1_r = (sota.0[3] - base.0[3]).abs() / 100.0;
    let r3_r = (sota.0[4] - base.0[4]).abs() / 100.0;
    assert!(dig_r < 5e-4 && r1_r < tol && r3_r < tol && sota.0[4] > sota.0[3]);
    max_diff = max_diff.max(dig_r).max(r1_r).max(r3_r);

    // Single-date KO swap vs exact Jamshidian LGM1F European swaption (< 1e-9)
    let (dc, st) = (Dc::Act365Fixed, ymd(2026, 1, 15));
    let sc_c = FlatForwardCurve::with_day_counter(fx.as_of, 0.035, dc.clone());
    let sc_l = Lgm1f::from_hull_white_constant(0.03, 0.011).unwrap();
    let spec = vec![KoSpec {
        observation_date: st,
        barrier: 0.035,
        direction: KoDir::DownAndOut,
        observable: KoObs::RemainingSwapRate,
        rebate: None,
    }];
    let sc_ko = fx
        .make_ko_swap(0.035, spec)
        .price_lgm1f(fx.as_of, &sc_l, &sc_c, &sc_c, &dc, &KoCfg::default())
        .unwrap();
    let t_exp = dc.year_fraction(fx.as_of, st, None, None);
    let ds = [
        st,
        ymd(2027, 1, 15),
        ymd(2028, 1, 15),
        ymd(2029, 1, 15),
        ymd(2030, 1, 15),
    ];
    let pay_t: Vec<f64> = ds[1..]
        .iter()
        .map(|&dt| dc.year_fraction(fx.as_of, dt, None, None))
        .collect();
    let acc: Vec<f64> = ds
        .windows(2)
        .map(|w| dc.year_fraction(w[0], w[1], None, None))
        .collect();
    let jam = price_lgm1f_european_swaption(&sc_l, &sc_c, t_exp, t_exp, &pay_t, &acc, 0.035, true)
        .unwrap();
    assert!((sc_ko.npv - jam).abs() < 1e-9);

    patch_row_parity(&mut row, max_diff);
    row
}

def_ordered_forwarders! {
    benchmark_cam_implied_ts_lgm_eq_and_dejd_parity => benchmark_cam_implied_ts_lgm_eq_and_dejd_parity_ordered,
    benchmark_pathwise_dynamic_simm_smrc_and_multistate_parity => benchmark_pathwise_dynamic_simm_smrc_and_multistate_parity_ordered,
    benchmark_option_stripper_apo_surface_and_basis_curve_parity => benchmark_option_stripper_apo_surface_and_basis_curve_parity_ordered,
    benchmark_mtm_reset_xccy_kiko_and_vol_weight_parity => benchmark_mtm_reset_xccy_kiko_and_vol_weight_parity_ordered,
    benchmark_lgm_callable_ko_swap_digital_and_worstof_fva_parity => benchmark_lgm_callable_ko_swap_digital_and_worstof_fva_parity_ordered,
}
