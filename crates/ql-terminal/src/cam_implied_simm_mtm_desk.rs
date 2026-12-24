//! Cross-Asset Implied Term Structures, Dynamic SIMM v2.8 & SMRC, Option Stripper & APO-Basis,
//! MtM-Reset XCCY & FX KIKO, LGM Risky Callable Bond & Knock-Out Swap, and Worst-Of & FVA Desk.
//!
//! Synthesizes all six Stage-2 institutional pipelines into a deterministic,
//! scenario-sensitive, headless-printable workstation ([`CamImpliedSimmMtmDesk`] /
//! [`CamImpliedSimmMtmSnapshot`]) powering Tab `#153`.

use crate::prelude::*;
use crate::{ScenarioKind, finite_clamp};
use std::collections::BTreeMap;
use std::error::Error;
use std::fmt::{self, Write as _};
use std::sync::Arc;

/// Default valuation date `2026-02-02` (infallible epoch day count).
const DEFAULT_REF_DATE: Date = Date::from_days(20_486);
const RESET_ORDER_TOL: f64 = 1e-6;

/// Error type for [`CamImpliedSimmMtmDesk`] and [`CamImpliedSimmMtmSnapshot`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CamImpliedSimmMtmError(pub String);

impl CamImpliedSimmMtmError {
    pub fn new(message: impl Into<String>) -> Self {
        Self(message.into())
    }
    pub fn message(&self) -> &str {
        &self.0
    }
}
impl fmt::Display for CamImpliedSimmMtmError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}
impl Error for CamImpliedSimmMtmError {}

macro_rules! impl_from_err {
    ($($ty:ty);* $(;)?) => {
        $(impl From<$ty> for CamImpliedSimmMtmError {
            fn from(e: $ty) -> Self { Self(e.to_string()) }
        })*
    };
}
impl_from_err!(
    String; &'static str; CrossAssetError; DejdError; DynamicSimmCrifError; CrifSimmError;
    SaCvaError; SmrcMultiStateError; MultiCurvePortfolioError; OptionSurfaceStripperError;
    CommoditySurfaceBasisError; MtmResetXccyError; FxKikoError; FxVolTimeWeightingError;
    LgmCallableBondError; KnockOutAndDigitalError; WorstOfResettableFvaError;
    DatedEquityMarketError; VolError; TimeError; MathError;
);

type DeskResult<T> = Result<T, CamImpliedSimmMtmError>;

fn ensure(ok: bool, msg: &'static str) -> DeskResult<()> {
    if ok { Ok(()) } else { Err(msg.into()) }
}
macro_rules! all_ok { ($($c:expr);+ $(;)?) => { true $(&& ($c))+ }; }
macro_rules! all_fin { ($($x:expr);+ $(;)?) => { true $(&& $x.is_finite())+ }; }
macro_rules! all_nn { ($($x:expr);+ $(;)?) => { true $(&& $x.is_finite() && $x >= 0.0)+ }; }

/// Pipeline 1 summary: CAM implied term structures, LGM-EQ cross-currency modes, and DEJD.
#[derive(Clone, Debug, PartialEq)]
pub struct CamImpliedLgmEqDejdSummary {
    pub t0_df_recovery_error: f64,
    pub t0_swap_par_rate_2y: f64,
    pub swaption_normal_vol_1y2y: f64,
    pub swaption_shifted_ln_vol_1y2y: f64,
    pub cam_implied_fx_vol_1y: f64,
    pub cam_implied_fx_spot_vol: f64,
    pub cam_implied_eq_vol_1y: f64,
    pub cam_implied_eq_spot_vol: f64,
    pub lgm_eq_native: CrossAssetLgmEqValuation<f64>,
    pub lgm_eq_composite: CrossAssetLgmEqValuation<f64>,
    pub lgm_eq_quanto: CrossAssetLgmEqValuation<f64>,
    pub lgm_eq_pcp_max_error: f64,
    pub dejd_survival_1y: f64,
    pub dejd_mass_conservation_error: f64,
    pub dejd_atm_call_fp: f64,
    pub dejd_atm_call_pde: f64,
    pub dejd_pde_fp_diff: f64,
    pub dejd_atm_iv_1y: f64,
    pub dejd_otm_put_iv_1y: f64,
    pub dejd_otm_call_iv_1y: f64,
    pub dejd_credit_equity_skew: f64,
}

/// Pipeline 2 summary: Pathwise Dynamic SIMM v2.8, CRIF/SA-CVA, SMRC capital, and Multi-State NPV.
#[derive(Clone, Debug, PartialEq)]
pub struct DynamicSimmSmrcMultiStateSummary {
    pub exposure_times: Vec<f64>,
    pub simm_call: PathwiseDynamicSimmReport<f64>,
    pub simm_post: PathwiseDynamicSimmReport<f64>,
    pub t0_crif_simm_agreement_error: f64,
    pub generated_crif_count: usize,
    pub sa_cva_total: f64,
    pub sa_cva_delta: f64,
    pub sa_cva_vega: f64,
    pub smrc_report: SmrcCapitalReport<f64>,
    pub smrc_conservation_error: f64,
    pub multistate_uncoll: MultiStateHorizonReport<f64>,
    pub multistate_csa: MultiStateHorizonReport<f64>,
    pub multistate_euler_max_error: f64,
}

/// Pipeline 3 summary: Option surface stripper, commodity APO vol surface, and basis curves.
#[derive(Clone, Debug, PartialEq)]
pub struct OptionStripperCommodityApoBasisSummary {
    pub expiries: Vec<f64>,
    pub num_strikes: usize,
    pub stripped_atm_vol_1y: f64,
    pub stripped_max_vol_error: f64,
    pub stripped_max_fwd_error: f64,
    pub stripped_max_df_error: f64,
    pub apo_n1_recovery_error: f64,
    pub apo_atm_vol_1y: f64,
    pub apo_call_price_1y: f64,
    pub apo_vol_reduction_ratio: f64,
    pub base_forward_1y: f64,
    pub basis_point_spread_1y: f64,
    pub basis_outright_price_1y: f64,
    pub avg_basis_outright_price_1y: f64,
    pub avg_basis_max_reprice_error: f64,
    pub avg_basis_roundtrip_error: f64,
}

/// Pipeline 4 summary: MtM-Reset XCCY basis bootstrap/swap, FX KIKO duality, and FX vol weighting.
#[derive(Clone, Debug, PartialEq)]
pub struct MtmXccyFxKikoVolWeightSummary {
    pub bootstrapped_pillars: usize,
    pub helper_max_npv_residual: f64,
    pub foreign_xccy_df_2y: f64,
    pub mtm_swap: MtmResetXccyValuation<f64>,
    pub mtm_leg_decomp_error: f64,
    pub mtm_fair_spread_roundtrip_error: f64,
    pub kiko_independent: FxKikoValuation<f64>,
    pub kiko_seq_ki_ko: FxKikoValuation<f64>,
    pub kiko_seq_ko_ki: FxKikoValuation<f64>,
    pub kiko_static_rep_error: f64,
    pub kiko_koki_duality_error: f64,
    pub fx_vol_friday: f64,
    pub fx_vol_sunday: f64,
    pub fx_weekend_var_flat_error: f64,
    pub fx_event_variance_ratio: f64,
}

/// Pipeline 5 summary: Numeric 1F LGM risky callable bond, bond basket, KO swap, and rate digitals.
#[derive(Clone, Debug, PartialEq)]
pub struct LgmCallableBasketKoDigitalSummary {
    pub plain_bond: LgmCallableBondValuation<f64>,
    pub callable_bond: LgmCallableBondValuation<f64>,
    pub putable_bond: LgmCallableBondValuation<f64>,
    pub callable_implied_spread: f64,
    pub implied_spread_roundtrip_error: f64,
    pub bond_basket: BondBasketValuation<f64>,
    pub basket_jtd_conservation_error: f64,
    pub knockout_swap_bermudan: KnockOutSwapValuation<f64>,
    pub knockout_partition_npv_error: f64,
    pub knockout_partition_surv_error: f64,
    pub rate_digital_ibor_call: RateDigitalValuation<f64>,
    pub rate_digital_ibor_put: RateDigitalValuation<f64>,
    pub rate_digital_swaption: RateDigitalValuation<f64>,
    pub rate_digital_call_spread_diff: f64,
    pub rate_digital_con_parity_error: f64,
}

/// Pipeline 6 summary: Worst-of autocallable swap, strike-resettable option, FVA, and auto-delta-hedge.
#[derive(Clone, Debug, PartialEq)]
pub struct WorstOfResettableFvaAutoHedgeSummary {
    pub worstof_swap: WorstOfBasketSwapValuation<f64>,
    pub worstof_decomp_error: f64,
    pub worstof_total_autocall_prob: f64,
    pub strike_reset_single_analytic: StrikeResettableValuation<f64>,
    pub strike_reset_single_quad_diff: f64,
    pub strike_reset_multi: StrikeResettableValuation<f64>,
    pub fva_straddle: FvaValuation<f64>,
    pub fva_vol_diff: FvaValuation<f64>,
    pub fva_roundtrip_error: f64,
    pub auto_hedge: AutoDeltaHedgedReport<f64>,
    pub auto_hedge_expected_pnl: f64,
    pub auto_hedge_step_pnl_conservation_error: f64,
}

/// Immutable, validated snapshot of the [`CamImpliedSimmMtmDesk`] 6-pipeline evaluation.
#[derive(Clone, Debug, PartialEq)]
pub struct CamImpliedSimmMtmSnapshot {
    ref_date: Date,
    scenario: ScenarioKind,
    cam_implied_lgm_eq_dejd: CamImpliedLgmEqDejdSummary,
    dyn_simm_smrc_multistate: DynamicSimmSmrcMultiStateSummary,
    stripper_apo_basis: OptionStripperCommodityApoBasisSummary,
    mtm_xccy_kiko_vol: MtmXccyFxKikoVolWeightSummary,
    lgm_callable_ko_digital: LgmCallableBasketKoDigitalSummary,
    worstof_reset_fva_hedge: WorstOfResettableFvaAutoHedgeSummary,
    composite_live_metric: f64,
}

macro_rules! getters {
    (copy: [$($cn:ident : $ct:ty);* $(;)?], ref: [$($rn:ident : $rt:ty);* $(;)?]) => {
        $(pub fn $cn(&self) -> $ct { self.$cn })*
        $(pub fn $rn(&self) -> &$rt { &self.$rn })*
    };
}

impl CamImpliedSimmMtmSnapshot {
    getters!(
        copy: [ref_date: Date; scenario: ScenarioKind; composite_live_metric: f64],
        ref: [
            cam_implied_lgm_eq_dejd: CamImpliedLgmEqDejdSummary;
            dyn_simm_smrc_multistate: DynamicSimmSmrcMultiStateSummary;
            stripper_apo_basis: OptionStripperCommodityApoBasisSummary;
            mtm_xccy_kiko_vol: MtmXccyFxKikoVolWeightSummary;
            lgm_callable_ko_digital: LgmCallableBasketKoDigitalSummary;
            worstof_reset_fva_hedge: WorstOfResettableFvaAutoHedgeSummary;
        ]
    );

    /// Verify all numerical, parity, duality, conservation, and ordering invariants.
    pub fn validate(&self) -> Result<(), CamImpliedSimmMtmError> {
        let p1 = &self.cam_implied_lgm_eq_dejd;
        let p2 = &self.dyn_simm_smrc_multistate;
        let p3 = &self.stripper_apo_basis;
        let p4 = &self.mtm_xccy_kiko_vol;
        let p5 = &self.lgm_callable_ko_digital;
        let p6 = &self.worstof_reset_fva_hedge;
        ensure(
            all_ok!(
                all_fin!(p1.t0_df_recovery_error; p1.t0_swap_par_rate_2y; p1.swaption_normal_vol_1y2y;
                    p1.swaption_shifted_ln_vol_1y2y; p1.cam_implied_fx_vol_1y; p1.cam_implied_fx_spot_vol;
                    p1.cam_implied_eq_vol_1y; p1.cam_implied_eq_spot_vol; p1.lgm_eq_native.price;
                    p1.lgm_eq_composite.price; p1.lgm_eq_quanto.price; p1.lgm_eq_quanto.quanto_adjustment;
                    p1.lgm_eq_pcp_max_error; p1.dejd_survival_1y; p1.dejd_mass_conservation_error;
                    p1.dejd_atm_call_fp; p1.dejd_atm_call_pde; p1.dejd_pde_fp_diff; p1.dejd_atm_iv_1y;
                    p1.dejd_otm_put_iv_1y; p1.dejd_otm_call_iv_1y; p1.dejd_credit_equity_skew);
                p1.t0_df_recovery_error <= 1e-12; p1.swaption_normal_vol_1y2y > 0.0;
                p1.swaption_shifted_ln_vol_1y2y > 0.0; p1.cam_implied_fx_vol_1y > 0.0; p1.cam_implied_eq_vol_1y > 0.0;
                p1.lgm_eq_native.price > 0.0; p1.lgm_eq_composite.price > 0.0; p1.lgm_eq_quanto.price > 0.0;
                p1.lgm_eq_pcp_max_error <= 1e-9; (0.0..1.0).contains(&p1.dejd_survival_1y);
                p1.dejd_mass_conservation_error <= 1e-11; p1.dejd_pde_fp_diff <= 0.15; p1.dejd_credit_equity_skew > 0.0;
            ),
            "Pipeline 1 (CAM Implied TS / LGM-EQ / DEJD) invariants failed",
        )?;
        let (sc, sp) = (&p2.simm_call, &p2.simm_post);
        let (mu, mc) = (&p2.multistate_uncoll, &p2.multistate_csa);
        ensure(
            all_ok!(
                !p2.exposure_times.is_empty(); p2.exposure_times.windows(2).all(|w| w[1] > w[0]);
                sc.version == SimmVersion::V2_8; sp.version == SimmVersion::V2_8;
                all_nn!(sc.mva; sp.mva; sc.peak_expected_im; sc.peak_quantile_im; p2.t0_crif_simm_agreement_error;
                    p2.sa_cva_total; p2.sa_cva_delta; p2.sa_cva_vega; p2.smrc_report.total_capital;
                    p2.smrc_report.total_rwa; p2.smrc_conservation_error; p2.multistate_euler_max_error);
                sc.mva > sp.mva; sc.peak_quantile_im + 1e-12 * (1.0 + sc.peak_expected_im) >= sc.peak_expected_im;
                p2.t0_crif_simm_agreement_error <= 1e-9 * (1.0 + sc.expected_im[0]);
                p2.generated_crif_count > 0; p2.sa_cva_total > 0.0; p2.smrc_report.total_capital > 0.0;
                p2.smrc_report.total_capital < p2.smrc_report.total_gross_charge;
                p2.smrc_conservation_error <= 1e-8 * (1.0 + p2.smrc_report.total_rwa);
                mu.sum_netting_set_expected_shortfall + 1e-9 >= mu.sum_netting_set_var;
                mc.sum_netting_set_expected_shortfall < mu.sum_netting_set_expected_shortfall;
                p2.multistate_euler_max_error <= 1e-8 * (1.0 + mu.sum_netting_set_expected_shortfall.abs());
            ),
            "Pipeline 2 (Dynamic SIMM v2.8 / SA-CVA / SMRC / Multi-State NPV) invariants failed",
        )?;
        ensure(
            all_ok!(
                p3.expiries.len() >= 3; p3.num_strikes >= 5;
                all_fin!(p3.stripped_atm_vol_1y; p3.stripped_max_vol_error; p3.stripped_max_fwd_error;
                    p3.stripped_max_df_error; p3.apo_n1_recovery_error; p3.apo_atm_vol_1y; p3.apo_call_price_1y;
                    p3.apo_vol_reduction_ratio; p3.base_forward_1y; p3.basis_point_spread_1y;
                    p3.basis_outright_price_1y; p3.avg_basis_outright_price_1y; p3.avg_basis_max_reprice_error;
                    p3.avg_basis_roundtrip_error);
                p3.stripped_max_vol_error <= 1e-10; p3.stripped_max_fwd_error <= 1e-9; p3.stripped_max_df_error <= 1e-10;
                p3.apo_n1_recovery_error <= 1e-10; p3.apo_atm_vol_1y > 0.0; p3.apo_atm_vol_1y < p3.stripped_atm_vol_1y;
                p3.apo_call_price_1y > 0.0; p3.basis_outright_price_1y > 0.0; p3.avg_basis_outright_price_1y > 0.0;
                p3.avg_basis_max_reprice_error <= 1e-10; p3.avg_basis_roundtrip_error <= 1e-10;
            ),
            "Pipeline 3 (Option Stripper / Commodity APO Surface / Basis Curves) invariants failed",
        )?;
        ensure(
            all_ok!(
                p4.bootstrapped_pillars >= 4;
                all_fin!(p4.helper_max_npv_residual; p4.foreign_xccy_df_2y; p4.mtm_swap.npv_domestic;
                    p4.mtm_leg_decomp_error; p4.mtm_fair_spread_roundtrip_error; p4.kiko_independent.price;
                    p4.kiko_seq_ki_ko.price; p4.kiko_seq_ko_ki.price; p4.kiko_static_rep_error;
                    p4.kiko_koki_duality_error; p4.fx_vol_friday; p4.fx_vol_sunday;
                    p4.fx_weekend_var_flat_error; p4.fx_event_variance_ratio);
                p4.helper_max_npv_residual <= 1e-10; p4.foreign_xccy_df_2y > 0.0 && p4.foreign_xccy_df_2y < 1.5;
                p4.mtm_leg_decomp_error <= 1e-7 * (1.0 + p4.mtm_swap.npv_domestic.abs());
                p4.mtm_fair_spread_roundtrip_error <= 1e-6; p4.kiko_independent.price >= 0.0;
                p4.kiko_independent.price <= p4.kiko_seq_ki_ko.price + 1e-11;
                p4.kiko_seq_ki_ko.price <= p4.kiko_independent.vanilla_price + 1e-11;
                p4.kiko_static_rep_error <= 1e-10; p4.kiko_koki_duality_error <= 1e-10;
                p4.fx_vol_sunday < p4.fx_vol_friday; p4.fx_weekend_var_flat_error <= 1e-12;
                (p4.fx_event_variance_ratio - 4.0).abs() <= 1e-9;
            ),
            "Pipeline 4 (MtM-Reset XCCY / FX KIKO / Time-Weighted FX Vol) invariants failed",
        )?;
        ensure(
            all_ok!(
                all_fin!(p5.plain_bond.dirty_npv; p5.callable_bond.dirty_npv; p5.putable_bond.dirty_npv;
                    p5.callable_implied_spread; p5.implied_spread_roundtrip_error; p5.bond_basket.dirty_npv;
                    p5.bond_basket.spread_dv01; p5.bond_basket.total_jtd; p5.basket_jtd_conservation_error;
                    p5.knockout_swap_bermudan.npv; p5.knockout_swap_bermudan.survival_probability;
                    p5.knockout_partition_npv_error; p5.knockout_partition_surv_error; p5.rate_digital_ibor_call.npv;
                    p5.rate_digital_ibor_put.npv; p5.rate_digital_swaption.npv; p5.rate_digital_call_spread_diff;
                    p5.rate_digital_con_parity_error);
                p5.putable_bond.dirty_npv > p5.plain_bond.dirty_npv; p5.plain_bond.dirty_npv > p5.callable_bond.dirty_npv;
                p5.callable_bond.embedded_option_value < 0.0; p5.implied_spread_roundtrip_error <= 1e-9;
                p5.bond_basket.dirty_npv > 0.0 && p5.bond_basket.spread_dv01 > 0.0;
                p5.basket_jtd_conservation_error <= 1e-8 * (1.0 + p5.bond_basket.total_jtd.abs());
                (0.0..=1.0).contains(&p5.knockout_swap_bermudan.survival_probability);
                p5.knockout_partition_npv_error <= 1e-5 * (1.0 + p5.knockout_swap_bermudan.vanilla_swap_npv.abs());
                p5.knockout_partition_surv_error <= 1e-7;
                p5.rate_digital_ibor_call.npv > 0.0 && p5.rate_digital_ibor_put.npv > 0.0;
                p5.rate_digital_call_spread_diff <= 1e-2 * (1.0 + p5.rate_digital_ibor_call.npv.abs());
                p5.rate_digital_con_parity_error <= 1e-4;
            ),
            "Pipeline 5 (LGM Callable Bond / Bond Basket / Knock-Out Swap / Rate Digital) invariants failed",
        )?;
        ensure(
            all_ok!(
                all_fin!(p6.worstof_swap.swap_npv; p6.worstof_swap.structured_leg_npv; p6.worstof_swap.downside_put_npv;
                    p6.worstof_swap.funding_leg_npv; p6.worstof_decomp_error; p6.worstof_total_autocall_prob;
                    p6.strike_reset_single_analytic.price; p6.strike_reset_single_quad_diff; p6.strike_reset_multi.price;
                    p6.fva_straddle.npv; p6.fva_straddle.fair_forward_vol; p6.fva_vol_diff.npv;
                    p6.fva_vol_diff.fair_forward_vol; p6.fva_roundtrip_error; p6.auto_hedge.terminal_pnl;
                    p6.auto_hedge.total_transaction_costs_terminal; p6.auto_hedge_expected_pnl;
                    p6.auto_hedge_step_pnl_conservation_error; self.composite_live_metric);
                p6.worstof_decomp_error <= 1e-7 * (1.0 + p6.worstof_swap.swap_npv.abs());
                (0.0..=1.0 + 1e-10).contains(&p6.worstof_total_autocall_prob);
                p6.strike_reset_single_analytic.price >= p6.strike_reset_single_analytic.vanilla_price - 1e-10;
                p6.strike_reset_single_quad_diff <= 1e-6;
                p6.strike_reset_multi.price >= p6.strike_reset_single_analytic.price - RESET_ORDER_TOL;
                p6.fva_vol_diff.fair_forward_vol < p6.fva_vol_diff.unadjusted_forward_vol;
                p6.fva_roundtrip_error <= 1e-10; p6.auto_hedge.total_transaction_costs_terminal > 0.0;
                p6.auto_hedge_step_pnl_conservation_error <= 1e-7 * (1.0 + p6.auto_hedge.terminal_pnl.abs());
            ),
            "Pipeline 6 (Worst-Of Swap / Strike-Resettable / FVA / Auto-Delta-Hedge) invariants failed",
        )
    }

    /// Render a deterministic, box-aligned, strictly plain-ASCII institutional workstation frame.
    pub fn render_frame(&self) -> Result<String, CamImpliedSimmMtmError> {
        self.validate()?;
        const W: usize = 96;
        let (mut out, mut buf) = (String::with_capacity(3400), String::with_capacity(W));
        fn sep(out: &mut String, ch: char) {
            out.push('+');
            out.extend(std::iter::repeat_n(ch, W - 2));
            out.push_str("+\n");
        }
        fn put(out: &mut String, buf: &mut String, args: fmt::Arguments<'_>) {
            buf.clear();
            let _ = buf.write_fmt(args);
            let s: String = buf.chars().take(W - 4).collect();
            out.push_str("| ");
            out.push_str(&s);
            out.extend(std::iter::repeat_n(' ', (W - 4).saturating_sub(s.len())));
            out.push_str(" |\n");
        }
        macro_rules! r { ($f:literal $(; $a:expr)* $(;)?) => { put(&mut out, &mut buf, format_args!($f $(, $a)*)); }; }
        let (y, m, d) = self.ref_date.ymd();
        let p1 = &self.cam_implied_lgm_eq_dejd;
        let p2 = &self.dyn_simm_smrc_multistate;
        let p3 = &self.stripper_apo_basis;
        let p4 = &self.mtm_xccy_kiko_vol;
        let p5 = &self.lgm_callable_ko_digital;
        let p6 = &self.worstof_reset_fva_hedge;
        sep(&mut out, '=');
        r!("CAM-IMPLIED-TS / DYN-SIMM-SMRC / OPT-APO / MTM-XCCY-KIKO / LGM-CALL / WORSTOF | {:04}-{:02}-{:02}"; y; m; d);
        r!("SCENARIO: {:<22} |  TAB #153 LIVE METRIC: {:>+12.4}"; self.scenario.label(); self.composite_live_metric);
        sep(&mut out, '=');
        r!("[1] CAM IMPLIED TERM STRUCTURES / ANALYTIC LGM-EQ (NAT/COMP/QNT) / DEJD SKEW");
        r!("  Implied TS      | Par2Y:{:>6.3}% SwpN:{:>6.2}bp Fx1Y:{:>5.2}% Eq1Y:{:>5.2}% DfErr:{:>7.1e}";
            p1.t0_swap_par_rate_2y * 100.0; p1.swaption_normal_vol_1y2y * 1e4; p1.cam_implied_fx_vol_1y * 100.0;
            p1.cam_implied_eq_vol_1y * 100.0; p1.t0_df_recovery_error);
        r!("  LGM-EQ & DEJD   | Nat:{:>6.2} Cmp:{:>6.2} Qnt:{:>6.2} | Surv:{:>5.2}% Skew:{:>+5.2}%";
            p1.lgm_eq_native.price; p1.lgm_eq_composite.price; p1.lgm_eq_quanto.price;
            p1.dejd_survival_1y * 100.0; p1.dejd_credit_equity_skew * 100.0);
        sep(&mut out, '-');
        r!("[2] PATHWISE DYNAMIC SIMM v2.8 / CRIF SA-CVA / SMRC CAPITAL / MULTI-STATE NPV");
        r!("  Dyn SIMM v2.8   | CallPk:{:>6.2}M MVA:{:>6.1}k | PostMVA:{:>6.1}k SACVA:{:>6.1}k ({} rec)";
            p2.simm_call.peak_expected_im * 1e-6; p2.simm_call.mva * 1e-3; p2.simm_post.mva * 1e-3;
            p2.sa_cva_total * 1e-3; p2.generated_crif_count);
        r!("  SMRC & MState   | Cap:{:>5.2}M RWA:{:>6.2}M | UncollES:{:>6.1}k CsaES:{:>5.1}k Err:{:>7.1e}";
            p2.smrc_report.total_capital * 1e-6; p2.smrc_report.total_rwa * 1e-6;
            p2.multistate_uncoll.sum_netting_set_expected_shortfall * 1e-3;
            p2.multistate_csa.sum_netting_set_expected_shortfall * 1e-3; p2.multistate_euler_max_error);
        sep(&mut out, '-');
        r!("[3] OPTION SURFACE STRIPPER / COMMODITY APO VOL SURFACE / BASIS CURVES");
        r!("  Strip -> APO    | StripIV:{:>5.2}% APOIV:{:>5.2}% ({:>4.2}x) Call:{:>6.2} N1Err:{:>7.1e}";
            p3.stripped_atm_vol_1y * 100.0; p3.apo_atm_vol_1y * 100.0; p3.apo_vol_reduction_ratio;
            p3.apo_call_price_1y; p3.apo_n1_recovery_error);
        r!("  Basis Curves 1Y | BaseFwd:{:>6.2} PtBas:{:>+5.2} Outr:{:>6.2} AvgOutr:{:>6.2} Err:{:>7.1e}";
            p3.base_forward_1y; p3.basis_point_spread_1y; p3.basis_outright_price_1y;
            p3.avg_basis_outright_price_1y; p3.avg_basis_max_reprice_error);
        sep(&mut out, '-');
        r!("[4] MTM-RESET XCCY BASIS / FX KIKO-KOKI DUALITY / TIME-WEIGHTED FX VOL");
        r!("  MtM-XCCY ({}p)   | DF2Y:{:>7.5} NPV:{:>+9.1} FairSpd:{:>+6.2}bp Res:{:>7.1e}";
            p4.bootstrapped_pillars; p4.foreign_xccy_df_2y; p4.mtm_swap.npv_domestic;
            p4.mtm_swap.fair_foreign_spread.unwrap_or(0.0) * 1e4; p4.helper_max_npv_residual);
        r!("  KIKO & VolWgt   | Ind:{:>6.4} Seq:{:>6.4} Dual:{:>7.1e} | Fri/Sun:{:>4.1}%/{:>4.1}% Ev:{:.1}x";
            p4.kiko_independent.price; p4.kiko_seq_ki_ko.price; p4.kiko_koki_duality_error;
            p4.fx_vol_friday * 100.0; p4.fx_vol_sunday * 100.0; p4.fx_event_variance_ratio);
        sep(&mut out, '-');
        r!("[5] LGM RISKY CALLABLE BOND / BOND BASKET / KNOCK-OUT SWAP / RATE DIGITALS");
        r!("  LGM Call/Basket | Pln:{:>6.2} Cal:{:>6.2} OAS:{:>5.1}bp | Bsk:{:>7.1}k JTD:{:>7.1}k";
            p5.plain_bond.dirty_npv; p5.callable_bond.dirty_npv; p5.callable_implied_spread * 1e4;
            p5.bond_basket.dirty_npv * 1e-3; p5.bond_basket.total_jtd * 1e-3);
        r!("  KO Swap / Dig   | KO:{:>+8.1} Surv:{:>5.1}% | DigCall:{:>7.1}k Skew:{:>+6.1}k CS:{:>7.1e}";
            p5.knockout_swap_bermudan.npv; p5.knockout_swap_bermudan.survival_probability * 100.0;
            p5.rate_digital_ibor_call.npv * 1e-3; p5.rate_digital_ibor_call.skew_adjustment_npv * 1e-3;
            p5.rate_digital_call_spread_diff);
        sep(&mut out, '-');
        r!("[6] WORST-OF AUTOCALL SWAP / STRIKE-RESETTABLE / FVA / AUTO-DELTA-HEDGE");
        r!("  WorstOf & Reset | WoF:{:>+8.1}k Put:{:>6.1}k AC:{:>4.1}% | Rst1:{:>6.2} Rst3:{:>6.2}";
            p6.worstof_swap.swap_npv * 1e-3; p6.worstof_swap.downside_put_npv * 1e-3;
            p6.worstof_total_autocall_prob * 100.0; p6.strike_reset_single_analytic.price; p6.strike_reset_multi.price);
        r!("  FVA & AutoHedge | FwdVol:{:>5.2}% CvxVol:{:>5.2}% | HedgePnL:{:>+7.2} ExpPnL:{:>+7.2}";
            p6.fva_straddle.fair_forward_vol * 100.0; p6.fva_vol_diff.fair_forward_vol * 100.0;
            p6.auto_hedge.terminal_pnl; p6.auto_hedge_expected_pnl);
        sep(&mut out, '=');
        ensure(
            out.is_ascii(),
            "rendered frame must be strictly plain ASCII",
        )?;
        Ok(out)
    }
}

/// `[cpty_h, own_h, mig, b_sp, xccy_b, im_sp, s_atm, s_rho, s_nu, c_s, c_v, c_b, dejd_p, rscale]`
type ScenarioParams = [f64; 14];

#[derive(Clone, Debug)]
struct DeskEvalConfig {
    dejd_grid: DejdGridConfig,
    simm_paths: usize,
    callable_bond_cfg: NumericLgmCallableBondConfig,
    ko_grid_cfg: KnockOutSwapGridConfig,
    worstof_mc: WorstOfSwapMcConfig,
    strike_reset_grid: StrikeResetGridConfig,
    hedge_steps: usize,
}

impl DeskEvalConfig {
    fn preset(fast: bool) -> Self {
        let (p, ts) = if fast {
            ([45, 4, 128, 16], 14)
        } else {
            ([51, 8, 256, 32], 16)
        };
        let mut dejd_grid = DejdGridConfig::default();
        (dejd_grid.space_steps, dejd_grid.time_steps_per_year) = (p[0], ts);
        (dejd_grid.force_fokker_planck, dejd_grid.log_spot_bounds) = (true, Some((-3.0, 3.0)));
        let mut callable_bond_cfg = NumericLgmCallableBondConfig::default();
        (callable_bond_cfg.sx, callable_bond_cfg.nx) = (5.5, 6);
        callable_bond_cfg.hermite_order = 15;
        callable_bond_cfg.credit_steps_per_year = 6;
        let mut worstof_mc = WorstOfSwapMcConfig::default();
        (worstof_mc.num_paths, worstof_mc.antithetic) = (p[2], true);
        let ko_grid_cfg = KnockOutSwapGridConfig {
            sx: 6.5,
            nx: 6,
            sy: 6.5,
            gl_order: 16,
        };
        let strike_reset_grid = StrikeResetGridConfig {
            grid_points: 32,
            gl_points: 12,
            gh_points: 12,
            n_std: 6.5,
        };
        Self {
            dejd_grid,
            simm_paths: p[1],
            callable_bond_cfg,
            ko_grid_cfg,
            worstof_mc,
            strike_reset_grid,
            hedge_steps: p[3],
        }
    }
}

/// Headless & interactive Stage-2 CAM-Implied / Dynamic-SIMM-SMRC / MtM-XCCY-KIKO / LGM-Callable /
/// Worst-Of-FVA institutional workstation (Tab `#153`).
pub struct CamImpliedSimmMtmDesk {
    dag: MultiCurvePortfolioDag,
    base_market: MultiCurveMarketSnapshot,
    expected_layout: RiskFactorLayout,
    trades: Vec<MultiCurveTrade>,
    scenario: ScenarioKind,
    cfg: DeskEvalConfig,
    last_snapshot: Option<CamImpliedSimmMtmSnapshot>,
}
impl Default for CamImpliedSimmMtmDesk {
    fn default() -> Self {
        Self::new()
    }
}
macro_rules! cfg_builders {
    ($($fn_name:ident ($field:ident : $ty:ty));* $(;)?) => {
        $(pub fn $fn_name(mut self, v: $ty) -> Self { self.cfg.$field = v; self.last_snapshot = None; self })*
    };
}
impl CamImpliedSimmMtmDesk {
    /// Construct the default USD/EUR 6-pipeline institutional workstation.
    pub fn new() -> Self {
        let base_market = build_default_market(DEFAULT_REF_DATE);
        let expected_layout = base_market.risk_factor_layout();
        Self {
            dag: MultiCurvePortfolioDag::new(),
            base_market,
            expected_layout,
            trades: build_default_portfolio(DEFAULT_REF_DATE),
            scenario: ScenarioKind::Normal,
            cfg: DeskEvalConfig::preset(false),
            last_snapshot: None,
        }
    }
    pub fn with_scenario(scenario: ScenarioKind) -> Self {
        let mut d = Self::new();
        d.set_scenario(scenario);
        d
    }
    cfg_builders!(
        with_dejd_grid_config(dejd_grid: DejdGridConfig);
        with_simm_paths(simm_paths: usize);
        with_callable_bond_config(callable_bond_cfg: NumericLgmCallableBondConfig);
        with_knockout_grid_config(ko_grid_cfg: KnockOutSwapGridConfig);
        with_worstof_mc_config(worstof_mc: WorstOfSwapMcConfig);
        with_strike_reset_grid_config(strike_reset_grid: StrikeResetGridConfig);
    );
    getters!(
        copy: [scenario: ScenarioKind],
        ref: [base_market: MultiCurveMarketSnapshot; trades: [MultiCurveTrade]]
    );
    pub fn set_scenario(&mut self, scenario: ScenarioKind) {
        if self.scenario != scenario {
            self.scenario = scenario;
            self.last_snapshot = None;
        }
    }
    pub fn base_market_mut(&mut self) -> &mut MultiCurveMarketSnapshot {
        self.last_snapshot = None;
        &mut self.base_market
    }
    pub fn snapshot(&self) -> Option<&CamImpliedSimmMtmSnapshot> {
        self.last_snapshot.as_ref()
    }
    pub fn scenario_market(&self) -> MultiCurveMarketSnapshot {
        apply_scenario_shock(&self.base_market, self.scenario)
    }
    /// Evaluate the active scenario and cache the validated [`CamImpliedSimmMtmSnapshot`].
    pub fn evaluate(&mut self) -> DeskResult<CamImpliedSimmMtmSnapshot> {
        let snap = self.evaluate_market(&self.scenario_market())?;
        self.last_snapshot = Some(snap.clone());
        Ok(snap)
    }

    /// Evaluate an explicit [`MultiCurveMarketSnapshot`] through all six Stage-2 pipelines.
    pub fn evaluate_market(
        &mut self,
        market: &MultiCurveMarketSnapshot,
    ) -> DeskResult<CamImpliedSimmMtmSnapshot> {
        self.validate_layout(market)?;
        eval_pipeline(
            &mut self.dag,
            market,
            &self.trades,
            self.scenario,
            &self.cfg,
            scenario_params_for(self.scenario),
        )
    }

    fn validate_layout(&self, market: &MultiCurveMarketSnapshot) -> DeskResult<()> {
        ensure(
            market.risk_factor_layout() == self.expected_layout,
            "market layout mismatch",
        )
    }

    /// Render a deterministic plain-ASCII workstation frame without mutating state.
    pub fn render_frame(&self) -> DeskResult<String> {
        if let Some(snap) = &self.last_snapshot {
            return snap.render_frame();
        }
        let market = self.scenario_market();
        self.validate_layout(&market)?;
        let sp = scenario_params_for(self.scenario);
        eval_pipeline(
            &mut MultiCurvePortfolioDag::new(),
            &market,
            &self.trades,
            self.scenario,
            &self.cfg,
            sp,
        )?
        .render_frame()
    }
}

struct EvalCtx<'a> {
    m: &'a MultiCurveMarketSnapshot,
    usd: &'a DiscountCurve<f64>,
    usd_p: &'a DiscountCurve<f64>,
    eur: &'a DiscountCurve<f64>,
    cfg: &'a DeskEvalConfig,
    sp: ScenarioParams,
}

fn eval_pipeline(
    dag: &mut MultiCurvePortfolioDag,
    market: &MultiCurveMarketSnapshot,
    trades: &[MultiCurveTrade],
    scenario: ScenarioKind,
    cfg: &DeskEvalConfig,
    sp: ScenarioParams,
) -> DeskResult<CamImpliedSimmMtmSnapshot> {
    let pos = |xs: &[f64]| !xs.is_empty() && xs.iter().all(|&x| x.is_finite() && x > 0.0);
    ensure(
        all_ok!(
            market.curve_groups.len() >= 2; market.ir_lgm_reversions.len() >= 2;
            market.ir_lgm_alphas.len() >= 2; market.correlations.len() >= 3;
            pos(&market.fx_spots); pos(&market.fx_vols); pos(&market.eq_spots);
            pos(&market.eq_vols); pos(&market.ir_lgm_alphas);
            market.ir_lgm_reversions.iter().all(|x| x.is_finite());
            market.correlations.iter().all(|c| c.is_finite() && c.abs() < 1.0);
            cfg.simm_paths >= 2; cfg.hedge_steps >= 4;
        ),
        "invalid market snapshot or desk grid configuration",
    )?;
    let _ = dag.evaluate_portfolio(trades, market)?;
    let curve_at = |g, idx, msg: &'static str| {
        dag.cached_curve_group(g)
            .and_then(|c| c.system.curves.get(idx))
            .cloned()
            .ok_or_else(|| CamImpliedSimmMtmError::from(msg))
    };
    let usd = curve_at(0, 0, "missing USD OIS curve")?;
    let usd_p = curve_at(0, 1, "missing USD 3M projection curve")?;
    let eur = curve_at(1, 0, "missing EUR ESTR curve")?;
    let ctx = EvalCtx {
        m: market,
        usd: &usd,
        usd_p: &usd_p,
        eur: &eur,
        cfg,
        sp,
    };
    let p1 = eval_cam_implied_lgm_eq_dejd(&ctx)?;
    let p2 = eval_dynamic_simm_smrc_multistate(&ctx)?;
    let p3 = eval_stripper_apo_and_basis(&ctx)?;
    let p4 = eval_mtm_xccy_kiko_vol_weight(&ctx)?;
    let p5 = eval_lgm_callable_basket_ko_digital(&ctx)?;
    let p6 = eval_worstof_resettable_fva_autohedge(&ctx)?;
    let cm = 100.0 * p1.t0_swap_par_rate_2y
        + 10.0 * (p1.cam_implied_fx_vol_1y + p1.cam_implied_eq_vol_1y + p1.dejd_credit_equity_skew)
        + 0.25 * (p1.lgm_eq_native.price + p1.lgm_eq_composite.price + p1.lgm_eq_quanto.price)
        + 1e-4 * (p2.simm_call.mva + p2.sa_cva_total + p2.smrc_report.total_capital)
        + 1e-4 * p2.multistate_uncoll.sum_netting_set_expected_shortfall
        + 10.0 * (p3.stripped_atm_vol_1y + p3.apo_atm_vol_1y)
        + 0.1 * (p3.apo_call_price_1y + p3.avg_basis_outright_price_1y)
        + 1e-4 * p4.mtm_swap.npv_domestic
        + 50.0 * (p4.kiko_independent.price + p4.kiko_seq_ki_ko.price)
        + 0.2 * p5.callable_bond.dirty_npv
        + 1e-4 * (p5.bond_basket.dirty_npv + p5.knockout_swap_bermudan.npv)
        + 1e-4 * (p5.rate_digital_ibor_call.npv + p6.worstof_swap.swap_npv)
        + 0.25 * (p6.strike_reset_multi.price + p6.auto_hedge.terminal_pnl)
        + 25.0 * p6.fva_straddle.fair_forward_vol;
    let snapshot = CamImpliedSimmMtmSnapshot {
        ref_date: market.ref_date,
        scenario,
        cam_implied_lgm_eq_dejd: p1,
        dyn_simm_smrc_multistate: p2,
        stripper_apo_basis: p3,
        mtm_xccy_kiko_vol: p4,
        lgm_callable_ko_digital: p5,
        worstof_reset_fva_hedge: p6,
        composite_live_metric: cm,
    };
    snapshot.validate()?;
    Ok(snapshot)
}

/// Fast, deterministic live-metric evaluator for Workstation Tab `#153`.
pub fn cam_implied_simm_mtm_desk_live_metric(market: &MarketSnapshot, credit_bump: f64) -> f64 {
    let (as_of, fc, cl) = (market.ref_date, finite_clamp, f64::clamp);
    let r1 = fc(market.ois_quotes[0], 0.002, 0.20, 0.0445);
    let r2 = fc(market.ois_quotes[1], 0.002, 0.20, 0.0430);
    let f1 = fc(market.fwd_quotes[0], 0.003, 0.22, r1 + 0.0025);
    let f2 = fc(market.fwd_quotes[1], 0.003, 0.22, r2 + 0.0025);
    let eq_s = fc(market.eq_spot, 15.0, 10_000.0, 100.0);
    let hv = fc(market.heston_params.v0.max(0.0).sqrt(), 0.05, 0.90, 0.20);
    let eq_v = fc(market.eq_vol, 0.05, 0.90, 0.20).max(hv);
    let iq = market.inflation_quotes.first();
    let be = iq.map_or(0.023, |&(_, q)| fc(q, 0.002, 0.12, 0.023));
    let cb = fc(credit_bump, -0.015, 0.20, 0.0);
    let mut mc = build_default_market(as_of);
    mc.curve_groups[0].quotes = vec![r1, r2, f1, f2];
    mc.curve_groups[1].quotes = vec![cl(r1 - 0.0155, 0.002, 0.20), cl(r2 - 0.0150, 0.002, 0.20)];
    mc.fx_spots[0] = cl(1.085 + 0.0012 * (eq_s - 100.0), 0.5, 2.5);
    mc.fx_vols[0] = cl(
        0.105 + 0.12 * (eq_v - 0.20) + 0.40 * cb.max(0.0),
        0.04,
        0.50,
    );
    (mc.eq_spots[0], mc.eq_vols[0]) = (eq_s, eq_v);
    let (vr, inf, cbp) = ((eq_v / 0.20 - 1.0).max(0.0), be - 0.023, cb.max(0.0));
    let cspot = 74.0 * (1.0 + 10.0 * inf) * (eq_s / 100.0).powf(0.35);
    let sp: ScenarioParams = [
        cl(0.020 + cb, 0.004, 0.25),
        cl(0.012 + 0.5 * cbp, 0.002, 0.15),
        cl(1.0 + 35.0 * cbp + 0.4 * vr, 0.8, 1.8),
        cl(0.0085 + 0.60 * cbp + 0.0025 * vr, 0.001, 0.12),
        cl(-0.0018 - 0.14 * cbp - 0.0008 * vr, -0.02, 0.01),
        cl(0.0045 + 0.25 * cbp + 0.0015 * vr, 0.001, 0.05),
        cl(0.24 + 0.12 * vr + 1.5 * cbp, 0.10, 0.65),
        cl(-0.25 - 0.15 * vr, -0.75, 0.25),
        cl(0.42 + 0.15 * vr, 0.15, 1.0),
        cl(cspot, 30.0, 160.0),
        cl(0.28 + 0.12 * vr + 2.0 * inf.max(0.0), 0.12, 0.70),
        cl(-1.40 - 15.0 * inf, -8.0, 6.0),
        cl(1.35 + 0.40 * vr + 15.0 * cbp, 0.5, 2.6),
        cl(1.0 + 0.35 * vr + 15.0 * cbp, 0.7, 2.2),
    ];
    let mut dag = MultiCurvePortfolioDag::new();
    let (tr, cfg) = (build_default_portfolio(as_of), DeskEvalConfig::preset(true));
    eval_pipeline(&mut dag, &mc, &tr, ScenarioKind::Normal, &cfg, sp)
        .map_or(0.0, |s| s.composite_live_metric())
}

// Pipeline 1: Cross-Asset Implied Term Structures, LGM-EQ & DEJD
fn eval_cam_implied_lgm_eq_dejd(c: &EvalCtx<'_>) -> DeskResult<CamImpliedLgmEqDejdSummary> {
    use CrossAssetLgmEqPayoffMode::{Composite, Native, Quanto};
    let (m, usd, eur, cfg, sp) = (c.m, c.usd, c.eur, c.cfg, c.sp);
    let lgm = IrLgm1fParametrization::from_lgm_constant;
    let ir_u = lgm(m.ir_lgm_reversions[0], m.ir_lgm_alphas[0])?;
    let ir_e = lgm(m.ir_lgm_reversions[1], m.ir_lgm_alphas[1])?;
    let fx = FxBsComponent::constant(m.fx_spots[0], m.fx_vols[0])?;
    let ef_s = 85.0 * (m.eq_spots[0] / 100.0);
    let ef_v = (m.eq_vols[0] * 1.05).clamp(0.05, 1.20);
    let eqs = vec![
        EqBsComponent::constant(0, m.eq_spots[0], 0.015, m.eq_vols[0])?,
        EqBsComponent::constant(1, ef_s, 0.022, ef_v)?,
    ];
    let c = &m.correlations;
    let mut corr = CrossAssetModel::<f64>::identity_correlation(5);
    let mut set_r = |i: usize, j: usize, r| (corr[i][j], corr[j][i]) = (r, r);
    for (i, j, r) in [(0, 1, c[0]), (0, 2, c[1]), (1, 2, c[2]), (0, 3, -0.12)] {
        set_r(i, j, r);
    }
    for (i, j, r) in [(1, 4, -0.18), (2, 3, 0.14), (2, 4, -0.35), (3, 4, 0.50)] {
        set_r(i, j, r);
    }
    let irs = vec![ir_u.clone(), ir_e];
    let cam = CrossAssetModel::try_new(irs, vec![fx], vec![], vec![], eqs, vec![], corr)?;
    let real_ir = lgm(0.04, (m.ir_lgm_alphas[0] * 0.72).max(0.002))?;
    let jy = InfJyComponent::constant_cpi_vol(ir_u, real_ir, 100.0, 0.020, 0.45, -0.15, -0.25)?;
    let (h0, kappa, pil) = (sp[0], 0.45, vec![1.0, 2.0, 3.0, 5.0]);
    let sig = (0.075 * (h0 / 0.02).sqrt()).min((1.8 * kappa * h0).sqrt());
    let survs = pil.iter().map(|&t| (-h0 * t).exp()).collect();
    let cirpp = CrCirppComponent::try_new(kappa, h0, sig, h0 * 0.95, pil, survs)?;
    let ts = CrossAssetImpliedTermStructures::try_new(cam.clone(), vec![jy], vec![cirpp])?;
    let df_err = (ts.discount_factor(0, usd, 0.0, 2.0, 0.0)? - usd.discount_factor(2.0)).abs();
    let par_2y = ts
        .swap_par_rate_and_annuity(0, usd, 0.0, 0.0, &[0.5, 1.0, 1.5, 2.0], &[0.5; 4], 0.0)?
        .par_rate;
    let swv = ts.swaption_vol(0, usd, 0.0, 0.0)?;
    let (spay, sacc) = ([1.5, 2.0, 2.5, 3.0], [0.5; 4]);
    let sw_n = swv.normal_vol(1.0, 1.0, &spay, &sacc, None)?;
    let sw_sln = swv.shifted_lognormal_vol(1.0, 1.0, &spay, &sacc, None, 0.02)?;
    let (fxv, eqv) = (ts.fx_vol(0, 0.0)?, ts.eq_vol(1, 0.0)?);
    let curves: [&dyn YieldTermStructure<f64>; 2] = [usd, eur];
    let eng = AnalyticCrossAssetLgmEqEngine::try_new(cam.clone(), 1, 0)?;
    let (et, kf, kc, qfx) = (2.0, 85.0, 85.0 * 1.085, 1.10);
    let val = |k, is_c, md| eng.valuation(&curves, et, k, is_c, md);
    let (nat, nat_p) = (val(kf, true, Native)?, val(kf, false, Native)?);
    let (cmp, cmp_p) = (val(kc, true, Composite)?, val(kc, false, Composite)?);
    let qm = Quanto {
        fx_conversion_rate: qfx,
    };
    let (qnt, qnt_p) = (val(kf, true, qm)?, val(kf, false, qm)?);
    let (pu, pe) = (usd.discount_factor(et), eur.discount_factor(et));
    let (qe, fx0) = (cam.eq[1].dividend_discount(et), cam.fx[0].spot0());
    let pcp_err = ((nat.price - nat_p.price) - fx0 * (ef_s * qe - kf * pe))
        .abs()
        .max(((cmp.price - cmp_p.price) - (fx0 * ef_s * qe - kc * pu)).abs())
        .max(((qnt.price - qnt_p.price) - qfx * pu * (qnt.effective_forward - kf)).abs());
    let (div, s0, mat) = (DividendYieldSpec::Flat(0.015), m.eq_spots[0], 1.0);
    let dejd = DefaultableEquityJumpDiffusion::constant(s0, h0, m.eq_vols[0], sp[12], 1.0)?;
    let df1 = usd.discount_factor(mat);
    let sl = dejd.fokker_planck_density(usd, &div, mat, &cfg.dejd_grid)?;
    let fwd = s0 * div.discount_factor(mat) / df1;
    let atm_fp = sl.european_option_price(s0, df1, fwd, 1.0, true)?;
    let atm_pde = dejd.european_option_price_pde(usd, &div, fwd, mat, true, &cfg.dejd_grid)?;
    let (kp, kc_d) = (s0 * 0.75, s0 * 1.20);
    let p_fp = sl.european_option_price(s0, df1, kp, 1.0, false)?;
    let c_fp = sl.european_option_price(s0, df1, kc_d, 1.0, true)?;
    let atm_iv = implied_black_vol(fwd, fwd, mat, atm_fp / df1, true)?;
    let put_iv = implied_black_vol(fwd, kp, mat, p_fp / df1, false)?;
    let call_iv = implied_black_vol(fwd, kc_d, mat, c_fp / df1, true)?;
    let mass_err = (sl.survival_probability + sl.default_absorbed_mass - 1.0).abs();
    Ok(CamImpliedLgmEqDejdSummary {
        t0_df_recovery_error: df_err,
        t0_swap_par_rate_2y: par_2y,
        swaption_normal_vol_1y2y: sw_n,
        swaption_shifted_ln_vol_1y2y: sw_sln,
        cam_implied_fx_vol_1y: fxv.implied_vol(1.0)?,
        cam_implied_fx_spot_vol: fxv.spot_vol(),
        cam_implied_eq_vol_1y: eqv.implied_vol(1.0)?,
        cam_implied_eq_spot_vol: eqv.spot_vol(),
        lgm_eq_native: nat,
        lgm_eq_composite: cmp,
        lgm_eq_quanto: qnt,
        lgm_eq_pcp_max_error: pcp_err,
        dejd_survival_1y: sl.survival_probability,
        dejd_mass_conservation_error: mass_err,
        dejd_atm_call_fp: atm_fp,
        dejd_atm_call_pde: atm_pde,
        dejd_pde_fp_diff: (atm_pde - atm_fp).abs(),
        dejd_atm_iv_1y: atm_iv,
        dejd_otm_put_iv_1y: put_iv,
        dejd_otm_call_iv_1y: call_iv,
        dejd_credit_equity_skew: put_iv - call_iv,
    })
}

// Pipeline 2: Pathwise Dynamic SIMM v2.8, CRIF/SA-CVA, SMRC & Multi-State NPV
fn eval_dynamic_simm_smrc_multistate(
    c: &EvalCtx<'_>,
) -> DeskResult<DynamicSimmSmrcMultiStateSummary> {
    use {
        CrifRiskType as Rt, PathwiseCreditQDelta as Cqd, PathwiseEquityDelta as Eqd,
        PathwiseEquityVega as Eqv, PathwiseFxDelta as Fxd, PathwiseFxVega as Fxv,
        PathwiseIrDelta as Ird, PathwiseIrVega as Irv, SmrcTradeKind as Tk,
    };
    let (m, usd, cfg, sp) = (c.m, c.usd, c.cfg, c.sp);
    let fx0 = m.fx_spots[0];
    let fx_map = BTreeMap::from([
        ("EUR".into(), fx0),
        ("GBP".into(), 1.26 * fx0 / 1.085),
        ("JPY".into(), 1.0 / 150.0),
    ]);
    let (rs, eq_s, v_s) = (sp[13], m.eq_spots[0] / 100.0, m.eq_vols[0] / 0.20);
    let (cr_s, fv_s, ig) = (sp[0] / 0.020, m.fx_vols[0] / 0.105, "CORP_IG");
    let mk_sl = |s: f64| PathwiseSensitivitySlice {
        ir_deltas: vec![
            Ird::new("USD", "1y", "OIS", "USD", 115e3 * s),
            Ird::new("USD", "5y", "OIS", "USD", 320e3 * s),
            Ird::new("EUR", "5y", "OIS", "EUR", 190e3 * s),
        ],
        ir_vegas: vec![
            Irv::new("USD", "5y", "USD", 75e3 * s * v_s),
            Irv::new("EUR", "5y", "EUR", 40e3 * s * v_s),
        ],
        fx_deltas: vec![Fxd::new("EUR", "USD", 360e3 * s)],
        fx_vegas: vec![Fxv::new("EURUSD", "1y", "USD", 32e3 * s * fv_s)],
        equity_deltas: vec![Eqd::new("SPX", "11", "USD", 88e3 * s * eq_s)],
        equity_vegas: vec![Eqv::new("SPX", "11", "1y", "USD", 24e3 * s * v_s)],
        credit_q_deltas: vec![Cqd::new(ig, "1", "5y", "SNRFOR", "USD", 65e3 * s * cr_s)],
        ..PathwiseSensitivitySlice::default()
    };
    let t0_crif = mk_sl(rs).to_crif_records("NS_CORE");
    let direct_t0 =
        try_evaluate_crif_simm_side(&t0_crif, SimmVersion::V2_8, SimmSide::Call, "USD", &fx_map)?;
    let (times, rng) = (vec![0.0_f64, 0.5, 1.0, 2.0], PhiloxRng::new(0x2026_1531));
    let mut grid = Vec::with_capacity(4);
    for (k, &tk) in times.iter().enumerate() {
        let dec = (1.0 - 0.35 * tk).max(0.20);
        let row = (0..cfg.simm_paths)
            .map(|p| {
                let z = rng.normal4(p as u64, k as u32)[0];
                mk_sl(if k == 0 {
                    rs
                } else {
                    rs * dec * (0.18 * tk.sqrt() * z).exp()
                })
            })
            .collect();
        grid.push(row);
    }
    let spreads = vec![sp[5]; 4];
    let dfs: Vec<f64> = times.iter().map(|&t| usd.discount_factor(t)).collect();
    let surv: Vec<f64> = times.iter().map(|&t| (-sp[1] * t).exp()).collect();
    let eval_simm = |side| -> DeskResult<PathwiseDynamicSimmReport<f64>> {
        let mut sc = PathwiseDynamicSimmConfig::default();
        (sc.version, sc.side, sc.calc_ccy) = (SimmVersion::V2_8, side, "USD".into());
        (sc.quantile, sc.quadrature) = (0.99, SimmMvaQuadrature::Trapezoidal);
        Ok(PathwiseDynamicSimmCalculator::try_new(sc, fx_map.clone())?
            .try_evaluate(&times, &grid, &spreads, &dfs, &surv)?)
    };
    let (simm_call, simm_post) = (eval_simm(SimmSide::Call)?, eval_simm(SimmSide::Post)?);
    let t0_err = (simm_call.expected_im[0] - direct_t0.total_im).abs();
    let r = TradeRiskSensitivity::new;
    let (er, vr, cr, fr) = (rs * eq_s, rs * v_s, rs * cr_s, rs * fv_s);
    let snaps = vec![
        TradeSensitivitySnapshot {
            trade_id: "TR_XCCY_IRS".into(),
            netting_set_id: "NS_01".into(),
            product_class: SimmProductClass::RatesFx,
            notional: Some(10e6),
            notional_ccy: Some("EUR".into()),
            present_value: Some(110e3 * rs),
            pv_ccy: Some("EUR".into()),
            sensitivities: vec![
                r(Rt::IRCurve, "EUR", "1", "5y", "OIS", "EUR", 145e3 * rs),
                r(Rt::IRVol, "EUR", "", "5y", "", "EUR", 30e3 * vr),
                r(Rt::FX, "EUR", "", "", "", "USD", 230e3 * rs),
            ],
        },
        TradeSensitivitySnapshot {
            trade_id: "TR_EQ_CDS".into(),
            netting_set_id: "NS_02".into(),
            product_class: SimmProductClass::Equity,
            notional: Some(5e6),
            notional_ccy: Some("USD".into()),
            present_value: Some(-35e3 * cr_s),
            pv_ccy: Some("USD".into()),
            sensitivities: vec![
                r(Rt::Equity, "SPX", "11", "", "", "USD", 85e3 * er),
                r(Rt::EquityVol, "SPX", "11", "1y", "", "USD", 24e3 * vr),
                r(Rt::CreditQ, ig, "2", "5y", "SNRFOR", "USD", 60e3 * cr),
                r(Rt::FXVol, "EUR/USD", "", "1y", "", "USD", 18e3 * fr),
            ],
        },
    ];
    let cg =
        SaCcrSaCvaCrifGenerator::try_new("USD", SimmSide::Call)?.try_generate(&snaps, &fx_map)?;
    let prep = prepare_sa_cva(&cg.sa_cva_spec)?;
    let mut ws = SaCvaWorkspace::new(&prep);
    let sacva_in = SaCvaInput {
        cva: &cg.sa_cva_cva_sensitivities,
        hedges: &[],
    };
    let sacva = try_evaluate_sa_cva(&prep, sacva_in, &mut ws)?;

    let (cs, cds) = (sp[9] / 74.0, Tk::CreditDefaultSwap);
    let s1 = |id, k, rf, n, c, t| SmrcTradeInput::new(id, "NS_01", k, rf, n, c, t);
    let s2 = |id, k, rf, n, t| SmrcTradeInput::new(id, "NS_02", k, rf, n, "USD", t);
    let smrc_trades = vec![
        s1("T_IRS_L", Tk::IrSwap, "USD-SOFR", 10e6, "USD", 7.0).with_npv(95e3, "USD"),
        s1("T_IRS_S", Tk::IrSwap, "USD-SOFR", -4.5e6, "USD", 7.0),
        s1("T_FXF", Tk::FxForward, "EURUSD", 5e6, "EUR", 1.0)
            .with_secondary_ccy("USD")
            .with_npv(-28e3, "EUR"),
        s2("T_EQF", Tk::EquityForward, "SPX", 2.5e6 * eq_s, 1.5),
        s2("T_EQO", Tk::EquityOption, "SPX", -1.1e6 * eq_s, 1.5),
        s2("T_COMF", Tk::CommodityForward, "WTI", 3e6 * cs, 2.0),
        s2("T_COMS", Tk::CommoditySwap, "WTI", -1e6 * cs, 2.0),
        s1("T_CDS", cds, "CORP_IG", 5.5e6, "GBP", 5.0).with_investment_grade(true),
    ];
    let smrc = SmrcCapitalCalculator::try_new(SmrcCapitalConfig::default())?
        .try_evaluate(&smrc_trades, &fx_map)?;
    let s_bkt: f64 = smrc.buckets.iter().map(|b| b.capital_charge).sum();
    let s_ns: f64 = smrc.netting_sets.values().map(|n| n.total_capital).sum();
    let s_ac: f64 = smrc.asset_class_capital.values().sum();
    let smrc_err = (s_bkt - smrc.total_capital)
        .abs()
        .max((s_ns - smrc.total_capital).abs())
        .max((s_ac - smrc.total_capital).abs())
        .max((smrc.total_rwa - 12.5 * smrc.total_capital).abs());

    let labels = Some(vec!["A".into(), "BBB".into(), "BB".into(), "D".into()]);
    let agg = MultiStateNpvAggregator::<f64>::try_new(4, 0.95, labels, None)?;
    let ms = sp[2].clamp(0.7, 1.8);
    let tmat = vec![
        vec![1.0 - 0.08 * ms, 0.055 * ms, 0.020 * ms, 0.005 * ms],
        vec![0.045, 1.0 - 0.045 - 0.11 * ms, 0.080 * ms, 0.030 * ms],
        vec![0.010, 0.050, 1.0 - 0.060 - 0.080 * ms, 0.080 * ms],
        vec![0.0, 0.0, 0.0, 1.0],
    ];
    let vs = |v: &[f64]| v.iter().map(|x| x * rs).collect();
    let fms = MultiStateTradeValuation::from_full_states;
    let rms = MultiStateTradeValuation::from_non_default_and_recovery;
    let ms_tr = vec![
        fms("MS_SWAP_1", "NS_CORP_A", vs(&[112e3, 100e3, 82e3, 38e3])),
        rms("MS_BOND_2", "NS_CORP_A", vs(&[66e3, 60e3, 49e3]), 0.45),
        fms("MS_XCCY_3", "NS_CORP_B", vs(&[95e3, 88e3, 72e3, 35e3])),
    ];
    let tr = MultiStateTransitionInput::TransitionMatrix(tmat);
    let mk_cfgs = |csa: Option<MultiStateCsaSpec<f64>>| {
        let c = MultiStateNettingSetConfig {
            initial_state: 1,
            transition: tr.clone(),
            csa,
        };
        BTreeMap::from([("NS_CORP_A".into(), c.clone()), ("NS_CORP_B".into(), c)])
    };
    let ms_u = agg.try_aggregate_snapshot(&ms_tr, &mk_cfgs(None))?;
    let csa_spec = Some(MultiStateCsaSpec::new(25e3, 25e3, 5e3, 0.0));
    let ms_c = agg.try_aggregate_snapshot(&ms_tr, &mk_cfgs(csa_spec))?;
    let mut euler_err = 0.0_f64;
    for ns in ms_u.netting_sets.values().chain(ms_c.netting_sets.values()) {
        let (mut se, mut sv, mut sx) = (0.0, 0.0, 0.0);
        for t in &ns.trade_attributions {
            se += t.expected_migration_adjustment;
            sv += t.var_attribution;
            sx += t.expected_shortfall_attribution;
        }
        euler_err = euler_err
            .max((se - ns.expected_migration_adjustment).abs())
            .max((sv - ns.migration_var).abs())
            .max((sx - ns.migration_expected_shortfall).abs());
    }
    Ok(DynamicSimmSmrcMultiStateSummary {
        exposure_times: times,
        simm_call,
        simm_post,
        t0_crif_simm_agreement_error: t0_err,
        generated_crif_count: cg.crif_records.len(),
        sa_cva_total: sacva.total,
        sa_cva_delta: sacva.delta,
        sa_cva_vega: sacva.vega,
        smrc_report: smrc,
        smrc_conservation_error: smrc_err,
        multistate_uncoll: ms_u,
        multistate_csa: ms_c,
        multistate_euler_max_error: euler_err,
    })
}

// Pipeline 3: Option Surface Stripper, Commodity APO Surface & Basis Curves
fn eval_stripper_apo_and_basis(
    c: &EvalCtx<'_>,
) -> DeskResult<OptionStripperCommodityApoBasisSummary> {
    let (usd, sp) = (c.usd, c.sp);
    let expiries = vec![0.25_f64, 0.75, 1.50];
    let mny = [0.80, 0.90, 0.95, 1.00, 1.05, 1.12, 1.25];
    let (c0, cv, b1y) = (sp[9], sp[10], sp[11]);
    let seas = SeasonalParams {
        a1: 0.03,
        b1: -0.015,
        a2: 0.0,
        b2: 0.0,
    };
    let fut_p = [c0, c0 * 1.025, c0 * 1.055];
    let fut = CommodityFuturesCurve::from_futures_pillars(expiries.clone(), &fut_p, seas);
    let base = CommodityBaseForwardCurve::from_futures_curve(fut);
    let (mut slices, mut rvols, mut rfwds, mut rdfs) = (vec![], vec![], vec![], vec![]);
    for &t in &expiries {
        let (f, df) = (base.price(t)?, usd.discount_factor(t));
        let sm = AdSabrSmile::new(f, t, (cv + 0.02 * t) * f.powf(0.20), 0.80, -0.30, 0.40);
        let (mut cs, mut ps, mut vs) = (vec![], vec![], vec![]);
        for &mn in &mny {
            let (k, v) = (f * mn, sm.vol(f * mn));
            cs.push((k, black76_price(f, k, v, t, df, true)));
            ps.push((k, black76_price(f, k, v, t, df, false)));
            vs.push(v);
        }
        slices.push(OptionPriceSlice::from_parity_regression(t, cs, ps));
        rvols.push(vs);
        rfwds.push(f);
        rdfs.push(df);
    }
    let scfg = OptionSurfaceStripperConfig::default()
        .with_atm_tie_break(StripperAtmTieBreak::BlendCallPut);
    let stripped = OptionSurfaceStripper::new(scfg)?.strip(&slices)?;
    let (mut v_err, mut f_err, mut d_err) = (0.0_f64, 0.0_f64, 0.0_f64);
    for i in 0..expiries.len() {
        let sl = stripped.slice(i).ok_or("missing stripped vol slice")?;
        f_err = f_err.max((sl.forward - rfwds[i]).abs());
        d_err = d_err.max((sl.discount_factor - rdfs[i]).abs());
        for (&iv, &rv) in sl.implied_vols.iter().zip(&rvols[i]) {
            v_err = v_err.max((iv - rv).abs());
        }
    }
    let acfg = CommodityApoSurfaceConfig::default().with_beta(0.55);
    let df_fn = |t| Ok(usd.discount_factor(t));
    let mk_apo = |ps: &[CommodityApoPeriod]| {
        CommodityApoSurface::from_stripped_vol_surface(ps, &mny, &base, df_fn, &stripped, acfg)
    };
    let sng = CommodityApoPeriod::single;
    let apo_n1 = mk_apo(&[sng(0.25), sng(0.75), sng(1.50)])?;
    let mut n1_err = 0.0_f64;
    for (&t, &f) in expiries.iter().zip(&rfwds) {
        for &mn in &mny {
            let d = (apo_n1.implied_vol(t, f * mn)? - stripped.implied_vol(t, f * mn)?).abs();
            n1_err = n1_err.max(d);
        }
    }
    let uni = CommodityApoPeriod::uniform;
    let apo = mk_apo(&[
        uni(0.50, vec![0.25, 0.375, 0.50]),
        uni(1.00, vec![0.25, 0.40, 0.55, 0.70, 0.85, 1.00]),
        uni(1.50, vec![0.50, 0.70, 0.90, 1.10, 1.30, 1.50]),
    ])?;
    let f1 = base.price(1.0)?;
    let (sv1, av1) = (
        stripped.implied_vol(1.0, f1)?,
        apo.implied_vol_by_moneyness(1.0, 1.0)?,
    );
    let apo_call = apo.price_apo_option(1.0, apo.average_forward(1.0)?, true)?;
    let bp = CommodityBasisPillar::new;
    let pts = [
        bp(0.25, b1y - 1.10),
        bp(0.75, b1y - 0.35),
        bp(1.50, b1y + 0.70),
    ];
    let pt_b = CommodityBasisPriceCurve::from_add_basis(base.clone(), &pts, true, true)?;
    let (bsp1, boutr1) = (pt_b.basis(1.0)?, pt_b.price(1.0)?);
    let mut strips = Vec::with_capacity(4);
    let from_obs = CommodityAverageBasisPillar::from_observations;
    for (em, off) in [(1, -1.30), (3, -0.85), (6, -0.30), (12, 0.45)] {
        let obs: Vec<f64> = (1..=em).map(|k| k as f64 / 12.0).collect();
        let dfs: Vec<f64> = obs.iter().map(|&t| usd.discount_factor(t)).collect();
        strips.push(from_obs(0.0, em as f64 / 12.0, obs, b1y + off).with_discount_factors(dfs));
    }
    let ab_cfg = CommodityAverageBasisCurveConfig::default()
        .with_interpolation(CommodityBasisInterpolation::PiecewiseLinear);
    let avg_b = CommodityAverageBasisPriceCurve::bootstrap(base, &strips, ab_cfg)?;
    let mut ab_err = 0.0_f64;
    for p in &strips {
        let rep = avg_b.average_basis_spread(&p.observation_times, p.weights.as_deref())?;
        ab_err = ab_err.max((rep - p.quoted_average_basis).abs());
    }
    let avg_outr = avg_b.price(1.0)?;
    let ab_rt = (avg_b.to_basis_curve()?.price(1.0)? - avg_outr).abs();
    Ok(OptionStripperCommodityApoBasisSummary {
        expiries,
        num_strikes: mny.len(),
        stripped_atm_vol_1y: sv1,
        stripped_max_vol_error: v_err,
        stripped_max_fwd_error: f_err,
        stripped_max_df_error: d_err,
        apo_n1_recovery_error: n1_err,
        apo_atm_vol_1y: av1,
        apo_call_price_1y: apo_call,
        apo_vol_reduction_ratio: av1 / sv1,
        base_forward_1y: f1,
        basis_point_spread_1y: bsp1,
        basis_outright_price_1y: boutr1,
        avg_basis_outright_price_1y: avg_outr,
        avg_basis_max_reprice_error: ab_err,
        avg_basis_roundtrip_error: ab_rt,
    })
}

// Pipeline 4: MtM-Reset XCCY Swaps, FX KIKO Duality & Time-Weighted FX Vol
fn eval_mtm_xccy_kiko_vol_weight(c: &EvalCtx<'_>) -> DeskResult<MtmXccyFxKikoVolWeightSummary> {
    use FxKikoTriggerStyle::{IndependentKiAndKo, SequentialKiThenKo, SequentialKoThenKi};
    let (m, usd, usd_p, eur, sp) = (c.m, c.usd, c.usd_p, c.eur, c.sp);
    let as_of = m.ref_date;
    let dc = DayCounter::Act365Fixed;
    let cal = Arc::new(BitsetCalendar::target());
    let (mf, empty) = (BusinessDayConvention::ModifiedFollowing, BTreeMap::new());
    let lcfg = MtmResetLegScheduleConfig {
        accrual_dc: DayCounter::Act360,
        rate_fixing_days: 0,
        rate_fixing_calendar: cal.as_ref(),
        payment_lag_days: 0,
        payment_calendar: cal.as_ref(),
        payment_bdc: mf,
    };
    let dir = MtmResetXccyDirection::PayForeignReceiveDomestic;
    let mk_swap = |y, n, fs, ds| -> DeskResult<DatedMtmResetXccyBasisSwap<f64>> {
        let sc =
            ScheduleBuilder::from_tenor(as_of, Period::Years(y), Period::Months(3), cal.clone())?
                .convention(mf)
                .try_build()?;
        let spec = MtmResetSwapScheduleSpec {
            foreign_schedule: &sc,
            foreign_cfg: &lcfg,
            domestic_schedule: &sc,
            domestic_cfg: &lcfg,
            fx_fixing_days: 0,
            fx_fixing_calendar: cal.as_ref(),
        };
        Ok(DatedMtmResetXccyBasisSwap::try_new(dir, n, fs, ds, &spec)?)
    };

    let (b0, side, mut helpers) = (sp[4], MtmResetXccyBasisQuoteSide::ForeignLeg, Vec::new());
    for (y, q) in [
        (1, b0),
        (2, b0 - 0.0004),
        (3, b0 - 0.0007),
        (5, b0 - 0.0011),
    ] {
        helpers.push(MtmResetXccyBasisHelper::try_new(
            mk_swap(y, 1.0, 0.0, 0.0)?,
            side,
            q,
        )?);
    }
    let bmkt = MtmResetXccyMarket {
        as_of,
        spot_date: as_of,
        spot_fx: m.fx_spots[0],
        domestic_discount: usd,
        domestic_discount_dc: dc.clone(),
        domestic_projection: usd_p,
        domestic_projection_dc: dc.clone(),
        foreign_xccy_discount: eur,
        foreign_xccy_discount_dc: dc.clone(),
        foreign_projection: eur,
        foreign_projection_dc: dc.clone(),
        fx_fixings: &empty,
        domestic_rate_fixings: &empty,
        foreign_rate_fixings: &empty,
        today_fixing: TodayFixing::Forecast,
        include_settlement_payments: true,
    };
    let fxccy = MtmResetXccyBasisHelper::bootstrap_foreign_xccy_curve(&helpers, &bmkt)?;
    let mut h_res = 0.0_f64;
    for h in &helpers {
        h_res = h_res.max(h.npv_residual(&bmkt, &fxccy)?.abs());
    }
    let xmkt = bmkt.with_foreign_xccy(&fxccy);
    let inst = mk_swap(3, 5e6, -0.0020, 0.0005)?;
    let mtm = inst.price(&xmkt)?;
    let legs =
        mtm.constant_leg_npv + mtm.resettable_coupon_leg_npv + mtm.resettable_notional_leg_npv;
    let leg_err = (mtm.npv_domestic - legs).abs();
    let fair = mtm
        .fair_foreign_spread
        .ok_or("missing MtM-XCCY fair foreign spread")?;
    let rt_err = inst
        .with_spreads(fair, inst.domestic_spread)?
        .npv_domestic(&xmkt)?
        .abs();

    let fx_exp = as_of.add_period(Period::Years(1), false);
    let t_fx = dc.year_fraction(as_of, fx_exp, None, None);
    let spot = m.fx_spots[0];
    let (b_ki, b_ko) = ((spot * 0.955).min(1.045), (spot * 1.065).max(1.150));
    let base_kiko = DatedFxKikoBarrierOption {
        as_of,
        expiry_date: fx_exp,
        day_counter: dc.clone(),
        side: FxOptionSide::Call,
        trigger_style: IndependentKiAndKo,
        spot,
        strike: 1.080,
        knock_in_barrier: b_ki,
        knock_out_barrier: b_ko,
        domestic_df: usd.discount_factor(t_fx),
        foreign_df: eur.discount_factor(t_fx),
        volatility: m.fx_vols[0],
        notional_foreign: 1.0,
        already_knocked_in: false,
        already_knocked_out: false,
    };
    let kiko = |style, ki, ko| {
        let mut o = base_kiko.clone();
        (o.trigger_style, o.knock_in_barrier, o.knock_out_barrier) = (style, ki, ko);
        o.price()
    };
    let k_ind = kiko(IndependentKiAndKo, b_ki, b_ko)?;
    let k_sk = kiko(SequentialKiThenKo, b_ki, b_ko)?;
    let k_ks = kiko(SequentialKoThenKi, b_ki, b_ko)?;
    let k_sw = kiko(SequentialKoThenKi, b_ko, b_ki)?;
    let srep_err =
        (k_ind.price - (k_ind.single_knock_out_price - k_ind.double_knock_out_price)).abs();
    let dual_err = (k_sk.price + k_sw.price - k_ind.vanilla_price).abs();

    let mut fri = as_of.add_days(3);
    while fri.weekday() != Weekday::Friday {
        fri = fri.add_days(1);
    }
    let (d1, sat, sun) = (fri.add_days(-1), fri.add_days(1), fri.add_days(2));
    let (ct, cu) = (BitsetCalendar::target(), BitsetCalendar::us_sofr());
    let open = |dt: Date| {
        !matches!(dt.weekday(), Weekday::Saturday | Weekday::Sunday)
            && ct.is_business_day(dt)
            && cu.is_business_day(dt)
    };
    let mut nd = sun.add_days(1);
    while !(open(nd) && open(nd.add_days(1))) {
        nd = nd.add_days(1);
    }
    let (ev, d2, wk) = (
        nd.add_days(1),
        nd.add_days(6),
        [1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0],
    );
    let w = FxVolTimeWeighting::try_new(
        as_of,
        dc.clone(),
        wk,
        vec![(ct, 0.5), (cu, 0.5)],
        BTreeMap::from([(ev, 3.0)]),
    )?;
    let (s1, s2) = (m.fx_vols[0], m.fx_vols[0] * 1.15);
    let vol_at = |dt| w.interpolate_fx_black_vol_by_date(d1, s1, d2, s2, dt);
    let (vfri_s, vsun_s) = (vol_at(fri)?, vol_at(sun)?);
    let tv = |dt: Date| -> DeskResult<f64> {
        let sig = vol_at(dt)?;
        Ok(sig * sig * dc.year_fraction(as_of, dt, None, None))
    };
    let (vf, vs, vu) = (tv(fri)?, tv(sat)?, tv(sun)?);
    let wk_err = (vs - vf).abs().max((vu - vf).abs());
    let ev_rat = (tv(ev)? - tv(nd)?) / (tv(nd)? - tv(nd.add_days(-1))?);
    Ok(MtmXccyFxKikoVolWeightSummary {
        bootstrapped_pillars: fxccy.discounts.len(),
        helper_max_npv_residual: h_res,
        foreign_xccy_df_2y: fxccy.discount_factor(2.0),
        mtm_swap: mtm,
        mtm_leg_decomp_error: leg_err,
        mtm_fair_spread_roundtrip_error: rt_err,
        kiko_independent: k_ind,
        kiko_seq_ki_ko: k_sk,
        kiko_seq_ko_ki: k_ks,
        kiko_static_rep_error: srep_err,
        kiko_koki_duality_error: dual_err,
        fx_vol_friday: vfri_s,
        fx_vol_sunday: vsun_s,
        fx_weekend_var_flat_error: wk_err,
        fx_event_variance_ratio: ev_rat,
    })
}

// Pipeline 5: Numeric 1F LGM Risky Callable Bond, Bond Basket, KO Swap & Rate Digitals
fn eval_lgm_callable_basket_ko_digital(
    c: &EvalCtx<'_>,
) -> DeskResult<LgmCallableBasketKoDigitalSummary> {
    type Ev = LgmCallableBondCallPutEvent;
    let (m, usd, usd_p, eur, cfg, sp) = (c.m, c.usd, c.usd_p, c.eur, c.cfg, c.sp);
    let as_of = m.ref_date;
    let dc = DayCounter::Act365Fixed;
    let cal = Arc::new(BitsetCalendar::null_calendar());
    let (u, b_sp) = (BusinessDayConvention::Unadjusted, sp[3]);
    let issue = as_of.add_period(Period::Months(-3), false);
    let (p1y, p6m) = (Period::Years(1), Period::Months(6));
    let mk_b = |y, cpn, ev| {
        let mat = issue.add_period(Period::Years(y), false);
        LgmCallableBondSpec::from_fixed_schedule(
            issue,
            mat,
            100.0,
            cpn,
            Frequency::Semiannual,
            cal.clone(),
            u,
            dc.clone(),
            ev,
        )
    };
    let (mut calls, mut puts) = (Vec::with_capacity(4), Vec::with_capacity(4));
    for y in 1..=4 {
        let dt = issue.add_period(Period::Years(y), false);
        calls.push(Ev::bermudan_call(dt, LgmCallPutPriceQuote::Clean(100.5)));
        puts.push(Ev::bermudan_put(dt, LgmCallPutPriceQuote::Clean(99.5)));
    }
    let b_pl = mk_b(5, 0.055, vec![])?;
    let b_ca = mk_b(5, 0.055, calls)?;
    let b_pu = mk_b(5, 0.055, puts)?;
    let cr = |h| BondCreditCurve::FlatHazardRate {
        reference_date: as_of,
        hazard_rate: h,
        day_counter: dc.clone(),
    };
    let cred = cr(sp[0]);
    let beng = NumericLgmCallableBondEngine::from_hull_white(
        m.ir_lgm_reversions[0],
        m.ir_lgm_alphas[0],
        cfg.callable_bond_cfg,
    )?;
    let pl = beng.price(&b_pl, as_of, usd, &dc, b_sp, Some(&cred), 0.40)?;
    let ca = beng.price(&b_ca, as_of, usd, &dc, b_sp, Some(&cred), 0.40)?;
    let pu = beng.price(&b_pu, as_of, usd, &dc, b_sp, Some(&cred), 0.40)?;
    let q_ca = LgmCallPutPriceQuote::Dirty(ca.dirty_npv);
    let imp_sp = solve_implied_bond_spread(
        &beng,
        &b_ca,
        as_of,
        usd,
        &dc,
        Some(&cred),
        0.40,
        q_ca,
        (-0.20, 0.50),
    )?;
    let imp_err = (imp_sp - b_sp).abs();
    let (b4, b6) = (mk_b(4, 0.050, vec![])?, mk_b(6, 0.060, vec![])?);
    let mk_c = |iss: &str, id: &str, weight, bond, s, hm, rec| BondBasketConstituent {
        issuer_id: iss.into(),
        bond_id: id.into(),
        weight,
        fx_rate_to_base: 1.0,
        bond,
        static_spread: s,
        credit_curve: Some(cr(sp[0] * hm)),
        recovery_rate: rec,
    };
    let b4c = b4.clone();
    let mut b_eur = mk_c("ISSUER_B", "B_EUR_4Y", 2.5e3, b4c, b_sp * 0.65, 0.55, 0.50);
    b_eur.fx_rate_to_base = m.fx_spots[0];
    let basket_items = vec![
        mk_c("ISSUER_A", "A_4Y", 2e3, b4, b_sp, 0.90, 0.40),
        mk_c("ISSUER_A", "A_5Y", 1.5e3, b_pl, b_sp + 0.0020, 0.90, 0.40),
        b_eur,
        mk_c("ISSUER_C", "C_HY_6Y", 1e3, b6, b_sp + 0.0090, 1.45, 0.30),
    ];
    let curves: Vec<&dyn YieldTermStructure<f64>> = vec![usd, usd, eur, usd];
    let basket = DatedBondBasket::new(basket_items)?.value_with_curves(as_of, &curves, &dc)?;
    let jtd_err = (basket.issuer_jtd.values().sum::<f64>() - basket.total_jtd).abs();
    let s0 = as_of.add_period(p1y, false);
    let sm = as_of.add_period(Period::Years(5), false);
    let lgm = IrLgm1fParametrization::from_hull_white_constant(
        m.ir_lgm_reversions[0],
        m.ir_lgm_alphas[0],
    )?;
    let obs = KnockOutSwapObservable::RemainingSwapRate;
    let bsp = |d, b, dir, reb| KnockOutSwapBarrierSpec {
        observation_date: d,
        barrier: b,
        direction: dir,
        observable: obs,
        rebate: reb,
    };
    let p_ko = |bars| -> DeskResult<KnockOutSwapValuation<f64>> {
        let sw = DatedKnockOutSwap::vanilla(
            SwapType::Payer,
            1e6,
            s0,
            sm,
            0.042,
            p1y,
            p6m,
            &dc,
            &dc,
            cal.as_ref(),
            u,
            0.0,
            0,
            bars,
        )?;
        Ok(sw.price_lgm1f(as_of, &lgm, usd, usd_p, &dc, &cfg.ko_grid_cfg)?)
    };
    let (up, dn) = (KnockOutDirection::UpAndOut, KnockOutDirection::DownAndOut);
    let mut b_bars = Vec::with_capacity(4);
    for y in 1..=4 {
        let dt = as_of.add_period(Period::Years(y), false);
        b_bars.push(bsp(dt, 0.052, up, Some(5e3)));
    }
    let ko_berm = p_ko(b_bars)?;
    let p_up = p_ko(vec![bsp(s0, 0.046, up, None)])?;
    let p_dn = p_ko(vec![bsp(s0, 0.046, dn, None)])?;
    let ko_npv_err = (p_up.npv + p_dn.npv - p_up.vanilla_swap_npv).abs();
    let ko_srv_err = (p_up.survival_probability + p_dn.survival_probability - 1.0).abs();
    let f_est =
        ((usd_p.discount_factor(1.0) / usd_p.discount_factor(1.5) - 1.0) / 0.5).clamp(0.005, 0.20);
    let shift = 0.02;
    let smile = RateDigitalSmile::ShiftedSabr {
        alpha: sp[6] * (f_est + shift).sqrt(),
        beta: 0.5,
        rho: sp[7],
        nu: sp[8],
    };
    let model = RateDigitalSmileModel::ShiftedLognormal { shift };
    let deng = RateDigitalCallSpreadEngine::new(model, smile, 1e-4)?;
    let fe = s0.add_period(p6m, false);
    let t6 = dc.year_fraction(s0, fe, None, None);
    let kc = RateDigitalKind::CashOrNothingCall;
    let kp = RateDigitalKind::CashOrNothingPut;
    let ib_d =
        |k| DatedRateDigitalOption::ibor_digital(k, 0.046, 1e6, true, s0, s0, fe, fe, t6, None);
    let (ic, ip) = (ib_d(kc)?, ib_d(kp)?);
    let d_ic = deng.price(&ic, as_of, usd, usd_p, &dc)?;
    let d_ip = deng.price(&ip, as_of, usd, usd_p, &dc)?;
    let cs_r = deng.price_via_call_spread(&ic, as_of, usd, usd_p, &dc, 1e-5)?;
    let cs_diff = (cs_r.npv - d_ic.npv).abs();
    let con_err = (d_ic.npv + d_ip.npv - 1e6 * d_ic.annuity_or_discount_factor).abs();
    let set = RateDigitalSwaptionSettlement::CashIrrAnnuity;
    let sw_dig = DatedRateDigitalOption::swaption_digital(
        kc,
        0.046,
        100e3,
        true,
        s0,
        s0,
        s0,
        sm,
        p1y,
        p6m,
        &dc,
        &dc,
        cal.as_ref(),
        u,
        set,
    )?;
    let d_sw = deng.price(&sw_dig, as_of, usd, usd_p, &dc)?;
    Ok(LgmCallableBasketKoDigitalSummary {
        plain_bond: pl,
        callable_bond: ca,
        putable_bond: pu,
        callable_implied_spread: imp_sp,
        implied_spread_roundtrip_error: imp_err,
        bond_basket: basket,
        basket_jtd_conservation_error: jtd_err,
        knockout_swap_bermudan: ko_berm,
        knockout_partition_npv_error: ko_npv_err,
        knockout_partition_surv_error: ko_srv_err,
        rate_digital_ibor_call: d_ic,
        rate_digital_ibor_put: d_ip,
        rate_digital_swaption: d_sw,
        rate_digital_call_spread_diff: cs_diff,
        rate_digital_con_parity_error: con_err,
    })
}

// Pipeline 6: Worst-Of Autocallable Swap, Strike-Resettable, FVA & Auto-Delta-Hedge
fn eval_worstof_resettable_fva_autohedge(
    c: &EvalCtx<'_>,
) -> DeskResult<WorstOfResettableFvaAutoHedgeSummary> {
    let (m, usd, cfg) = (c.m, c.usd, c.cfg);
    let (as_of, dc) = (m.ref_date, DayCounter::Act365Fixed);
    let r1 = (-usd.discount_factor(1.0).ln()).clamp(0.002, 0.20);
    let (es, ev) = (m.eq_spots[0], m.eq_vols[0]);
    let (mut sched, mut prev, obs_fn) = (Vec::with_capacity(4), as_of, WorstOfSwapObsDate::new);
    for k in 1..=4 {
        let obs = as_of.add_days(90 * k);
        let yf = dc.year_fraction(prev, obs, None, None);
        sched.push(obs_fn(obs, obs, yf, 0.85, 0.025, Some(1.06), 0.005));
        prev = obs;
    }
    let corr = vec![
        vec![1.0, 0.55, 0.40],
        vec![0.55, 1.0, 0.45],
        vec![0.40, 0.45, 1.0],
    ];
    let spots = [es, es * 0.98, es * 1.02];
    let vols = [ev, (ev * 1.08).min(1.20), (ev * 0.94).max(0.05)];
    let mat_d = as_of.add_days(420);
    let w_mkt = WorstOfSwapMarket::from_flat(
        as_of,
        mat_d,
        dc.clone(),
        r1,
        &spots,
        &[0.015, 0.020, 0.012],
        &vols,
        corr,
    )?;
    let ki = WorstOfSwapKnockInStyle::Bermudan;
    let wof = DatedWorstOfBasketSwap::new(1e6, vec![100.0; 3], sched, true, ki, 0.75, 1.0)?
        .price_qmc(&w_mkt, &cfg.worstof_mc)?;
    let wof_err = (wof.swap_npv
        - (wof.structured_leg_npv - wof.downside_put_npv - wof.funding_leg_npv))
        .abs();
    let ac_prob = wof.autocall_probabilities.iter().sum();
    let (mut rf, mut cy, mut vr) = (Vec::new(), Vec::new(), Vec::new());
    for mo in [3, 6, 12, 24] {
        let d = as_of.add_period(Period::Months(mo), false);
        let t = dc.year_fraction(as_of, d, None, None);
        rf.push((d, usd.discount_factor(t)));
        cy.push((d, (-0.015 * t).exp()));
        vr.push((d, ev * ev * t));
    }
    let eq_mkt = DatedEquityMarket {
        risk_free: EquityDiscountCurve::new(as_of, dc.clone(), rf)?,
        carry: EquityDiscountCurve::new(as_of, dc.clone(), cy)?,
        variance: EquityVarianceCurve::new(as_of, dc.clone(), vr)?,
    };
    let (r_1, r_2) = (as_of.add_days(90), as_of.add_days(180));
    let (r_3, exp) = (as_of.add_days(270), as_of.add_days(365));
    let (call, min_st) = (OptionType::Call, StrikeResetDirection::MinimumStrike);
    let mk_r = |ds| DatedStrikeResettableOption::new(call, min_st, 102.0, 1.0, ds, exp, exp);
    let o1 = mk_r(vec![r_2])?;
    let r1_an = o1.price_analytic_single_reset(as_of, es, &[], &eq_mkt)?;
    let r1_q = o1.price_markov_quadrature(as_of, es, &[], &eq_mkt, &cfg.strike_reset_grid)?;
    let om = mk_r(vec![r_1, r_2, r_3])?;
    let mut grid = cfg.strike_reset_grid;
    let mut r_multi = om.price_markov_quadrature(as_of, es, &[], &eq_mkt, &grid)?;
    // Adding minimum-strike resets cannot hurt a call. Refine coarse interpolation
    // near the spline tail before testing the price bound in snapshot validation.
    let full_grid_points = StrikeResetGridConfig::default().grid_points;
    if r_multi.price < r1_an.price - RESET_ORDER_TOL && grid.grid_points < full_grid_points {
        grid.grid_points = full_grid_points;
        r_multi = om.price_markov_quadrature(as_of, es, &[], &eq_mkt, &grid)?;
    }
    let vol_in = FvaVolInput::SpotVols {
        vol_start: (ev * 0.94).max(0.04),
        vol_expiry: (ev * 1.04).min(1.30),
    };
    let fva_mkt = FvaMarket {
        as_of,
        day_counter: dc,
        spot: es,
        discount_curve: &eq_mkt.risk_free,
        carry_curve: &eq_mkt.carry,
        vol_input: vol_in,
    };
    let (fl, fb, fs_st) = (
        FvaPosition::Long,
        FvaStrikeBasis::Forward,
        FvaPayoffStyle::ForwardStraddlePriceDiff,
    );
    let mk_f = |st, set, sv, n| {
        DatedForwardVolatilityAgreement::new(fl, st, fb, r_2, exp, set, 1.0, sv, n)
    };
    let f_str = mk_f(fs_st, r_2, 0.21, 10e3)?.price(&fva_mkt)?;
    let f_rt = mk_f(fs_st, r_2, f_str.fair_forward_vol, 10e3)?
        .price(&fva_mkt)?
        .npv
        .abs();
    let f_vd = mk_f(FvaPayoffStyle::ForwardVolDiff, exp, 0.21, 500e3)?
        .with_convexity_vol_of_vol(0.40)?
        .price(&fva_mkt)?;
    let heng = AnalyticAutoDeltaHedgedOptionEngine::new(
        call,
        AutoDeltaHedgePosition::Long,
        100.0,
        1.0,
        r1,
        0.015,
        0.20,
    )?
    .with_notional(100.0)?
    .with_transaction_cost_rate(0.0010)?;
    let (ns, dt, rng) = (
        cfg.hedge_steps,
        1.0 / cfg.hedge_steps as f64,
        PhiloxRng::new(0x2026_1530),
    );
    let (mut path, mut sc) = (Vec::with_capacity(ns + 1), es);
    path.push((0.0, sc));
    for step in 0..ns {
        let z = rng.normal4((step / 4) as u64, 0)[step % 4];
        sc *= ((r1 - 0.015 - 0.5 * ev * ev) * dt + ev * dt.sqrt() * z).exp();
        path.push(((step + 1) as f64 * dt, sc));
    }
    let ah = heng.evaluate_path(&path, Some(ev))?;
    let ah_exp = heng.expected_terminal_pnl(es, ev)?;
    let sum_s: f64 = ah
        .steps
        .iter()
        .skip(1)
        .map(|st| st.step_pnl * (r1 * (1.0 - st.time)).exp())
        .sum();
    Ok(WorstOfResettableFvaAutoHedgeSummary {
        worstof_swap: wof,
        worstof_decomp_error: wof_err,
        worstof_total_autocall_prob: ac_prob,
        strike_reset_single_analytic: r1_an,
        strike_reset_single_quad_diff: (r1_an.price - r1_q.price).abs(),
        strike_reset_multi: r_multi,
        fva_straddle: f_str,
        fva_vol_diff: f_vd,
        fva_roundtrip_error: f_rt,
        auto_hedge_step_pnl_conservation_error: (ah.terminal_pnl - sum_s).abs(),
        auto_hedge: ah,
        auto_hedge_expected_pnl: ah_exp,
    })
}

fn scenario_params_for(s: ScenarioKind) -> ScenarioParams {
    use ScenarioKind::*;
    match s {
        Normal => [
            0.02, 0.012, 1.0, 0.0085, -0.0018, 0.0045, 0.24, -0.25, 0.42, 74.0, 0.28, -1.4, 1.35,
            1.0,
        ],
        RatesPlus50Bp => [
            0.021, 0.0125, 1.06, 0.0092, -0.0021, 0.0048, 0.26, -0.22, 0.45, 75.5, 0.29, -1.25,
            1.4, 1.08,
        ],
        CurveInversion => [
            0.0225, 0.0132, 1.12, 0.0098, -0.0023, 0.0051, 0.27, -0.24, 0.47, 73.0, 0.30, -1.45,
            1.5, 1.14,
        ],
        EquityCrashMinus15Pct => [
            0.0255, 0.0145, 1.35, 0.0115, -0.0026, 0.0056, 0.3, -0.35, 0.54, 67.0, 0.36, -2.1, 1.8,
            1.3,
        ],
        CreditWideningPlus100Bp => [
            0.032, 0.0175, 1.55, 0.0165, -0.0034, 0.0068, 0.27, -0.3, 0.5, 71.5, 0.31, -1.75, 1.65,
            1.42,
        ],
        StagflationPlus150Bp => [
            0.0285, 0.016, 1.45, 0.014, -0.003, 0.0062, 0.32, -0.2, 0.56, 88.5, 0.38, -2.6, 1.6,
            1.38,
        ],
    }
}

fn apply_scenario_shock(
    base: &MultiCurveMarketSnapshot,
    s: ScenarioKind,
) -> MultiCurveMarketSnapshot {
    use {MultiCurveInstrument as I, ScenarioKind::*};
    let mut m = base.clone();
    let (dr, eq_s, eq_v, fx_s, fx_v, ir_a, fx_va) = match s {
        Normal => (0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0),
        RatesPlus50Bp => (0.005, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0),
        CurveInversion => (0.0, 0.98, 1.08, 1.01, 1.06, 1.08, 0.0),
        EquityCrashMinus15Pct => (0.0, 0.85, 1.35, 0.97, 1.22, 1.15, 0.0),
        CreditWideningPlus100Bp => (0.0, 0.97, 1.10, 0.99, 1.08, 1.06, 0.015),
        StagflationPlus150Bp => (0.01, 0.92, 1.25, 0.94, 1.25, 1.20, 0.0),
    };
    if s == CurveInversion {
        let as_of = m.ref_date;
        for g in &mut m.curve_groups {
            for (inst, q) in g.instruments.iter().zip(&mut g.quotes) {
                let shift = |end: Date| {
                    let yrs = (end - as_of) as f64 / 365.0;
                    if yrs <= 1.25 {
                        0.0100
                    } else if yrs <= 2.5 {
                        0.0040
                    } else {
                        -0.0025
                    }
                };
                match inst {
                    I::Deposit { end, .. }
                    | I::Fra {
                        fixing_end: end, ..
                    }
                    | I::OisSwap { end, .. }
                    | I::DiscountedIrs { end, .. } => *q += shift(*end),
                    I::OvernightFuture { .. } => *q -= 1.0,
                    _ => {}
                }
            }
        }
    } else if dr != 0.0 {
        for g in &mut m.curve_groups {
            for (inst, q) in g.instruments.iter().zip(&mut g.quotes) {
                match inst {
                    I::Deposit { .. }
                    | I::Fra { .. }
                    | I::OisSwap { .. }
                    | I::DiscountedIrs { .. } => *q += dr,
                    I::OvernightFuture { .. } => *q -= dr * 100.0,
                    _ => {}
                }
            }
        }
    }
    let sc = |v: &mut [f64], f: f64| v.iter_mut().for_each(|x| *x *= f);
    sc(&mut m.eq_spots, eq_s);
    sc(&mut m.eq_vols, eq_v);
    sc(&mut m.fx_spots, fx_s);
    sc(&mut m.fx_vols, fx_v);
    sc(&mut m.ir_lgm_alphas, ir_a);
    m.fx_vols.iter_mut().for_each(|x| *x += fx_va);
    m
}

fn build_default_market(as_of: Date) -> MultiCurveMarketSnapshot {
    let dc = DayCounter::Act365Fixed;
    let opts = GlobalBootstrapOptions {
        accuracy: 1e-13,
        ..GlobalBootstrapOptions::default()
    };
    let y = |n| as_of.add_period(Period::Years(n), false);
    let ois = |n| MultiCurveInstrument::OisSwap {
        curve_idx: 0,
        start: as_of,
        end: y(n),
        frequency: Frequency::Annual,
        day_counter: dc.clone(),
    };
    let irs = |n| MultiCurveInstrument::DiscountedIrs {
        proj_idx: 1,
        disc_idx: 0,
        pillar_curve_idx: 1,
        start: as_of,
        end: y(n),
        fixed_frequency: Frequency::Annual,
        fixed_day_counter: dc.clone(),
        float_frequency: Some(Frequency::Quarterly),
        float_day_counter: Some(dc.clone()),
        curve_day_counter: Some(dc.clone()),
    };
    let mut usd = MultiCurveGroupSpec::new("USD_SOFR_3M", 2).with_options(opts.clone());
    let mut eur = MultiCurveGroupSpec::new("EUR_ESTR", 1).with_options(opts);
    for (n, uo, eo) in [(1, 0.0445, 0.0285), (2, 0.0430, 0.0275)] {
        usd = usd.with_instrument(ois(n), uo);
        eur = eur.with_instrument(ois(n), eo);
    }
    usd = usd
        .with_instrument(irs(1), 0.0470)
        .with_instrument(irs(2), 0.0455);
    MultiCurveMarketSnapshot {
        ref_date: as_of,
        curve_groups: vec![usd, eur],
        fx_spots: vec![1.085],
        ir_lgm_alphas: vec![0.0085, 0.0075],
        ir_lgm_reversions: vec![0.03, 0.025],
        fx_vols: vec![0.105],
        correlations: vec![0.35, -0.18, 0.22],
        eq_spots: vec![100.0],
        eq_vols: vec![0.20],
    }
}

fn build_default_portfolio(as_of: Date) -> Vec<MultiCurveTrade> {
    let dc = DayCounter::Act365Fixed;
    let m18 = as_of.add_period(Period::Months(18), false);
    vec![
        MultiCurveTrade::MultiCurveIrsSwap {
            id: 1,
            curve_group: 0,
            disc_curve_idx: 0,
            proj_curve_idx: 1,
            fx_index: None,
            notional: 1e6,
            fixed_rate: 0.0450,
            start: as_of,
            end: m18,
            fixed_frequency: Frequency::Annual,
            float_frequency: Frequency::Quarterly,
            fixed_dc: dc.clone(),
            float_dc: dc.clone(),
            curve_dc: dc.clone(),
            swap_type: SwapType::Payer,
        },
        MultiCurveTrade::FxForward {
            id: 2,
            dom_curve_group: 0,
            dom_disc_curve_idx: 0,
            for_curve_group: 1,
            for_disc_curve_idx: 0,
            fx_index: 0,
            foreign_notional: 8e5,
            strike_rate: 1.095,
            maturity_date: m18,
            curve_dc: dc,
            long_foreign: true,
        },
    ]
}
