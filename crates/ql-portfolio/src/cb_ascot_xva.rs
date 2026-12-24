//! Lattice and prepared three-factor surface ASCOT exposure/XVA engines.
//!
//! In the legacy lattice the equity follows GBM; issuer default terminates the CB at recovery of par
//! and the ASCOT at zero. Cashflows snap to the nearest grid date; exercise
//! windows are observed on grid dates. Notice periods, rolling triggers, resets,
//! discrete dividends and settlement lags must not be flattened into these views.

use ccb::{
    HybridCbChebyshevSurface, HybridCbConditionalState, HybridCbEventSide, HybridCbPathPoint,
    PreparedHybridCbModel,
};
use ql_curves::{DiscountCurve, YieldTermStructure};
use ql_math::{PhiloxRng, brent_solve, norm_cdf};

pub mod basel_endgame_pillar1_bnb;
pub mod capital_margin_bnb;
pub mod frtb_ctp_ima_bnb;
pub mod frtb_drc_clearing_bnb;
pub mod qccp_clearing_frtb_bnb;
pub mod sa_cva_collateral_bnb;
pub mod xcy_curve_quote;
pub use basel_endgame_pillar1_bnb::*;
#[doc(hidden)]
pub use capital_margin_bnb as capital_margin_bnb_v15;
pub use capital_margin_bnb::*;
pub use frtb_ctp_ima_bnb::*;
pub use frtb_drc_clearing_bnb::*;
#[doc(hidden)]
pub use qccp_clearing_frtb_bnb as qccp_clearing_frtb_bnb_v17;
pub use qccp_clearing_frtb_bnb::*;
#[doc(hidden)]
pub use sa_cva_collateral_bnb as sa_cva_collateral_bnb_v16;
pub use sa_cva_collateral_bnb::*;
#[doc(hidden)]
pub use xcy_curve_quote as xcy_curve_quote_v15;
pub use xcy_curve_quote::*;

pub use ccb::ParameterResponseSource;
use ccb::SensitivityImScalar;

mod ascot_core;
mod credit_stress_compression;
mod margin_and_incremental;
mod netting_set;
mod predeal_and_routing;
mod spot_block;

pub use ascot_core::*;
pub use credit_stress_compression::*;
pub use margin_and_incremental::*;
pub use netting_set::*;
pub use predeal_and_routing::*;
pub use spot_block::*;

use ascot_core::{
    AscotBasis, PairMoments, annuity, hybrid_continuation, nonnegative, ordered_positive,
};
use credit_stress_compression::{
    CreditThresholdHistory, compression_inputs, mean_rows, preserves_claim, row_statistics,
    same_unit_responses, stress_status, stress_usage, valid_se,
};
use margin_and_incremental::{
    LedgerNode, LedgerRun, MARGIN_LANES, MarginCache, MarginCacheData, MarginDual, MarginNode,
    MarginPathLaw, MarginPathRisk, MarginRun, OwnedMarginConfig, checked_margin_jet,
    fit_netting_policy, margin_active, paired_margin_se,
};
use netting_set::{
    NettingAction, NettingPayment, NettingPolicySelection, NettingQueries, NettingTradeView,
    NettingUnitNode, annuity_derivative, netting_identity, netting_input, netting_near,
    resolve_rolled_contract, resolve_trade_mark_contexts, valid_euler_scaling,
    valid_nonnegative_profiles, valid_profile_changes,
};
use predeal_and_routing::{
    OwnedParameterResponse, OwnedSettlementCash, install_cash_tapes, same_timestamp, third_entry,
    valid_risk_channel_status, validate_cash_payment,
};

mod cross_factor;
pub use cross_factor::*;

pub mod curve_quote;
#[doc(hidden)]
pub use curve_quote as curve_quote_v14;
pub use curve_quote::*;

mod quote_novation;
pub use quote_novation::*;

pub mod upfront_novation;
#[doc(hidden)]
pub use upfront_novation as upfront_novation_v14;
pub use upfront_novation::*;

#[doc(hidden)]
pub mod __test_support {
    use super::*;
    use std::collections::BTreeMap;
    use std::ops::Range;

    pub type AscotBasis = super::ascot_core::AscotBasis;

    pub fn hybrid_continuation(
        coeff: &AscotBasis,
        basis: &AscotBasis,
    ) -> Result<f64, AscotXvaError> {
        super::ascot_core::hybrid_continuation(coeff, basis)
    }

    pub fn polynomial_ascot_jet(coeff: &AscotBasis, basis: &AscotBasis) -> ccb::ChebyshevJet3D {
        super::margin_and_incremental::polynomial_ascot_jet(coeff, basis)
    }

    pub fn cluster_times(times: Vec<f64>, preferred: &[f64]) -> (Vec<f64>, BTreeMap<u64, usize>) {
        super::predeal_and_routing::cluster_times(times, preferred)
    }

    pub fn contract_dual2(
        jet: ccb::ChebyshevJet3DOrder3,
        q: [ql_ad::Dual2<3>; 3],
    ) -> (ql_ad::Dual2<3>, [ql_ad::Dual2<3>; 3]) {
        super::cross_factor::contract(jet, q)
    }

    pub struct QuoteBest {
        pub rank: usize,
        pub indices: Vec<usize>,
        pub objective: f64,
        pub compressed: f64,
        pub novated: f64,
        pub fees: f64,
        pub limits: Vec<f64>,
    }

    pub fn quote_improves(
        objective: f64,
        compressed: f64,
        novated: f64,
        rank: usize,
        b: &QuoteBest,
    ) -> bool {
        let inner = super::quote_novation::QuoteBest {
            rank: b.rank,
            indices: b.indices.clone(),
            objective: b.objective,
            compressed: b.compressed,
            novated: b.novated,
            fees: b.fees,
            limits: b.limits.clone(),
        };
        super::quote_novation::quote_improves(objective, compressed, novated, rank, &inner)
    }

    #[derive(Clone, Copy, Debug, PartialEq)]
    pub struct SaInterval(pub CapitalCertifiedIntervalV15);

    impl SaInterval {
        pub fn point(x: f64) -> Self {
            Self(super::sa_cva_collateral_bnb::I::point(x).0)
        }
        pub fn raw(a: f64, b: f64) -> Self {
            Self(super::sa_cva_collateral_bnb::I::raw(a, b).0)
        }
        pub fn ends(self) -> Option<(f64, f64)> {
            super::sa_cva_collateral_bnb::I(self.0).ends()
        }
        pub fn hull(self, rhs: Self) -> Self {
            Self(
                super::sa_cva_collateral_bnb::I(self.0)
                    .hull(super::sa_cva_collateral_bnb::I(rhs.0))
                    .0,
            )
        }
        pub fn abs(self) -> Self {
            Self(super::sa_cva_collateral_bnb::I(self.0).abs().0)
        }
        pub fn positive(self) -> Self {
            Self(super::sa_cva_collateral_bnb::I(self.0).positive().0)
        }
        pub fn sqrt(self) -> Self {
            Self(super::sa_cva_collateral_bnb::I(self.0).sqrt().0)
        }
        pub fn sqr(self) -> Self {
            Self(super::sa_cva_collateral_bnb::I(self.0).sqr().0)
        }
    }

    impl std::ops::Add for SaInterval {
        type Output = Self;
        fn add(self, rhs: Self) -> Self {
            Self(
                (super::sa_cva_collateral_bnb::I(self.0) + super::sa_cva_collateral_bnb::I(rhs.0))
                    .0,
            )
        }
    }
    impl std::ops::Sub for SaInterval {
        type Output = Self;
        fn sub(self, rhs: Self) -> Self {
            Self(
                (super::sa_cva_collateral_bnb::I(self.0) - super::sa_cva_collateral_bnb::I(rhs.0))
                    .0,
            )
        }
    }
    impl std::ops::Mul for SaInterval {
        type Output = Self;
        fn mul(self, rhs: Self) -> Self {
            Self(
                (super::sa_cva_collateral_bnb::I(self.0) * super::sa_cva_collateral_bnb::I(rhs.0))
                    .0,
            )
        }
    }
    impl std::ops::Div for SaInterval {
        type Output = Self;
        fn div(self, rhs: Self) -> Self {
            Self(
                (super::sa_cva_collateral_bnb::I(self.0) / super::sa_cva_collateral_bnb::I(rhs.0))
                    .0,
            )
        }
    }

    pub struct SaIntervalWorkspace(super::sa_cva_collateral_bnb::SaIntervalWorkspace);
    impl SaIntervalWorkspace {
        pub fn new(p: &ql_xva::PreparedSaCvaV16) -> Self {
            Self(super::sa_cva_collateral_bnb::SaIntervalWorkspace::new(p))
        }
    }

    pub fn sa_interval(
        p: &ql_xva::PreparedSaCvaV16,
        cva: &[SaInterval],
        hedges: &[SaInterval],
        w: &mut SaIntervalWorkspace,
    ) -> SaInterval {
        let cva_i: Vec<_> = cva
            .iter()
            .map(|x| super::sa_cva_collateral_bnb::I(x.0))
            .collect();
        let hedges_i: Vec<_> = hedges
            .iter()
            .map(|x| super::sa_cva_collateral_bnb::I(x.0))
            .collect();
        SaInterval(super::sa_cva_collateral_bnb::sa_interval(p, &cva_i, &hedges_i, &mut w.0).0)
    }

    pub fn sa_cva_tie_cmp(
        a: &SaCvaDecisionV16,
        av: f64,
        b: &SaCvaDecisionV16,
        bv: f64,
    ) -> std::cmp::Ordering {
        super::sa_cva_collateral_bnb::tie_cmp(a, av, b, bv)
    }

    pub struct DrcIvScratch(super::qccp_clearing_frtb_bnb::IvScratch);
    impl DrcIvScratch {
        pub fn new(q: usize) -> Self {
            Self(super::qccp_clearing_frtb_bnb::IvScratch::new(q))
        }
    }

    #[derive(Clone, Copy)]
    pub struct DrcBlockCoords {
        pub route_idx: usize,
        pub book_idx: usize,
        pub lot_idx: usize,
        pub overlay_idx: usize,
    }

    #[derive(Clone, Copy)]
    pub struct DrcSubtreeBounds {
        pub route_cap_lo: f64,
        pub route_cap_hi: f64,
        pub obj_lo: f64,
        pub obj_hi: f64,
    }

    pub fn drc_prepared_axes<const Q: usize>(
        p: &PreparedFrtbDrcClearingBnb<Q>,
    ) -> &FrtbDrcClearingAxes {
        super::frtb_drc_clearing_bnb::prepared_axes(p)
    }

    pub fn drc_iv_eval_subtree<const Q: usize>(
        p: &PreparedFrtbDrcClearingBnb<Q>,
        block: DrcBlockCoords,
        h_range: Range<usize>,
        a_range: Range<usize>,
        f_range: Range<usize>,
        scratch: &mut DrcIvScratch,
    ) -> Option<DrcSubtreeBounds> {
        let b = super::frtb_drc_clearing_bnb::BlockCoords {
            route_idx: block.route_idx,
            book_idx: block.book_idx,
            lot_idx: block.lot_idx,
            overlay_idx: block.overlay_idx,
        };
        super::frtb_drc_clearing_bnb::iv_eval_subtree(
            p,
            b,
            h_range,
            a_range,
            f_range,
            &mut scratch.0,
        )
        .map(|sb| DrcSubtreeBounds {
            route_cap_lo: sb.route_cap_lo,
            route_cap_hi: sb.route_cap_hi,
            obj_lo: sb.obj_lo,
            obj_hi: sb.obj_hi,
        })
    }

    pub fn drc_eval_leaf_scalar<const Q: usize>(
        p: &PreparedFrtbDrcClearingBnb<Q>,
        block: DrcBlockCoords,
        hedge: usize,
        account: usize,
        fund: usize,
    ) -> Result<(f64, f64), FrtbDrcClearingBnbError> {
        let b = super::frtb_drc_clearing_bnb::BlockCoords {
            route_idx: block.route_idx,
            book_idx: block.book_idx,
            lot_idx: block.lot_idx,
            overlay_idx: block.overlay_idx,
        };
        let rank = super::frtb_drc_clearing_bnb::encode_indices(p, b, hedge, account, fund);
        let dec = super::frtb_drc_clearing_bnb::decode(p, rank);
        super::frtb_drc_clearing_bnb::eval_leaf_route_and_objective_scalar(p, &dec)
    }

    pub struct CtpImaBnbScratch(super::frtb_ctp_ima_bnb::BnbScratch);
    impl CtpImaBnbScratch {
        pub fn new(q: usize) -> Self {
            Self(super::frtb_ctp_ima_bnb::BnbScratch::new(q))
        }
    }

    #[derive(Clone, Debug)]
    pub struct CtpImaBoxRange {
        pub r: Range<usize>,
        pub c: Range<usize>,
        pub d: Range<usize>,
        pub n: Range<usize>,
        pub h: Range<usize>,
        pub a: Range<usize>,
        pub f: Range<usize>,
    }

    #[derive(Clone, Copy, Debug)]
    pub struct CtpImaGridIndices {
        pub r: usize,
        pub c: usize,
        pub d: usize,
        pub n: usize,
        pub h: usize,
        pub a: usize,
        pub f: usize,
    }

    #[derive(Clone, Copy, Debug)]
    pub struct CtpImaSubtreeBounds {
        pub reg_cap_lo: f64,
        pub reg_cap_hi: f64,
        pub obj_lo: f64,
        pub obj_hi: f64,
    }

    pub fn ctp_ima_prepared_axes<const Q: usize>(
        p: &PreparedFrtbCtpImaBnb<Q>,
    ) -> &FrtbCtpImaBnbAxes {
        super::frtb_ctp_ima_bnb::prepared_axes(p)
    }

    pub fn ctp_ima_iv_eval_box<const Q: usize>(
        p: &PreparedFrtbCtpImaBnb<Q>,
        bx: &CtpImaBoxRange,
        scratch: &mut CtpImaBnbScratch,
    ) -> Result<Option<CtpImaSubtreeBounds>, FrtbCtpImaBnbError> {
        let inner = super::frtb_ctp_ima_bnb::BoxRange {
            r: bx.r.clone(),
            c: bx.c.clone(),
            d: bx.d.clone(),
            n: bx.n.clone(),
            h: bx.h.clone(),
            a: bx.a.clone(),
            f: bx.f.clone(),
        };
        Ok(
            super::frtb_ctp_ima_bnb::iv_eval_box(p, &inner, &mut scratch.0)?.map(|sb| {
                CtpImaSubtreeBounds {
                    reg_cap_lo: sb.reg_cap_lo,
                    reg_cap_hi: sb.reg_cap_hi,
                    obj_lo: sb.obj_lo,
                    obj_hi: sb.obj_hi,
                }
            }),
        )
    }

    pub fn ctp_ima_check_leaf_scalar_totals<const Q: usize>(
        p: &PreparedFrtbCtpImaBnb<Q>,
        idx: CtpImaGridIndices,
        scratch: &mut CtpImaBnbScratch,
    ) -> Result<Option<(f64, f64)>, FrtbCtpImaBnbError> {
        let inner = super::frtb_ctp_ima_bnb::GridIndices {
            r: idx.r,
            c: idx.c,
            d: idx.d,
            n: idx.n,
            h: idx.h,
            a: idx.a,
            f: idx.f,
        };
        super::frtb_ctp_ima_bnb::check_leaf_scalar_totals(p, inner, &mut scratch.0)
    }

    // Capital Margin B&B internal test helpers.
    pub fn cap_endpoint_bounds(
        lower: [Option<f64>; 4],
        upper: [Option<f64>; 4],
    ) -> CapitalCertifiedIntervalV15 {
        super::capital_margin_bnb::endpoint_bounds(lower, upper)
    }
    pub fn cap_mul_outward_down(x: f64, y: f64) -> Option<f64> {
        super::capital_margin_bnb::mul_outward_down(x, y)
    }
    pub fn cap_mul_outward_up(x: f64, y: f64) -> Option<f64> {
        super::capital_margin_bnb::mul_outward_up(x, y)
    }
    pub fn cap_div_outward_down(x: f64, y: f64) -> Option<f64> {
        super::capital_margin_bnb::div_outward_down(x, y)
    }
    pub fn cap_div_outward_up(x: f64, y: f64) -> Option<f64> {
        super::capital_margin_bnb::div_outward_up(x, y)
    }
    pub fn cap_hull_f64<const VALIDATED: bool>(values: &[f64]) -> CapitalCertifiedIntervalV15 {
        super::capital_margin_bnb::hull_f64::<VALIDATED>(values)
    }
    pub fn cap_equal_bits(a: &[f64], b: &[f64]) -> bool {
        super::capital_margin_bnb::equal_bits(a, b)
    }
    pub fn cap_set_financials(
        set: &ql_xva::sa_ccr_capital::SaCcrNettingSetReportV15<f64>,
    ) -> [f64; 8] {
        super::capital_margin_bnb::set_financials(set)
    }
    pub fn cap_decode_option_kind_v15(
        bits: u8,
    ) -> Option<ql_xva::sa_ccr_capital::SaCcrOptionKindV15> {
        super::capital_margin_bnb::decode_option_kind_v15(bits)
    }
    pub fn cap_scalar_option_delta(
        kind: u8,
        sign: f64,
        vol: f64,
        tau: f64,
        forward: f64,
        strike: f64,
    ) -> f64 {
        super::capital_margin_bnb::scalar_option_delta(kind, sign, vol, tau, forward, strike)
    }
    pub fn cap_source_binding_reader_bytes_match(expected: &[u8], values: &[u8]) -> bool {
        super::capital_margin_bnb::source_binding_reader_bytes_match(expected, values)
    }
    pub fn cap_prepared_source_words_len(p: &PreparedCapitalMarginGridV15) -> usize {
        p.source_words_len()
    }
    pub fn cap_prepared_source_bytes_len(p: &PreparedCapitalMarginGridV15) -> usize {
        p.source_bytes_len()
    }
    pub fn cap_prepared_source_word_flipped_matches(
        p: &PreparedCapitalMarginGridV15,
        index: usize,
        spec: &CapitalMarginBnbSpecV15,
    ) -> bool {
        p.source_word_flipped_matches(index, spec)
    }
    pub fn cap_prepared_source_byte_flipped_matches(
        p: &PreparedCapitalMarginGridV15,
        index: usize,
        spec: &CapitalMarginBnbSpecV15,
    ) -> bool {
        p.source_byte_flipped_matches(index, spec)
    }
    pub fn cap_prepared_check_binding(
        p: &PreparedCapitalMarginGridV15,
        spec: &CapitalMarginBnbSpecV15,
    ) -> Result<(), CapitalMarginErrorV15> {
        p.check_binding(spec)
    }
    pub struct CapBoxBounds {
        pub required_capital: CapitalCertifiedIntervalV15,
        pub per_csa_capital: Vec<CapitalCertifiedIntervalV15>,
        pub cap_infeasible: bool,
    }
    pub struct CapSubrangeBounds {
        pub capital: CapitalCertifiedIntervalV15,
        pub objective: CapitalCertifiedIntervalV15,
        pub cap_infeasible: bool,
    }
    pub fn cap_prepared_subrange_bounds(
        p: &PreparedCapitalMarginGridV15,
        start: usize,
        end: usize,
    ) -> CapSubrangeBounds {
        let b = p.subrange_bounds(start, end);
        CapSubrangeBounds {
            capital: b.capital,
            objective: b.objective,
            cap_infeasible: b.cap_infeasible,
        }
    }
    pub fn cap_prepared_box_bounds(
        p: &PreparedCapitalMarginGridV15,
        start: usize,
        end: usize,
        need_per_csa: bool,
    ) -> Option<CapBoxBounds> {
        p.box_bounds(start, end, need_per_csa)
            .map(|b| CapBoxBounds {
                required_capital: b.required_capital,
                per_csa_capital: b.per_csa_capital,
                cap_infeasible: b.cap_infeasible,
            })
    }
    pub fn cap_prepared_grids_len(p: &PreparedCapitalMarginGridV15) -> usize {
        p.grids_for_test().len()
    }
    pub fn cap_prepared_all_grids_singleton(p: &PreparedCapitalMarginGridV15) -> bool {
        p.grids_for_test().iter().all(|g| g.candidates == 1)
    }
    pub fn cap_prepared_grid_eval_at(
        p: &PreparedCapitalMarginGridV15,
        rank: usize,
    ) -> Result<
        (
            ql_xva::sa_ccr_capital::SaCcrCapitalV15Report<f64>,
            (f64, bool),
        ),
        CapitalMarginErrorV15,
    > {
        let (grid, cand) = p.grid_at(rank);
        Ok((grid.evaluate(cand)?, grid.evaluate_candidate_fast(cand)?))
    }
    pub fn cap_prepared_grid0_eval(
        p: &PreparedCapitalMarginGridV15,
        index: usize,
    ) -> Result<ql_xva::sa_ccr_capital::SaCcrCapitalV15Report<f64>, CapitalMarginErrorV15> {
        p.grids_for_test()[0].evaluate(index)
    }

    pub struct CapCompiledGrid(super::capital_margin_bnb::CompiledCapitalGridV15);
    impl CapCompiledGrid {
        pub fn compile(specs: &[ql_xva::sa_ccr_capital::SaCcrCapitalV15Spec<f64>]) -> Option<Self> {
            super::capital_margin_bnb::CompiledCapitalGridV15::compile(specs).map(Self)
        }
        pub fn evaluate(
            &self,
            index: usize,
        ) -> Result<ql_xva::sa_ccr_capital::SaCcrCapitalV15Report<f64>, CapitalMarginErrorV15>
        {
            self.0.evaluate(index)
        }
        pub fn evaluate_candidate_fast(
            &self,
            index: usize,
        ) -> Result<(f64, bool), CapitalMarginErrorV15> {
            self.0.evaluate_candidate_fast(index)
        }
        pub fn box_bounds_range(
            &self,
            start: usize,
            end: usize,
            need_per_csa: bool,
        ) -> Option<CapBoxBounds> {
            self.0
                .box_bounds_range(start, end, need_per_csa)
                .map(|b| CapBoxBounds {
                    required_capital: b.required_capital,
                    per_csa_capital: b.per_csa_capital,
                    cap_infeasible: b.cap_infeasible,
                })
        }
        pub fn trade_notional_at(&self, set_idx: usize, trade_idx: usize, rank: usize) -> f64 {
            let offset = self.0.netting_sets[set_idx].trades[trade_idx].input_offset;
            self.0.values::<1>(offset, rank)[0]
        }
        pub fn trade0_delta_interval(
            &self,
            start: usize,
            end: usize,
            tau: CapitalCertifiedIntervalV15,
        ) -> CapitalCertifiedIntervalV15 {
            let trade = &self.0.netting_sets[0].trades[0];
            let mask = self.0.option_kind_mask(trade, start, end);
            self.0.trade_delta_interval(trade, start, end, tau, mask)
        }
    }
}
