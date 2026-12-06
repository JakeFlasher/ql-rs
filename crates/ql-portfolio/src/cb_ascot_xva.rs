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

#[cfg(test)]
mod margin_jet_tests {
    use super::margin_and_incremental::polynomial_ascot_jet;
    use super::*;
    #[test]
    fn ascot_regression_uses_the_actual_rate_basis_and_all_mixed_entries() {
        let coefficients =
            AscotBasis::from_row_slice(&[10.0, 2.0, 3.0, 4.0, 0.5, 0.7, 0.9, 1.1, 1.3, 1.7]);
        let basis = |q: [f64; 3]| {
            let [x, z, y] = [q[0], 10.0 * q[1], q[2]];
            AscotBasis::from_row_slice(&[1.0, x, z, y, x * x, z * z, y * y, x * z, x * y, z * y])
        };
        let q = [0.2, 0.03, -0.1];
        let jet = polynomial_ascot_jet(&coefficients, &basis(q));
        for (a, b) in jet
            .hessian_upper
            .into_iter()
            .zip([1.0, 11.0, 1.3, 140.0, 17.0, 1.8])
        {
            assert!((a - b).abs() < 1e-13);
        }
        for i in 0..3 {
            for h in [1e-4, 5e-5, 2e-4] {
                let mut up = q;
                let mut dn = q;
                up[i] += h;
                dn[i] -= h;
                let fd = (hybrid_continuation(&coefficients, &basis(up)).unwrap()
                    - hybrid_continuation(&coefficients, &basis(dn)).unwrap())
                    / (2.0 * h);
                assert!((fd - jet.gradient[i]).abs() < 1e-9);
            }
        }
        assert_eq!(
            polynomial_ascot_jet(&(-coefficients), &basis(q)),
            ccb::ChebyshevJet3D::default()
        );
    }
}

#[cfg(test)]
mod canonical_clock_tests {
    use super::predeal_and_routing::cluster_times;

    #[test]
    fn clusters_use_native_representatives_and_keep_nontransitive_aliases() {
        let call = 219.0 / 365.0;
        let expiry = 73.0 / 365.0 + 146.0 / 365.0;
        let future = expiry + 1e-9;
        for order in [[call, expiry, future], [future, expiry, call]] {
            let (times, aliases) = cluster_times(order.to_vec(), &[call]);
            assert_eq!(times, [call, future]);
            assert_eq!(aliases[&expiry.to_bits()], aliases[&call.to_bits()]);
            assert_ne!(aliases[&future.to_bits()], aliases[&call.to_bits()]);
        }
        let a = 0.6;
        let b = a + 4.0 * f64::EPSILON;
        let c = a + 8.0 * f64::EPSILON;
        let (times, aliases) = cluster_times(vec![c, b, a], &[b]);
        assert_eq!(times, [b, c]);
        assert_eq!(aliases[&a.to_bits()], 0);
        assert_eq!(aliases[&c.to_bits()], 1);
        let (times, aliases) = cluster_times(vec![-0.0, 0.0], &[0.0]);
        assert_eq!(times[0].to_bits(), 0.0_f64.to_bits());
        assert_eq!(aliases[&(-0.0_f64).to_bits()], aliases[&0.0_f64.to_bits()]);
    }
}
