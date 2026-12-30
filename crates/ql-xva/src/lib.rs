#![feature(portable_simd)]

pub mod sa_cva;
#[doc(hidden)]
pub use sa_cva as sa_cva_v16;
pub use sa_cva::*;

pub mod sa_ccr_capital;
#[doc(hidden)]
pub use sa_ccr_capital as sa_ccr_capital_v15;
pub use sa_ccr_capital::{
    FrtbJumpToDefaultPositionV15, RegulatoryProfile, RegulatoryProfileV15, SaCcrAssetClassV15,
    SaCcrCapStatus, SaCcrCapStatusV15, SaCcrCapitalAssetClass, SaCcrCapitalCaps,
    SaCcrCapitalCapsV15, SaCcrCapitalError, SaCcrCapitalReport, SaCcrCapitalSpec,
    SaCcrCapitalTrade, SaCcrCapitalV15Error, SaCcrCapitalV15Report, SaCcrCapitalV15Spec,
    SaCcrMarginAgreement, SaCcrMarginAgreementV15, SaCcrNettingSetReport, SaCcrNettingSetReportV15,
    SaCcrNettingSetSpec, SaCcrNettingSetSpecV15, SaCcrOptionKind, SaCcrOptionKindV15,
    SaCcrTradeV15, try_evaluate_sa_ccr_capital, try_evaluate_sa_ccr_capital_v15,
};

pub mod chebyshev;
pub mod cube;
pub mod frtb;
pub mod frtb_drc;

pub mod frtb_sbm_qccp;
pub use frtb_drc::*;
#[doc(hidden)]
pub use frtb_sbm_qccp as frtb_sbm_qccp_v17;
pub use frtb_sbm_qccp::{
    FRTB_SBM_PROOF_SCOPE_V17, FRTB_SBM_QCCP_VERSION_V17, FrtbRraoReport, FrtbRraoReportV17,
    FrtbSbmBucket, FrtbSbmBucketV17, FrtbSbmInterBucketCorrelation,
    FrtbSbmInterBucketCorrelationV17, FrtbSbmKink, FrtbSbmKinkKind, FrtbSbmKinkKindV17,
    FrtbSbmKinkV17, FrtbSbmQccpError, FrtbSbmQccpErrorV17, FrtbSbmQccpReport, FrtbSbmQccpReportV17,
    FrtbSbmRegulatoryProfile, FrtbSbmRegulatoryProfileV17, FrtbSbmReport, FrtbSbmReportV17,
    FrtbSbmRiskClass, FrtbSbmRiskClassV17, FrtbSbmRiskType, FrtbSbmRiskTypeV17, FrtbSbmScenario,
    FrtbSbmScenarioCharge, FrtbSbmScenarioChargeV17, FrtbSbmScenarioV17, FrtbSbmSpec,
    FrtbSbmSpecV17, QccpAccountEad, QccpAccountEadV17, QccpClientProtection,
    QccpClientProtectionV17, QccpDefaultFund, QccpDefaultFundV17, QccpMemberCharge,
    QccpMemberChargeV17, QccpRegulatoryProfile, QccpRegulatoryProfileV17, QccpReport,
    QccpReportV17, QccpSpec, QccpSpecV17, QccpSubAccountIdentity, QccpSubAccountIdentityV17,
    psi_v17, scenario_correlation_v17, try_compute_frtb_sbm, try_compute_frtb_sbm_qccp,
    try_compute_frtb_sbm_qccp_v17, try_compute_frtb_sbm_v17, try_compute_qccp,
    try_compute_qccp_v17,
};

pub mod metrics;
pub mod saccr;
pub mod simm;
pub use chebyshev::{
    AlbaneseCrepeyZeronBalanceSheetXvaReport, AlbaneseCrepeyZeronBalanceSheetXvaSpec,
    BalanceSheetXvaDiagnosticsV16, Chebyshev3DEval, Chebyshev3DValueGradient,
    ChebyshevInterpolant1D, ChebyshevJet3D, ChebyshevJet3DOrder3, ChebyshevTensor2D,
    ChebyshevTensor3D, DimMvaReport, compute_bruteforce_dim_and_mva, compute_chebyshev_dim_and_mva,
    evaluate_albanese_crepey_zeron_balance_sheet_xva,
    try_evaluate_albanese_crepey_zeron_balance_sheet_xva,
};
pub use cube::*;
pub use frtb::*;
pub use metrics::*;
pub use saccr::*;
pub use simm::{
    CheckedCrossClassImModel, CheckedSensitivityImModel, CrossClassImResult, DynamicSimmMvaReport,
    DynamicSimmMvaSpec, GregoryBilateralSimmVsCcpMvaReport, GregoryBilateralSimmVsCcpMvaSpec,
    SensitivityImFactor, SensitivityImResult, SensitivityImScalar, SensitivityImStatus, SimmBucket,
    SimmDiagnosticsV16, SimmRiskClass, compute_dynamic_simm_mva_and_spike, compute_isda_simm,
    compute_isda_simm_6_risk_classes, evaluate_gregory_bilateral_simm_vs_ccp_mva,
    try_compute_isda_simm, try_compute_isda_simm_6_risk_classes,
    try_evaluate_gregory_bilateral_simm_vs_ccp_mva,
};
pub mod csa_and_wwr;
pub use csa_and_wwr::*;

pub mod bucketed_margin;
#[doc(hidden)]
pub use bucketed_margin as bucketed_margin_v14;
pub use bucketed_margin::*;

pub mod frtb_sec_ctp;
pub use frtb_sec_ctp::*;

pub mod frtb_ima;
pub use frtb_ima::*;
pub mod frtb_ima_attribution;
pub use frtb_ima_attribution::*;

pub mod xva_bsde_simm;
pub use xva_bsde_simm::*;
pub mod basel_endgame;
pub use basel_endgame::*;

pub mod liquidity_ratios;
pub use liquidity_ratios::*;

pub mod operational_risk_sma;
pub use operational_risk_sma::*;

pub mod capital_buffers;
pub use capital_buffers::*;

pub mod cryptoasset_exposures;
pub use cryptoasset_exposures::*;
pub mod credit_risk_standardized;
pub use credit_risk_standardized::*;
pub mod credit_risk_mitigation;
pub use credit_risk_mitigation::*;

pub mod large_exposures;
pub use large_exposures::*;

pub mod cam_amc_cube;
pub use cam_amc_cube::*;

pub mod crif_simm;
pub use crif_simm::*;

pub mod collateral_and_allocation;
pub use collateral_and_allocation::*;

pub mod cg_xva_sensi;
pub use cg_xva_sensi::*;

pub mod cg_xva_extensions;
pub use cg_xva_extensions::*;

pub mod cg_xva_checkpoint;
pub use cg_xva_checkpoint::*;

pub mod cg_xva_simd_aad;
pub use cg_xva_simd_aad::*;

pub mod cg_xva_csa_wwr_predeal;
pub use cg_xva_csa_wwr_predeal::*;

pub mod dim_and_dynamic_credit_xva;
pub use dim_and_dynamic_credit_xva::*;

pub mod dynamic_simm_and_smrc;
pub use dynamic_simm_and_smrc::*;

pub mod fhs_ccp_margin;
pub use fhs_ccp_margin::*;

pub mod dynamic_capital_kva;
pub use dynamic_capital_kva::*;

#[inline]
pub(crate) fn bachelier_pos_mean<T: ql_ad::Real>(mu: T, sigma: T) -> T {
    if sigma.val() == 0.0 {
        return mu.max_val(T::zero());
    }
    // Keep the historical signed continuation for negative widths.
    let sign = if sigma.val() < 0.0 { -1.0 } else { 1.0 };
    ql_vol::bachelier_price(mu * sign, T::zero(), sigma * sign, T::one(), T::one(), true) * sign
}
