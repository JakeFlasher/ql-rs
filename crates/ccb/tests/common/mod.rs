#![allow(dead_code)]

use ccb::*;
use std::collections::{BTreeMap, BTreeSet};

fn actor(id: &str) -> ActorIdV11 {
    ActorIdV11(id.into())
}

pub fn empty_reorg_state() -> ReorgStateV11 {
    ReorgStateV11 {
        last_processed: None,
        phase: ReorgPhaseV11::PreReorganization,
        domain_cash_fen: BTreeMap::new(),
        actor_cash_fen: BTreeMap::new(),
        claims: vec![],
        asset_realized: BTreeSet::new(),
        selected_plan_id: None,
        ballots: vec![],
        voting_claims_fen: BTreeMap::new(),
        investment_escrow_fen: BTreeMap::new(),
        confirmed_plan_id: None,
        issued_equity_units: BTreeMap::new(),
        extinguished_fen_by_claim: BTreeMap::new(),
    }
}

pub fn empty_eb_terms() -> EbTrustConfigV13 {
    EbTrustConfigV13 {
        regime: EbTrustRegimeV13::SsePublic,
        rule_date: Date::from_ymd(2023, 1, 1).unwrap(),
        csdc_profile: "test".into(),
        trust_id: "trust".into(),
        calendar: ChinaExchangeCalendar::sse_2024().unwrap(),
        roles: EbTrustRolesV13 {
            sponsor: actor("sponsor"),
            trustee: actor("trustee"),
            trust_account: actor("trust"),
            dividend_payer: actor("payer"),
            tax_recipient: actor("tax"),
        },
        tranches: vec![],
        opening_lots: vec![],
        opening_cash: BTreeMap::new(),
        maintenance: EbTrustMaintenanceTermsV13 {
            trigger: ExactRatio::integer(1),
            target: ExactRatio::integer(1),
            haircut: ExactRatio::integer(1),
            include_cash: true,
            trigger_on_equal: false,
            required_hits: 1,
            window: 1,
            cure_business_days: 1,
            permit_cash: true,
            permit_shares: true,
        },
        dividends: vec![],
        authorities: vec![],
        expiry_rows: vec![],
        share_topups: BTreeMap::new(),
        facilities: vec![],
        trades: vec![],
        default_trade_id: None,
        default_discharge_authority: None,
        put_trade_id: None,
        processing_fee_fen: 0,
        max_histories: 100,
        max_actions_per_stage: 4,
        max_depth: 8,
    }
}

pub fn empty_handoff() -> (EbReorgHandoffConfigV14, EbReorgHandoffStateV14) {
    let reorg = ReorgConfigV11 {
        initial: empty_reorg_state(),
        assets: vec![],
        plans: vec![],
        debtor_id: "debtor".into(),
        proposer: actor("sponsor"),
        ballot_record_at: BTreeMap::new(),
        trust_residual_owner: BTreeMap::new(),
        old_equity_votes: BTreeMap::new(),
        equity_pass_fraction: ExactRatio::new(1, 2).unwrap(),
        liquidation_estate_cost_fen: 0,
        same_class_discrimination_authority: BTreeMap::new(),
        max_histories: 100,
        max_actions_per_stage: 4,
        max_depth: 8,
    };
    let execution = ReorgExecutionExtendedConfigV12 {
        base: ReorgExecutionConfigV12 {
            base: reorg.clone(),
            confirmed_plan_id: "plan".into(),
            regime: ReorgExecutionRegimeV12::GeneralEbl2018,
            installments: vec![],
            equity_lots: vec![],
            assets: vec![],
            securities: vec![],
            modifications: vec![],
            optional_investment: false,
            performance_actors: BTreeMap::new(),
            listed_reference_price_fen: None,
            listed_subscription_price_fen: None,
            listed_reserve_units: None,
            listed_original_shares: None,
            listed_control_actors: BTreeSet::new(),
            equity_recused: BTreeSet::new(),
            actors: vec![],
            cost_recipient: actor("sponsor"),
            max_histories: 100,
            max_actions_per_stage: 4,
            max_depth: 8,
        },
        prior_receipts: vec![],
        recourse: vec![],
    };
    let roles = BTreeMap::from([
        (EbReorgRoleV14::SponsorAdministrator, actor("sponsor")),
        (EbReorgRoleV14::EbTrusteeHolderClass, actor("trustee")),
        (EbReorgRoleV14::CompetingFreezeCreditor, actor("freeze")),
        (EbReorgRoleV14::GuarantorSubrogee, actor("guarantor")),
    ]);
    let state = EbReorgHandoffStateV14 {
        last_at: None,
        phase: EbReorgPhaseV14::PreAcceptance,
        cash: BTreeMap::new(),
        property: vec![],
        registry: EbJudicialRegistryCoreV13::default(),
        stayed_orders: BTreeSet::new(),
        accepted_event_id: None,
        pools: vec![],
        fruits: vec![],
        claims: vec![],
        receipts: vec![],
        securities: vec![],
        recourse: vec![],
        contracts18: vec![],
        pending_elections: vec![],
        requested_applications: BTreeSet::new(),
        disputes: BTreeSet::new(),
        cash_permissions: BTreeMap::new(),
        selected_plan_id: None,
        confirmed_plan_id: None,
        ballots: vec![],
        voting_claims: BTreeMap::new(),
        installments: vec![],
        equity_lots: vec![],
        performed: BTreeSet::new(),
        processed: BTreeSet::new(),
    };
    let config = EbReorgHandoffConfigV14 {
        debtor_id: "debtor".into(),
        sponsor: actor("sponsor"),
        administrator: actor("sponsor"),
        roles,
        calendar: ChinaExchangeCalendar::sse_2024().unwrap(),
        eb_terms: empty_eb_terms(),
        reorg_terms: reorg,
        execution_terms: execution,
        opening: state.clone(),
        legal_events: BTreeMap::new(),
        authorized_disposals: BTreeMap::new(),
        liquidation_equity_units: BTreeMap::new(),
        residual_ownership_authority_id: "authority".into(),
        limits: ExactVerifyConfigV11 {
            scope: CertificateScopeV11::RootAndEveryFeasibleSubgame,
            epsilon_fen: ExactRatio::integer(0),
            max_histories: 1000,
            max_action_evaluations: 1000,
            max_depth: 16,
        },
        max_actions_per_stage: 4,
    };
    (config, state)
}

pub fn base_cb_spec(
    id: &str,
    issue_date: Date,
    listing_date: Date,
    maturity_date: Date,
    window_start: Date,
    initial_price: f64,
    maturity_redemption_pct: f64,
) -> ConvertibleBondSpec {
    ConvertibleBondSpec {
        schema_version: CbSchemaVersion::default(),
        id: InstrumentId::new(id).unwrap(),
        venue: Venue::Sse,
        currency: Currency::Cny,
        instrument_class: InstrumentClass::PublicOffering,
        credit_support: CreditSupport::default(),
        transfer_restrictions: Default::default(),
        conversion_settlement: ConversionSettlementTerms::default(),
        face_per_unit: 100.0,
        issue_date,
        accrual_start_date: None,
        listing_date,
        maturity_date,
        coupons: vec![],
        conversion: ConversionTerms {
            exchangeable_dividend_rule: Default::default(),
            window_start,
            window_end: maturity_date,
            initial_ratio: 100.0 / initial_price,
            initial_price,
            minimum_units: 1.0,
            fractional_cash_in_lieu: true,
            settlement_lag_days: 0,
            accrued_interest: false,
            mandatory_conversion_date: None,
            suspension_windows: vec![],
        },
        issuer_calls: vec![],
        holder_puts: vec![],
        resets: vec![],
        make_whole: None,
        corporate_actions: vec![],
        default_terms: DefaultTerms::default(),
        maturity_redemption_pct,
        final_coupon_included_in_redemption: false,
    }
}

pub fn resolve_with_calendar(
    spec: ConvertibleBondSpec,
    calendar: &ChinaExchangeCalendar,
    valuation: Date,
) -> ResolvedConvertibleBond {
    resolve_contract(spec.validate().unwrap(), calendar, valuation, None).unwrap()
}

pub fn resolve_sse_2024(spec: ConvertibleBondSpec, valuation: Date) -> ResolvedConvertibleBond {
    resolve_with_calendar(spec, &ChinaExchangeCalendar::sse_2024().unwrap(), valuation)
}

pub fn flat_market(
    valuation: Date,
    discount_times: Vec<f64>,
    rate: f64,
    hazard: Option<f64>,
    spot: f64,
    vol: f64,
    borrow: Option<(f64, f64)>,
) -> ConvertibleMarketSnapshot {
    let max_time = *discount_times.last().unwrap();
    let discounts = discount_times.iter().map(|&t| (-rate * t).exp()).collect();
    ConvertibleMarketSnapshot::try_new(
        valuation,
        Venue::Sse,
        Currency::Cny,
        DiscountCurveSnapshot {
            reference_date: valuation,
            times: discount_times,
            discounts,
            extrapolation: CurveExtrapolation::FlatForward,
        },
        hazard.map(|h| CreditCurveSnapshot {
            reference_date: valuation,
            pillar_times: vec![1.0, 2.0],
            hazard_rates: vec![h, h],
            recovery_rate: 0.4,
            extrapolation: CurveExtrapolation::FlatForward,
        }),
        Some(EquityVolSnapshot {
            valuation_date: valuation,
            spot,
            flat_volatility: vol,
            min_time: 0.0,
            max_time,
        }),
        spot,
        vec![],
        borrow.map(|(t, rate)| CurveSnapshot {
            times: vec![t],
            values: vec![rate],
            extrapolation: CurveExtrapolation::FlatForward,
        }),
        None,
    )
    .unwrap()
}

pub fn issuer_call(
    start_date: Date,
    end_date: Date,
    price: f64,
    clean_price: bool,
    trigger: Option<TriggerRule>,
) -> IssuerCallWindow {
    IssuerCallWindow {
        start_date,
        end_date,
        price,
        notice_days: 0,
        hard_protection_until: None,
        trigger,
        clean_price,
        call_waivers: vec![],
    }
}

pub fn holder_put(
    start_date: Date,
    end_date: Date,
    price: f64,
    clean_price: bool,
    trigger: Option<TriggerRule>,
) -> HolderPutWindow {
    HolderPutWindow {
        start_date,
        end_date,
        price,
        notice_days: 0,
        trigger,
        clean_price,
    }
}

pub fn dynamics_valuation() -> Date {
    Date::from_ymd(2024, 1, 3).unwrap()
}

pub fn dynamics_spec(days: i32) -> ConvertibleBondSpec {
    let val = dynamics_valuation();
    let maturity = val.add_days(days);
    base_cb_spec(
        "wave2-dynamics",
        val.add_days(-1),
        val,
        maturity,
        maturity,
        100.0,
        100.0,
    )
}

pub fn dynamics_resolve(spec: ConvertibleBondSpec) -> ResolvedConvertibleBond {
    let val = dynamics_valuation();
    let calendar = ChinaExchangeCalendar::from_version(CalendarVersion {
        id: "wave2-weekdays".into(),
        venue: Venue::Sse,
        valid_from: val.add_days(-365),
        valid_to: val.add_days(365 * 8),
        release_date: val,
        revision: 1,
        source: "test".into(),
    })
    .unwrap();
    resolve_with_calendar(spec, &calendar, val)
}

pub fn dynamics_market(spot: f64, sigma: f64, rate: f64, borrow: f64) -> ConvertibleMarketSnapshot {
    flat_market(
        dynamics_valuation(),
        vec![0.25, 1.0, 6.0, 8.0],
        rate,
        None,
        spot,
        sigma,
        Some((8.0, borrow)),
    )
}
