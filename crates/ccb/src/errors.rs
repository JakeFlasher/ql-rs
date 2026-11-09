use thiserror::Error;

/// Contract/schema failures are kept separate from market and numerical
/// failures so callers can decide whether to reject, repair, or quarantine a
/// source record.
#[derive(Clone, Debug, Error, PartialEq)]
pub enum CbContractError {
    #[error("instrument id is empty or contains unsupported characters")]
    InvalidInstrumentId,
    #[error("{field} must be finite and satisfy {rule}")]
    InvalidNumber { field: String, rule: String },
    #[error("invalid chronology: {field}")]
    InvalidChronology { field: String },
    #[error("coupon periods overlap or are not sorted")]
    InvalidCouponSchedule,
    #[error("event date {date:?} is outside the contract lifetime")]
    EventOutsideLifetime { date: ql_time::Date },
    #[error("same-date events have an unresolved legal conflict")]
    ConflictingEvents,
    #[error("source revision is conflicting or superseded")]
    ConflictingRevision,
    #[error("schema version {0} is unsupported")]
    UnsupportedSchema(String),
    #[error("unsupported contractual clause: {0}")]
    UnsupportedClause(String),
    #[error("unsupported instrument class: {0}")]
    UnsupportedInstrumentClass(String),
    #[error("invalid make-whole table")]
    InvalidMakeWholeTable,
    #[error("invalid corporate-action formula")]
    InvalidCorporateAction,
    #[error("calendar resolution failed: {0}")]
    Calendar(String),
}

#[derive(Clone, Copy, Debug, Error, PartialEq, Eq)]
pub enum CbDataError {
    #[error("future trigger rule has an invalid rolling window")]
    InvalidTriggerRule,
    #[error("historical observation is missing for {date:?}")]
    MissingObservation { date: ql_time::Date },
    #[error("historical observation for {date:?} is stale")]
    StaleObservation { date: ql_time::Date },
    #[error("historical observations are not chronological")]
    NonChronological,
    #[error("historical record has an invalid point-in-time timestamp")]
    InvalidTimestamp,
    #[error("historical record was observed after the valuation cutoff")]
    LookAhead,
    #[error("conflicting historical records for {date:?}")]
    ConflictingObservation { date: ql_time::Date },
    #[error("historical observation for {date:?} has a non-finite close")]
    InvalidObservation { date: ql_time::Date },
}

#[derive(Clone, Debug, Error, PartialEq)]
pub enum CbMarketError {
    #[error("missing mandatory market input: {0}")]
    MissingMarketInput(String),
    #[error("market curve/surface input is invalid: {0}")]
    InvalidMarketInput(String),
    #[error("market input query is outside its declared domain")]
    OutOfDomain,
}

#[derive(Clone, Debug, Error, PartialEq)]
pub enum CbPricingError {
    #[error("contract resolution failed: {0}")]
    Contract(#[from] CbContractError),
    #[error("data replay failed: {0}")]
    Data(#[from] CbDataError),
    #[error("market construction failed: {0}")]
    Market(#[from] CbMarketError),
    #[error("model capability is not available: {0}")]
    UnsupportedClause(String),
    #[error("unsupported instrument class: {0}")]
    UnsupportedInstrumentClass(String),
    #[error("numerical solver failed: {0}")]
    Solver(String),
    #[error("invalid pricing request: {0}")]
    InvalidRequest(String),
    #[error("invalid specification: {0}")]
    InvalidSpec(String),
    #[error("invalid input: {0}")]
    InvalidInput(String),
    #[error("invalid market data: {0}")]
    InvalidMarketData(String),
    #[error("invalid market: {0}")]
    InvalidMarket(String),
    #[error("resource limit exceeded: {0}")]
    ResourceLimit(String),
    #[error("non-finite model result")]
    NonFiniteResult,
}

/// Stable public error alias used by the cross-engine adapters.
pub type CcbError = CbPricingError;
