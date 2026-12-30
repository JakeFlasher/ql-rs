use crate::curves::{DiscountCurve, YieldTermStructure, log_discount_at, weighted_exp};
use crate::yield_adapters::shifted_discount_at;
use ql_ad::{Real, TapeScope, TapeVar};
use ql_time::{Date, DayCounter};
use std::borrow::Borrow;
use std::sync::Arc;
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DiscountCurveId {
    UsdSofr,
    EurEstr,
    GbpSonia,
    Custom(u16),
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ForwardIndexId {
    UsdSofr,
    UsdIbor3m,
    EurEuribor3m,
    EurEuribor6m,
    GbpSonia,
    Custom(u16),
}
/// Small insertion-ordered map used by [`MarketContext`].  It deliberately
/// exposes map-like lookup methods while storing entries in one flat vector.
/// This keeps small contexts allocation-minimal and preserves the field-level
/// lookup ergonomics of the previous keyed stores.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct FlatStore<K, V> {
    entries: Vec<(K, V)>,
}

impl<K, V> FlatStore<K, V> {
    pub fn new() -> Self {
        Self {
            entries: Vec::new(),
        }
    }

    pub fn get<Q: ?Sized + PartialEq>(&self, key: &Q) -> Option<&V>
    where
        K: Borrow<Q>,
    {
        self.entries
            .iter()
            .find(|(entry_key, _)| entry_key.borrow() == key)
            .map(|(_, value)| value)
    }

    pub fn get_mut<Q: ?Sized + PartialEq>(&mut self, key: &Q) -> Option<&mut V>
    where
        K: Borrow<Q>,
    {
        self.entries
            .iter_mut()
            .find(|(entry_key, _)| entry_key.borrow() == key)
            .map(|(_, value)| value)
    }

    pub fn contains_key<Q: ?Sized + PartialEq>(&self, key: &Q) -> bool
    where
        K: Borrow<Q>,
    {
        self.get(key).is_some()
    }

    pub fn insert(&mut self, key: K, value: V) -> Option<V>
    where
        K: PartialEq,
    {
        if let Some((_, existing)) = self
            .entries
            .iter_mut()
            .find(|(entry_key, _)| *entry_key == key)
        {
            return Some(std::mem::replace(existing, value));
        }
        self.entries.push((key, value));
        None
    }

    pub fn remove<Q: ?Sized + PartialEq>(&mut self, key: &Q) -> Option<V>
    where
        K: Borrow<Q>,
    {
        let index = self
            .entries
            .iter()
            .position(|(entry_key, _)| entry_key.borrow() == key)?;
        Some(self.entries.remove(index).1)
    }

    pub fn iter(&self) -> impl Iterator<Item = &(K, V)> {
        self.entries.iter()
    }

    pub fn iter_mut(&mut self) -> impl Iterator<Item = &mut (K, V)> {
        self.entries.iter_mut()
    }

    pub fn keys(&self) -> impl Iterator<Item = &K> {
        self.entries.iter().map(|(key, _)| key)
    }

    pub fn values(&self) -> impl Iterator<Item = &V> {
        self.entries.iter().map(|(_, value)| value)
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn clear(&mut self) {
        self.entries.clear();
    }

    pub fn retain(&mut self, mut f: impl FnMut(&K, &mut V) -> bool) {
        self.entries.retain_mut(|(key, value)| f(key, value));
    }

    pub fn as_slice(&self) -> &[(K, V)] {
        &self.entries
    }

    fn map_values<W>(&self, mut f: impl FnMut(&K, &V) -> W) -> FlatStore<K, W>
    where
        K: Clone,
    {
        FlatStore {
            entries: self.iter().map(|(k, v)| (k.clone(), f(k, v))).collect(),
        }
    }
}

impl<'a, K, V> IntoIterator for &'a FlatStore<K, V> {
    type Item = &'a (K, V);
    type IntoIter = std::slice::Iter<'a, (K, V)>;

    fn into_iter(self) -> Self::IntoIter {
        self.entries.iter()
    }
}

impl<'a, K, V> IntoIterator for &'a mut FlatStore<K, V> {
    type Item = &'a mut (K, V);
    type IntoIter = std::slice::IterMut<'a, (K, V)>;

    fn into_iter(self) -> Self::IntoIter {
        self.entries.iter_mut()
    }
}

impl<K, V> IntoIterator for FlatStore<K, V> {
    type Item = (K, V);
    type IntoIter = std::vec::IntoIter<(K, V)>;

    fn into_iter(self) -> Self::IntoIter {
        self.entries.into_iter()
    }
}

/// Immutable market snapshot used by higher-level pricing workflows.  The
/// typed identifiers are retained for backwards compatibility; string keys
/// provide an escape hatch for user-defined indices and are the canonical
/// representation at application boundaries.
#[derive(Clone)]
pub struct MarketContext<T: Real = f64> {
    pub reference_date: Date,
    /// Small, deterministic stores.  Market contexts normally contain only a
    /// handful of curves/observables, so a flat table avoids keyed-table
    /// randomization and per-entry bucket allocations.
    pub discount_curves: FlatStore<DiscountCurveId, DiscountCurve<T>>,
    pub forward_curves: FlatStore<ForwardIndexId, DiscountCurve<T>>,
    pub named_discount_curves: FlatStore<String, Arc<dyn crate::curves::YieldTermStructure<T>>>,
    pub named_forward_curves: FlatStore<String, Arc<dyn crate::curves::YieldTermStructure<T>>>,
    pub curve_store: FlatStore<String, Arc<dyn crate::curves::YieldTermStructure<T>>>,
    pub spots: FlatStore<String, T>,
    pub vols: FlatStore<String, T>,
    pub dividend_yields: FlatStore<String, T>,
    pub borrow_rates: FlatStore<String, T>,
    pub credit_spreads: FlatStore<String, T>,
}

fn matches_name(name: &str, alias: &str) -> bool {
    name.eq_ignore_ascii_case(alias)
}

fn custom_id(name: &str) -> Option<u16> {
    let trimmed = name.trim();
    let inner = trimmed
        .strip_prefix("Custom(")
        .or_else(|| trimmed.strip_prefix("CUSTOM("))?
        .strip_suffix(')')?;
    inner.parse().ok()
}

fn checked_market_quote<T: Real>(
    curve: &dyn YieldTermStructure<T>,
    time: f64,
    price: impl FnOnce(T) -> Option<T>,
) -> Option<T> {
    if !time.is_finite() {
        return None;
    }
    TapeScope::rollback_on_err(|| {
        // A discount can overflow even when carry offsets it. Keep only the detached
        // quote in that case, so log_discount_at can verify the underlying zero rate.
        let df = TapeScope::rollback_on_err(|| {
            let d = curve.discount_factor(time);
            d.val().is_finite().then_some(d).ok_or(d.val())
        })
        .unwrap_or_else(T::from_f64);
        if df.val().is_nan() || df.val() < 0. {
            return Err(());
        }
        let value = price(df).ok_or(())?;
        value.all_lanes_finite().then_some(value).ok_or(())
    })
    .ok()
}

impl<T: Real> std::fmt::Debug for MarketContext<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MarketContext")
            .field("reference_date", &self.reference_date)
            // Keep Debug allocation-free: contexts are often logged from a
            // telemetry path, and materializing temporary name vectors here
            // obscures the cost of the actual valuation.
            .field("discount_curves", &self.discount_curves.len())
            .field("forward_curves", &self.forward_curves.len())
            .field("named_discount_curves", &self.named_discount_curves.len())
            .field("named_forward_curves", &self.named_forward_curves.len())
            .field("spots", &self.spots.len())
            .field("vols", &self.vols.len())
            .field("dividend_yields", &self.dividend_yields.len())
            .field("borrow_rates", &self.borrow_rates.len())
            .field("credit_spreads", &self.credit_spreads.len())
            .finish()
    }
}
impl<T: Real> Default for MarketContext<T> {
    fn default() -> Self {
        Self {
            reference_date: Date(0),
            discount_curves: FlatStore::new(),
            forward_curves: FlatStore::new(),
            named_discount_curves: FlatStore::new(),
            named_forward_curves: FlatStore::new(),
            curve_store: FlatStore::new(),
            spots: FlatStore::new(),
            vols: FlatStore::new(),
            dividend_yields: FlatStore::new(),
            borrow_rates: FlatStore::new(),
            credit_spreads: FlatStore::new(),
        }
    }
}
impl<T: Real + 'static> MarketContext<T> {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn with_reference_date(mut self, reference_date: Date) -> Self {
        self.reference_date = reference_date;
        self
    }
    pub fn with_discount_curve(mut self, id: DiscountCurveId, c: DiscountCurve<T>) -> Self {
        self.insert_discount_curve(id, c);
        self
    }
    pub fn with_forward_curve(mut self, id: ForwardIndexId, c: DiscountCurve<T>) -> Self {
        self.insert_forward_curve(id, c);
        self
    }
    pub fn insert_discount_curve(&mut self, id: DiscountCurveId, c: DiscountCurve<T>) {
        let name = format!("{id:?}");
        let arc: Arc<dyn crate::curves::YieldTermStructure<T>> = Arc::new(c.clone());
        self.curve_store
            .insert(format!("discount:{name}"), arc.clone());
        self.named_discount_curves.insert(name, arc);
        self.discount_curves.insert(id, c);
    }
    pub fn insert_forward_curve(&mut self, id: ForwardIndexId, c: DiscountCurve<T>) {
        let name = format!("{id:?}");
        let arc: Arc<dyn crate::curves::YieldTermStructure<T>> = Arc::new(c.clone());
        self.curve_store
            .insert(format!("forward:{name}"), arc.clone());
        self.named_forward_curves.insert(name, arc);
        self.forward_curves.insert(id, c);
    }
    pub fn discount_curve(&self, id: DiscountCurveId) -> Option<&DiscountCurve<T>> {
        self.discount_curves.get(&id)
    }
    pub fn forward_curve(&self, id: ForwardIndexId) -> Option<&DiscountCurve<T>> {
        self.forward_curves.get(&id)
    }
    pub fn with_discount(
        mut self,
        name: impl Into<String>,
        curve: Arc<dyn crate::curves::YieldTermStructure<T>>,
    ) -> Self {
        let name = name.into();
        self.curve_store
            .insert(format!("discount:{name}"), curve.clone());
        self.named_discount_curves.insert(name, curve);
        self
    }
    pub fn with_forward(
        mut self,
        name: impl Into<String>,
        curve: Arc<dyn crate::curves::YieldTermStructure<T>>,
    ) -> Self {
        let name = name.into();
        self.curve_store
            .insert(format!("forward:{name}"), curve.clone());
        self.named_forward_curves.insert(name, curve);
        self
    }
    pub fn with_spot(mut self, name: impl Into<String>, value: T) -> Self {
        self.spots.insert(name.into(), value);
        self
    }
    pub fn with_vol(mut self, name: impl Into<String>, value: T) -> Self {
        self.vols.insert(name.into(), value);
        self
    }
    pub fn with_dividend_yield(mut self, name: impl Into<String>, value: T) -> Self {
        self.dividend_yields.insert(name.into(), value);
        self
    }
    pub fn with_borrow_rate(mut self, name: impl Into<String>, value: T) -> Self {
        self.borrow_rates.insert(name.into(), value);
        self
    }
    pub fn with_credit_spread(mut self, name: impl Into<String>, value: T) -> Self {
        self.credit_spreads.insert(name.into(), value);
        self
    }
    pub fn discount(&self, name: &str) -> Option<&dyn crate::curves::YieldTermStructure<T>> {
        if let Some(c) = self.named_discount_curves.get(name) {
            return Some(c.as_ref());
        }
        if let Some((_, c)) = self
            .named_discount_curves
            .iter()
            .find(|(key, _)| key.eq_ignore_ascii_case(name))
        {
            return Some(c.as_ref());
        }
        let id = if matches_name(name, "USD_SOFR") || matches_name(name, "USD-SOFR") {
            DiscountCurveId::UsdSofr
        } else if matches_name(name, "EUR_ESTR") || matches_name(name, "EUR-ESTR") {
            DiscountCurveId::EurEstr
        } else if matches_name(name, "GBP_SONIA") || matches_name(name, "GBP-SONIA") {
            DiscountCurveId::GbpSonia
        } else {
            DiscountCurveId::Custom(custom_id(name)?)
        };
        self.discount_curves
            .get(&id)
            .map(|c| c as &dyn crate::curves::YieldTermStructure<T>)
    }
    pub fn forward(&self, name: &str) -> Option<&dyn crate::curves::YieldTermStructure<T>> {
        if let Some(c) = self.named_forward_curves.get(name) {
            return Some(c.as_ref());
        }
        if let Some((_, c)) = self
            .named_forward_curves
            .iter()
            .find(|(key, _)| key.eq_ignore_ascii_case(name))
        {
            return Some(c.as_ref());
        }
        let id = if matches_name(name, "USD_SOFR") || matches_name(name, "USD-SOFR") {
            ForwardIndexId::UsdSofr
        } else if matches_name(name, "USD_IBOR_3M") || matches_name(name, "USD-IBOR-3M") {
            ForwardIndexId::UsdIbor3m
        } else if matches_name(name, "EUR_EURIBOR_3M") || matches_name(name, "EUR-EURIBOR-3M") {
            ForwardIndexId::EurEuribor3m
        } else if matches_name(name, "EUR_EURIBOR_6M") || matches_name(name, "EUR-EURIBOR-6M") {
            ForwardIndexId::EurEuribor6m
        } else if matches_name(name, "GBP_SONIA") || matches_name(name, "GBP-SONIA") {
            ForwardIndexId::GbpSonia
        } else {
            ForwardIndexId::Custom(custom_id(name)?)
        };
        self.forward_curves
            .get(&id)
            .map(|c| c as &dyn crate::curves::YieldTermStructure<T>)
    }
    pub fn spot(&self, name: &str) -> Option<T> {
        self.spots.get(name).copied()
    }
    pub fn vol(&self, name: &str) -> Option<T> {
        self.vols.get(name).copied()
    }
    pub fn dividend_yield(&self, name: &str) -> Option<T> {
        self.dividend_yields.get(name).copied()
    }
    pub fn borrow_rate(&self, name: &str) -> Option<T> {
        self.borrow_rates.get(name).copied()
    }
    pub fn credit_spread(&self, name: &str) -> Option<T> {
        self.credit_spreads.get(name).copied()
    }
    pub fn equity_forward_price(
        &self,
        asset: &str,
        discount_curve_name: &str,
        time: f64,
    ) -> Option<T> {
        let spot = self.spot(asset)?;
        let curve = self.discount(discount_curve_name)?;
        let q = self.dividend_yield(asset).unwrap_or_else(T::zero);
        let b = self.borrow_rate(asset).unwrap_or_else(T::zero);
        checked_market_quote(curve, time, |df| {
            let dt = -time.max(0.);
            let carry = if (q.val() + b.val()).is_infinite() {
                q * dt + b * dt
            } else {
                (q + b) * dt
            };
            if !spot.all_lanes_finite() || !carry.all_lanes_finite() {
                return None;
            }
            if df.val().is_normal()
                && df.all_lanes_finite()
                && carry.val().abs() < 700.
                && (spot.val().abs().ln() + carry.val()).abs() < 700.
            {
                return Some(spot * carry.exp() / df);
            }
            let growth = carry - log_discount_at(&curve, time, df);
            if !growth.all_lanes_finite() {
                return None;
            }
            Some(weighted_exp(spot, growth))
        })
    }
    pub fn risky_discount_factor(
        &self,
        discount_curve_name: &str,
        credit_name: &str,
        time: f64,
    ) -> Option<T> {
        let curve = self.discount(discount_curve_name)?;
        let spread = self.credit_spread(credit_name).unwrap_or_else(T::zero);
        checked_market_quote(curve, time, |df| {
            let carry = -spread * time.max(0.);
            carry
                .all_lanes_finite()
                .then(|| shifted_discount_at(&curve, time, df, carry))
        })
    }
}

/// Adapter that evaluates a concrete `f64` curve and lifts each result into
/// the active reverse-mode tape.  Named curves are trait objects, so retaining
/// the source and lifting at query time preserves their exact interpolation
/// semantics without guessing a node grid.
#[derive(Clone)]
struct LiftedNamedCurve {
    source: Arc<dyn YieldTermStructure<f64>>,
}

fn lift(value: f64) -> TapeVar<f64> {
    TapeScope::try_with_active(|tape| tape.input(value)).unwrap_or_else(|| TapeVar::from_f64(value))
}

impl YieldTermStructure<TapeVar<f64>> for LiftedNamedCurve {
    fn flat_zero_rate(&self) -> Option<TapeVar<f64>> {
        self.source.flat_zero_rate().map(lift)
    }

    fn reference_date(&self) -> Date {
        self.source.reference_date()
    }

    fn discount_factor(&self, t: f64) -> TapeVar<f64> {
        lift(self.source.discount_factor(t))
    }

    fn zero_rate(&self, t: f64) -> TapeVar<f64> {
        lift(self.source.zero_rate(t))
    }

    fn instantaneous_forward(&self, t: f64) -> TapeVar<f64> {
        lift(self.source.instantaneous_forward(t))
    }

    fn integration_knots(&self) -> &[f64] {
        self.source.integration_knots()
    }

    fn forward_rate(&self, d1: Date, d2: Date, dc: DayCounter) -> TapeVar<f64> {
        lift(self.source.forward_rate(d1, d2, dc))
    }
}

type NamedCurves<T> = FlatStore<String, Arc<dyn YieldTermStructure<T>>>;

fn lift_named(source: &NamedCurves<f64>, aliases: &NamedCurves<TapeVar>) -> NamedCurves<TapeVar> {
    source.map_values(|name, curve| {
        // A typed insertion stores a clone. Only an exact same-name, same-node
        // alias shares the typed inputs. Other curves lift their own query values.
        if let Some(alias) = aliases.get(name)
            && let Some(original) = curve.as_discount_curve()
            && let Some(typed) = alias.as_discount_curve()
            && original.reference_date == typed.reference_date
            && original.times == typed.times
            && original
                .discounts
                .iter()
                .copied()
                .eq(typed.discounts.iter().map(|x| x.val()))
        {
            return alias.clone();
        }
        Arc::new(LiftedNamedCurve {
            source: curve.clone(),
        })
    })
}

impl MarketContext<f64> {
    /// Lift all typed curve nodes and scalar market observables onto a fresh
    /// reverse-mode scalar type.  The structure (pillar times and identifiers)
    /// is retained, so callers can record one coherent tape pass over the
    /// context rather than rebuilding ad-hoc maps.
    pub fn to_ad(&self) -> MarketContext<TapeVar<f64>> {
        let mut out =
            MarketContext::<TapeVar<f64>>::default().with_reference_date(self.reference_date);
        let lift_typed = |curve: &DiscountCurve| {
            let inputs = curve
                .discounts
                .iter()
                .copied()
                .map(lift)
                .collect::<Vec<_>>();
            curve.to_ad_curve(&inputs)
        };
        for (id, curve) in &self.discount_curves {
            out.insert_discount_curve(*id, lift_typed(curve));
        }
        for (id, curve) in &self.forward_curves {
            out.insert_forward_curve(*id, lift_typed(curve));
        }

        out.named_discount_curves =
            lift_named(&self.named_discount_curves, &out.named_discount_curves);
        out.named_forward_curves =
            lift_named(&self.named_forward_curves, &out.named_forward_curves);
        out.curve_store = lift_named(&self.curve_store, &out.curve_store);

        let observable = |_: &String, &value: &f64| lift(value);
        out.spots = self.spots.map_values(observable);
        out.vols = self.vols.map_values(observable);
        out.dividend_yields = self.dividend_yields.map_values(observable);
        out.borrow_rates = self.borrow_rates.map_values(observable);
        out.credit_spreads = self.credit_spreads.map_values(observable);
        out
    }
}

pub type MarketEnvironment<T = f64> = MarketContext<T>;

impl DiscountCurveId {
    pub const USD_SOFR: Self = Self::UsdSofr;
    pub const EUR_ESTR: Self = Self::EurEstr;
    pub const GBP_SONIA: Self = Self::GbpSonia;
}
impl ForwardIndexId {
    pub const USD_SOFR: Self = Self::UsdSofr;
    pub const USD_IBOR_3M: Self = Self::UsdIbor3m;
    pub const EUR_EURIBOR_3M: Self = Self::EurEuribor3m;
    pub const EUR_EURIBOR_6M: Self = Self::EurEuribor6m;
    pub const GBP_SONIA: Self = Self::GbpSonia;
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CurveId {
    Discount(DiscountCurveId),
    Forward(ForwardIndexId),
}
