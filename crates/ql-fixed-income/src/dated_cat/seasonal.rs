use super::{CatEvent, DatedCatError as E, WeightedCatPath};
use ql_time::Date;
/// Equal-weight complete seasonal blocks, not a forecast conditional on live history.
/// As in QuantLib EventSet the shared anniversary belongs to the *earlier* block.
/// Initial block boundaries must exist as month/day dates, while shifted historical
/// leap-day events use calendar-year addition (Feb 28 in a non-leap target year).
pub fn seasonal_cat_paths(
    observed: (Date, Date),
    events: &[(Date, f64)],
    window: (Date, Date),
    recognition_lag_days: u32,
) -> Result<Vec<WeightedCatPath>, E> {
    let (lo, hi) = observed;
    let (a, b) = window;
    if lo > hi
        || a >= b
        || events.windows(2).any(|w| w[0].0 > w[1].0)
        || events
            .iter()
            .any(|(d, x)| *d < lo || *d > hi || !x.is_finite() || *x < 0.)
    {
        return Err(E::Terms("invalid seasonal archive or target window"));
    }
    let ny = b.year() - a.year();
    let shift = |d: Date, y: i32| d.add_months(12 * y, false);
    let y = lo.year() + i32::from((lo.month(), lo.day()) > (a.month(), a.day()));
    let mut l = Date::from_ymd(y, a.month(), a.day())
        .map_err(|_| E::Terms("invalid first seasonal anniversary"))?;
    let mut r = Date::from_ymd(y + ny, b.month(), b.day())
        .map_err(|_| E::Terms("invalid final seasonal anniversary"))?;
    let stride = ny + i32::from(shift(a, ny) < b);
    let lag = i32::try_from(recognition_lag_days)
        .map_err(|_| E::Terms("recognition lag outside date range"))?;
    let (mut rows, mut i) = (vec![], 0);
    while r <= hi {
        while i < events.len() && events[i].0 < l {
            i += 1
        }
        let mut es = vec![];
        while i < events.len() && events[i].0 <= r {
            let d = shift(events[i].0, a.year() - l.year()).clamp(a, b);
            let recog = d
                .days()
                .checked_add(lag)
                .map(Date::from_days)
                .ok_or(E::Terms("recognition date overflow"))?;
            es.push(CatEvent {
                occurred: d,
                recognized: recog,
                severity: events[i].1,
            });
            i += 1;
        }
        rows.push(WeightedCatPath {
            weight: 1.,
            events: es,
        });
        let next = shift(r, stride);
        if next <= r {
            break;
        }
        r = next;
        l = shift(l, stride);
    }
    if rows.is_empty() {
        Err(E::Terms("no complete seasonal block"))
    } else {
        Ok(rows)
    }
}
