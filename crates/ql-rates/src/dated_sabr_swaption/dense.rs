//! Generate a union ATM/smile grid, keeping the original sparse quotations intact.
use super::{
    DatedSabrSection, DatedSabrSwaptionCube, SabrCubeError, SabrCubeFit, SabrCubeGuess,
    SabrFitQuality, fit, shift,
};
use crate::swaption_grid::{SwaptionGrid, tenor_length};
use crate::{DatedSwapIndexMarket, DatedSwaptionSmile, DatedSwaptionSmileCube};
use ql_math::scaled_math::mul_ratio;
use ql_time::Period;
use ql_vol::OptionletModel;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SabrDenseFill {
    /// Fit the sparse smiles, then transfer their model-implied wing spreads.
    FittedSmiles,
    /// Interpolate the observed wing spreads. Optionally refit only alpha to
    /// the target market ATM after each fit, including on original nodes.
    MarketSpreads { anchor_atm: bool },
}
struct Corner<'a> {
    raw: DatedSwaptionSmile<'a>,
    atm: f64,
    fitted: Option<(DatedSabrSection, SabrFitQuality)>,
}

impl DatedSabrSwaptionCube {
    /// Calibrate on the union of the observed smile axes and the ATM matrix
    /// axes. As in QuantLib the upper ATM axes cannot exceed the sparse grid;
    /// a lower ATM edge uses a flat corner weight. Source strikes are mapped
    /// additively for normal, at equal displaced ratios for Black.
    pub fn fit_dense(
        market: &DatedSwaptionSmileCube,
        short: &DatedSwapIndexMarket<'_>,
        long: &DatedSwapIndexMarket<'_>,
        cfg: &SabrCubeFit,
        mode: SabrDenseFill,
    ) -> Result<Self, SabrCubeError> {
        fit::validate(cfg)?;
        let sparse = market.calibration_grid();
        let atm = market.atm_surface();
        let offsets = market.strike_offsets();
        if atm.expiries().last() > sparse.expiries.last()
            || atm.swap_lengths().last() > sparse.lengths.last()
        {
            return Err(SabrCubeError::InvalidInput);
        }
        let mut dates = sparse.expiries.clone();
        dates.extend_from_slice(atm.expiries());
        dates.sort_unstable();
        dates.dedup();
        let mut tenors: Vec<(f64, Period)> = sparse
            .tenors
            .iter()
            .chain(atm.swap_tenors())
            .map(|p| Ok((tenor_length(*p)?, *p)))
            .collect::<Result<_, SabrCubeError>>()?;
        tenors.sort_by(|a, b| a.0.total_cmp(&b.0));
        tenors.dedup_by(|a, b| a.0 == b.0);
        let grid = SwaptionGrid::new(
            atm.reference_date(),
            atm.clock(),
            dates,
            tenors.into_iter().map(|(_, p)| p).collect(),
        )?;
        let mut corners = Vec::new();
        for (i, &d) in sparse.expiries.iter().enumerate() {
            let mut row = Vec::new();
            for (j, &tenor) in sparse.tenors.iter().enumerate() {
                let raw = market.smile(d, tenor, short, long, true)?;
                let f = raw.atm_forward;
                let t = sparse.times[i];
                let v = atm.quote_at_time(t, sparse.lengths[j], f, true)?.volatility;
                let fitted = if mode == SabrDenseFill::FittedSmiles {
                    let (p, q) =
                        fit::section(cfg, raw.model, f, t, offsets, raw.annual_vols(), None)?;
                    Some((
                        DatedSabrSection {
                            expiry_time: t,
                            forward: f,
                            alpha: p.alpha,
                            beta: cfg.beta,
                            nu: p.nu,
                            rho: p.rho,
                            model: raw.model,
                        },
                        q,
                    ))
                } else {
                    None
                };
                row.push(Corner {
                    raw,
                    atm: v,
                    fitted,
                });
            }
            corners.push(row);
        }
        let lock = mode == SabrDenseFill::MarketSpreads { anchor_atm: true };
        Self::build(atm, &grid, cfg.beta, |i, j| {
            let (date, t, l) = (grid.expiries[i], grid.times[i], grid.lengths[j]);
            if let (Ok(a), Ok(b)) = (
                sparse.expiries.binary_search(&date),
                sparse.lengths.binary_search_by(|v| v.total_cmp(&l)),
            ) {
                let s = &corners[a][b];
                if let Some((p, q)) = s.fitted {
                    return Ok((
                        SabrCubeGuess {
                            alpha: p.alpha,
                            nu: p.nu,
                            rho: p.rho,
                        },
                        p.forward,
                        q,
                    ));
                }
                let (p, q) = fit::section(
                    cfg,
                    s.raw.model,
                    s.raw.atm_forward,
                    t,
                    offsets,
                    s.raw.annual_vols(),
                    lock.then_some(s.atm),
                )?;
                return Ok((p, s.raw.atm_forward, q));
            }
            let f = market.market_forward(date, grid.tenors[j], short, long)?;
            let target = atm.quote_at_time(t, l, f, true)?;
            let displaced = f + shift(target.model);
            if !displaced.is_finite() || displaced <= 0. {
                return Err(SabrCubeError::InvalidInput);
            }
            let cell = sparse.cell(t, l, true);
            let mut vols = Vec::with_capacity(offsets.len());
            for &offset in offsets {
                let k = displaced + offset;
                if k < cfg.cutoff_shifted_strike {
                    // This mark is excluded by the fit. Do not query another
                    // smile at a strike which cannot affect the solution.
                    vols.push(target.volatility);
                    continue;
                }
                let mut spread = 0.;
                for (a, b, w) in cell.corners() {
                    if w == 0. {
                        continue;
                    }
                    let s = &corners[a][b];
                    let local = s.raw.atm_forward + shift(s.raw.model);
                    // Equal displaced ratios imply equal relative offsets.
                    // Map the offset separately so small wings survive a large shift.
                    let map = |x| match target.model {
                        OptionletModel::Normal => x,
                        OptionletModel::ShiftedLognormal { .. } => mul_ratio(x, local, displaced),
                    };
                    let delta = map(offset);
                    let wing = if let Some((smile, _)) = s.fitted {
                        let strike = match target.model {
                            OptionletModel::Normal => local + delta,
                            OptionletModel::ShiftedLognormal { .. } => map(k),
                        };
                        let (strike, gap) = if strike < 1e-5 {
                            (1e-5, local - 1e-5)
                        } else {
                            (strike, -delta)
                        };
                        smile.displaced_quote(strike, gap)?.volatility - s.atm
                    } else {
                        market.node_spread(a, b, delta)
                    };
                    spread = w.mul_add(wing, spread);
                }
                let vol = target.volatility + spread;
                if !vol.is_finite() || vol <= 0. {
                    return Err(SabrCubeError::InvalidInput);
                }
                vols.push(vol);
            }
            let (p, q) = fit::section(
                cfg,
                target.model,
                f,
                t,
                offsets,
                &vols,
                lock.then_some(target.volatility),
            )?;
            Ok((p, f, q))
        })
    }
}
