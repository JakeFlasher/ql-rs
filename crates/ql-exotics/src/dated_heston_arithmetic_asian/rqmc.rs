use super::{ArithmeticAsianError, ArithmeticAsianRqmc, ResidualLaw, Result};
use ql_mc::{
    BridgeUnits, FactorBrownianBridge, MAX_SOBOL_DIMENSION, MonteCarloMoments, QuantLibBurleySobol,
};

impl ArithmeticAsianRqmc {
    pub(super) fn validate(&self, steps: usize) -> Result<()> {
        if !self.points_per_scramble.is_power_of_two()
            || self.scrambles < 2
            || self.scramble_seed == 0
            || self.scramble_seed.checked_add(self.scrambles - 1).is_none()
            || steps > MAX_SOBOL_DIMENSION / 2
        {
            return Err(ArithmeticAsianError::Invalid);
        }
        Ok(())
    }

    pub(super) fn sample(&self, times: &[f64], law: &ResidualLaw<'_>) -> Result<(f64, f64)> {
        let dim = 2 * law.steps * times.len();
        let bridge = if let Some(ordering) = self.bridge {
            let mut grid = Vec::with_capacity(dim / 2);
            let mut from = 0.;
            for &end in times {
                let dt = (end - from) / law.steps as f64;
                for i in 1..law.steps {
                    grid.push(dt.mul_add(i as f64, from));
                }
                grid.push(end);
                from = end;
            }
            Some(
                FactorBrownianBridge::try_new(2, grid, ordering)
                    .map_err(|_| ArithmeticAsianError::Invalid)?,
            )
        } else {
            None
        };
        let mut z = vec![0.; dim];
        let size = bridge.as_ref().map_or(0, FactorBrownianBridge::scratch_len);
        let (mut normalized, mut scratch) = (vec![0.; size], vec![0.; size]);
        let mut observations = vec![[0.; 1]; law.segments.len()];
        let mut replications = MonteCarloMoments::default();
        for g in 0..self.scrambles {
            let mut genr = QuantLibBurleySobol::try_with_family(
                dim,
                self.family,
                self.direction_seed,
                self.scramble_seed + g,
            )
            .map_err(|_| ArithmeticAsianError::Invalid)?;
            let mut net = MonteCarloMoments::default();
            for _ in 0..self.points_per_scramble {
                genr.next_normal_point(&mut z)
                    .map_err(|_| ArithmeticAsianError::Numerical)?;
                let normals = if let Some(b) = &bridge {
                    b.transform_with_scratch(
                        &z,
                        &mut normalized,
                        &mut scratch,
                        BridgeUnits::Normalized,
                    )
                    .map_err(|_| ArithmeticAsianError::Numerical)?;
                    &normalized
                } else {
                    &z
                };
                let x = law.path(&mut observations, [1.], |k| {
                    [normals[2 * k], normals[2 * k + 1]]
                })?;
                net.push(x[0])
                    .map_err(|_| ArithmeticAsianError::Numerical)?;
            }
            replications
                .push_replicate_mean(&net)
                .map_err(|_| ArithmeticAsianError::Numerical)?;
        }
        replications
            .estimate()
            .map_err(|_| ArithmeticAsianError::Numerical)
    }
}
