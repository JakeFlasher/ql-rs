//! Seeded random-feature (extreme-learning-machine) ridge regression.
//!
//! The hidden layer is sampled once at fit time and is kept frozen.  Only the
//! linear readout is fitted, which makes this a useful small surrogate for
//! pricing and calibration maps.  This module deliberately makes no claim that
//! a fitted volatility surface is arbitrage free; callers must validate any
//! financial shape constraints separately.

use nalgebra::DMatrix;
use thiserror::Error;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum RandomFeatureActivation {
    #[default]
    Tanh,
    Relu,
    Sine,
}

#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum RandomFeatureError {
    #[error("random-feature training requires at least one sample")]
    EmptySamples,
    #[error("random-feature input rows have inconsistent dimensions")]
    InputDimensionMismatch,
    #[error("random-feature targets have inconsistent dimensions")]
    TargetDimensionMismatch,
    #[error("random-feature input and target row counts differ")]
    SampleCountMismatch,
    #[error("random-feature training requires at least one input and hidden unit")]
    InvalidDimension,
    #[error("random-feature regularization must be finite and strictly positive")]
    InvalidRegularization,
    #[error("random-feature weights must be finite and non-negative with positive total")]
    InvalidWeights,
    #[error("random-feature input, target, or prediction contains a non-finite value")]
    NonFinite,
    #[error("random-feature ridge system is singular")]
    Singular,
    #[error("random-feature prediction has the wrong input dimension")]
    PredictionDimensionMismatch,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RandomFeatureFitOptions {
    pub hidden_units: usize,
    pub seed: u64,
    pub lambda: f64,
    pub activation: RandomFeatureActivation,
}

impl Default for RandomFeatureFitOptions {
    fn default() -> Self {
        Self {
            hidden_units: 64,
            seed: 0x9e37_79b9_7f4a_7c15,
            lambda: 1e-8,
            activation: RandomFeatureActivation::Tanh,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct RandomFeatureRegressor {
    pub activation: RandomFeatureActivation,
    pub seed: u64,
    pub lambda: f64,
    pub input_dim: usize,
    pub output_dim: usize,
    pub feature_mean: Vec<f64>,
    pub feature_std: Vec<f64>,
    /// Frozen hidden-layer coefficients, indexed by hidden unit then input.
    pub hidden_weights: Vec<Vec<f64>>,
    pub hidden_bias: Vec<f64>,
    /// Readout coefficients, indexed by output then `[intercept, hidden...]`.
    pub readout: Vec<Vec<f64>>,
}

#[derive(Clone, Copy, Debug)]
struct XorShift64(u64);

impl XorShift64 {
    fn new(seed: u64) -> Self {
        // A zero xorshift state is absorbing.  Keep seed=0 a valid,
        // reproducible request while avoiding that state.
        Self(if seed == 0 {
            0x9e37_79b9_7f4a_7c15
        } else {
            seed
        })
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn uniform_signed(&mut self) -> f64 {
        // 53 high bits give an exactly reproducible binary64 fraction.
        let u = (self.next_u64() >> 11) as f64 * (1.0 / ((1_u64 << 53) as f64));
        2.0 * u - 1.0
    }
}

impl RandomFeatureRegressor {
    pub fn fit(
        features: &[Vec<f64>],
        targets: &[Vec<f64>],
        weights: Option<&[f64]>,
        options: RandomFeatureFitOptions,
    ) -> Result<Self, RandomFeatureError> {
        let n = features.len();
        if n == 0 {
            return Err(RandomFeatureError::EmptySamples);
        }
        if targets.len() != n {
            return Err(RandomFeatureError::SampleCountMismatch);
        }
        let d = features[0].len();
        if d == 0 || options.hidden_units == 0 {
            return Err(RandomFeatureError::InvalidDimension);
        }
        let p = targets[0].len();
        if p == 0 {
            return Err(RandomFeatureError::InvalidDimension);
        }
        if !options.lambda.is_finite() || options.lambda <= 0.0 {
            return Err(RandomFeatureError::InvalidRegularization);
        }
        if features.iter().any(|row| row.len() != d) {
            return Err(RandomFeatureError::InputDimensionMismatch);
        }
        if targets.iter().any(|row| row.len() != p) {
            return Err(RandomFeatureError::TargetDimensionMismatch);
        }
        if features
            .iter()
            .flatten()
            .chain(targets.iter().flatten())
            .any(|x| !x.is_finite())
        {
            return Err(RandomFeatureError::NonFinite);
        }

        // A common power-of-two unit keeps the total in range without
        // perturbing ordinary ratios. Keep the original weights for tiny rows.
        let weight_unit = if let Some(ws) = weights {
            if ws.len() != n || ws.iter().any(|&w| !w.is_finite() || w < 0.0) {
                return Err(RandomFeatureError::InvalidWeights);
            }
            let peak = ws.iter().copied().fold(0.0_f64, f64::max);
            if peak.is_subnormal() {
                // Subnormals encode the leading power of two in the significand.
                f64::from_bits(1 << peak.to_bits().ilog2())
            } else {
                f64::from_bits(peak.to_bits() & f64::INFINITY.to_bits())
            }
        } else {
            1.0
        };
        let rows = features
            .iter()
            .zip(targets)
            .enumerate()
            .filter_map(|(i, (x, y))| {
                let w = weights.map_or(1.0, |ws| ws[i]);
                (w > 0.0).then_some((x, y, w))
            });
        let (active, weight_sum, min_weight) = rows
            .clone()
            .fold((0usize, 0.0, f64::MAX), |(n, sum, min), (_, _, w)| {
                (n + 1, sum + w / weight_unit, min.min(w))
            });
        if !weight_sum.is_finite() || weight_sum <= 0.0 {
            return Err(RandomFeatureError::InvalidWeights);
        }
        let probability = |w: f64| (w / weight_unit) / weight_sum;
        let tiny_weights = !probability(min_weight).is_normal();
        let row_scale = |w: f64| {
            let p = probability(w);
            if p.is_normal() {
                p.sqrt()
            } else {
                w.sqrt() / weight_unit.sqrt() / weight_sum.sqrt()
            }
        };

        let columns = options
            .hidden_units
            .checked_add(1)
            .ok_or(RandomFeatureError::InvalidDimension)?;
        let augmented_rows = active
            .checked_add(columns)
            .ok_or(RandomFeatureError::InvalidDimension)?;
        let max_elements = isize::MAX as usize / size_of::<f64>();
        if options.hidden_units > max_elements / d || augmented_rows > max_elements / columns.max(p)
        {
            return Err(RandomFeatureError::InvalidDimension);
        }

        // Standardize only rows with positive weight, in input order.
        let mut mean = vec![0.0; d];
        let mut std = vec![1.0; d];
        let first = rows
            .clone()
            .next()
            .ok_or(RandomFeatureError::InvalidWeights)?
            .0;
        for j in 0..d {
            // A rounded mean of identical observations can create a spurious
            // one-ulp standard deviation and amplify the Jacobian.
            if rows.clone().all(|(row, _, _)| row[j] == first[j]) {
                mean[j] = first[j];
                continue;
            }
            mean[j] = rows
                .clone()
                .map(|(row, _, w)| (w / weight_unit) * row[j])
                .sum::<f64>()
                / weight_sum;
            if tiny_weights || !mean[j].is_finite() {
                mean[j] = rows
                    .clone()
                    .map(|(row, _, w)| {
                        let p = probability(w);
                        if p.is_normal() {
                            row[j] * p
                        } else {
                            let scale = row_scale(w);
                            row[j] * scale * scale
                        }
                    })
                    .sum();
            } else {
                let variance = rows
                    .clone()
                    .map(|(row, _, w)| {
                        let delta = row[j] - mean[j];
                        (w / weight_unit) * delta * delta
                    })
                    .sum::<f64>()
                    / weight_sum;
                if variance.is_normal() {
                    std[j] = variance.sqrt();
                    continue;
                }
            }
            // A weighted residual can fit even when its square or weight cannot.
            let sigma = rows.clone().fold(0.0_f64, |norm, (row, _, w)| {
                let scale = row_scale(w);
                let delta = row[j] - mean[j];
                norm.hypot(if delta.is_finite() {
                    delta * scale
                } else {
                    row[j] * scale - mean[j] * scale
                })
            });
            if !sigma.is_finite() {
                return Err(RandomFeatureError::NonFinite);
            }
            if sigma > 0.0 {
                std[j] = sigma;
            }
        }

        let mut rng = XorShift64::new(options.seed);
        let mut hidden_weights = vec![vec![0.0; d]; options.hidden_units];
        let mut hidden_bias = vec![0.0; options.hidden_units];
        for h in 0..options.hidden_units {
            for weight in hidden_weights[h].iter_mut() {
                *weight = rng.uniform_signed();
            }
            hidden_bias[h] = rng.uniform_signed();
        }
        // Fit [sqrt(W / sum(W)) H; sqrt(lambda) I] by QR.
        let mut augmented = DMatrix::zeros(augmented_rows, columns);
        let mut augmented_targets = DMatrix::zeros(augmented_rows, p);
        for (i, (x, y, w)) in rows.enumerate() {
            let scale = row_scale(w);
            let z = standardized_row(x, &mean, &std)?;
            augmented[(i, 0)] = scale;
            for h in 0..options.hidden_units {
                let pre = preactivation(&hidden_weights[h], &z, hidden_bias[h])?;
                augmented[(i, h + 1)] = scale * activate(options.activation, pre);
            }
            for o in 0..p {
                augmented_targets[(i, o)] = scale * y[o];
            }
        }
        let lambda_sqrt = options.lambda.sqrt();
        for j in 0..columns {
            augmented[(active + j, j)] = lambda_sqrt;
        }
        let qr = augmented.qr();
        qr.q_tr_mul(&mut augmented_targets);
        let beta = qr
            .r()
            .solve_upper_triangular(&augmented_targets.rows(0, columns))
            .ok_or(RandomFeatureError::Singular)?;
        if beta.iter().any(|x| !x.is_finite()) {
            return Err(RandomFeatureError::NonFinite);
        }
        let readout = (0..p)
            .map(|o| (0..columns).map(|j| beta[(j, o)]).collect())
            .collect();
        Ok(Self {
            activation: options.activation,
            seed: options.seed,
            lambda: options.lambda,
            input_dim: d,
            output_dim: p,
            feature_mean: mean,
            feature_std: std,
            hidden_weights,
            hidden_bias,
            readout,
        })
    }

    fn validate_model(&self) -> Result<(), RandomFeatureError> {
        let h = self.hidden_weights.len();
        if self.input_dim == 0 || self.output_dim == 0 || h == 0 {
            return Err(RandomFeatureError::InvalidDimension);
        }
        if self.feature_mean.len() != self.input_dim
            || self.feature_std.len() != self.input_dim
            || self.hidden_bias.len() != h
            || self
                .hidden_weights
                .iter()
                .any(|w| w.len() != self.input_dim)
            || self.readout.len() != self.output_dim
            || self.readout.iter().any(|r| r.len() != h + 1)
        {
            return Err(RandomFeatureError::InvalidDimension);
        }
        if self.feature_mean.iter().any(|x| !x.is_finite())
            || self.feature_std.iter().any(|x| !x.is_finite() || *x <= 0.0)
            || self.hidden_bias.iter().any(|x| !x.is_finite())
            || self.hidden_weights.iter().flatten().any(|x| !x.is_finite())
            || self.readout.iter().flatten().any(|x| !x.is_finite())
        {
            return Err(RandomFeatureError::NonFinite);
        }
        Ok(())
    }

    pub fn predict(&self, input: &[f64]) -> Result<Vec<f64>, RandomFeatureError> {
        let design = self.design_row(input)?;
        let mut output = vec![0.0; self.output_dim];
        for (o, value) in output.iter_mut().enumerate() {
            *value = dot(&self.readout[o], &design);
        }
        if output.iter().any(|x| !x.is_finite()) {
            return Err(RandomFeatureError::NonFinite);
        }
        Ok(output)
    }

    /// Jacobian with rows for outputs and columns for original input features.
    /// ReLU uses the conventional zero derivative at its kink.
    pub fn jacobian(&self, input: &[f64]) -> Result<Vec<Vec<f64>>, RandomFeatureError> {
        let z = self.standardized_input(input)?;
        let mut out = vec![vec![0.0; self.input_dim]; self.output_dim];
        for h in 0..self.hidden_weights.len() {
            let pre = preactivation(&self.hidden_weights[h], &z, self.hidden_bias[h])?;
            let dact = activation_derivative(self.activation, pre);
            // A saturated slope may only become representable after converting
            // from standardized feature units. Preserve the exponential until then.
            let wide = ql_ad::ScaledJetCoeff::from_f64;
            let tail = (self.activation == RandomFeatureActivation::Tanh && !dact.is_normal())
                .then(|| ql_math::scaled_math::scaled_exp(wide(-pre.abs()) * 2.0) * 4.0);
            if dact == 0.0 && tail.is_none() {
                continue;
            }
            for o in 0..self.output_dim {
                let readout = self.readout[o][h + 1];
                let coefficient = readout * dact;
                for j in 0..self.input_dim {
                    let weight = self.hidden_weights[h][j];
                    let numerator = coefficient * weight;
                    out[o][j] +=
                        if tail.is_none() && coefficient.is_normal() && numerator.is_normal() {
                            numerator / self.feature_std[j]
                        } else {
                            let slope = tail.unwrap_or_else(|| wide(dact));
                            (slope * readout * weight / self.feature_std[j]).to_f64()
                        };
                }
            }
        }
        if out.iter().flatten().any(|x| !x.is_finite()) {
            return Err(RandomFeatureError::NonFinite);
        }
        Ok(out)
    }

    fn standardized_input(&self, input: &[f64]) -> Result<Vec<f64>, RandomFeatureError> {
        self.validate_model()?;
        if input.len() != self.input_dim {
            return Err(RandomFeatureError::PredictionDimensionMismatch);
        }
        standardized_row(input, &self.feature_mean, &self.feature_std)
    }

    fn design_row(&self, input: &[f64]) -> Result<Vec<f64>, RandomFeatureError> {
        let z = self.standardized_input(input)?;
        let mut design = Vec::with_capacity(self.hidden_weights.len() + 1);
        design.push(1.0);
        for h in 0..self.hidden_weights.len() {
            let pre = preactivation(&self.hidden_weights[h], &z, self.hidden_bias[h])?;
            design.push(activate(self.activation, pre));
        }
        Ok(design)
    }
}

fn standardized_row(
    row: &[f64],
    mean: &[f64],
    std: &[f64],
) -> Result<Vec<f64>, RandomFeatureError> {
    let standardized = row
        .iter()
        .zip(mean.iter().zip(std))
        .map(|(&x, (&m, &s))| {
            let delta = x - m;
            if delta.is_finite() {
                delta / s
            } else {
                x / s - m / s
            }
        })
        .collect::<Vec<_>>();
    if standardized.iter().any(|x| !x.is_finite()) {
        return Err(RandomFeatureError::NonFinite);
    }
    Ok(standardized)
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(&x, &y)| x * y).sum()
}

fn preactivation(weights: &[f64], z: &[f64], bias: f64) -> Result<f64, RandomFeatureError> {
    let pre = dot(weights, z) + bias;
    if !pre.is_finite() {
        return Err(RandomFeatureError::NonFinite);
    }
    Ok(pre)
}

fn activate(kind: RandomFeatureActivation, x: f64) -> f64 {
    match kind {
        RandomFeatureActivation::Tanh => x.tanh(),
        RandomFeatureActivation::Relu => x.max(0.0),
        RandomFeatureActivation::Sine => x.sin(),
    }
}

fn activation_derivative(kind: RandomFeatureActivation, x: f64) -> f64 {
    match kind {
        RandomFeatureActivation::Tanh => crate::discontinuous_dml::tanh_and_slope(x).1,
        RandomFeatureActivation::Relu => {
            if x > 0.0 {
                1.0
            } else {
                0.0
            }
        }
        RandomFeatureActivation::Sine => x.cos(),
    }
}
