//! Values and positions of accumulated local effects belong together (GH #175).

use fdars_core::explain_generic::{generic_ale, FpcPredictor, TaskType};
use fdars_core::matrix::FdMatrix;

/// `x1^2 + x1 x2 / 2 - x2` for "curves" of two points, which are the scores.
struct Product {
    mean: Vec<f64>,
    weights: Vec<f64>,
    rotation: FdMatrix,
    scores: FdMatrix,
}

impl FpcPredictor for Product {
    fn fpca_mean(&self) -> &[f64] {
        &self.mean
    }
    fn fpca_rotation(&self) -> &FdMatrix {
        &self.rotation
    }
    fn ncomp(&self) -> usize {
        2
    }
    fn training_scores(&self) -> &FdMatrix {
        &self.scores
    }
    fn task_type(&self) -> TaskType {
        TaskType::Regression
    }
    fn fpca_weights(&self) -> &[f64] {
        &self.weights
    }
    fn predict_from_scores(&self, s: &[f64], _: Option<&[f64]>) -> f64 {
        s[0] * s[0] + 0.5 * s[0] * s[1] - s[1]
    }
}

/// The function `ALEPlot` of the R package ALEPlot 1.1 gives the effect at the edges `z` of the bins. Its steps, with
/// the bins of this crate (the edges are the sorted scores number `floor(b n / K)`, each bin includes its lower edge):
///
/// ```r
/// i <- 0:39; x1 <- ((7*i) %% 41)/8 - 2 + ((i*i) %% 5)/64; x2 <- ((11*i) %% 17)/8 - 1
/// f <- function(a, b) a^2 + 0.5*a*b - b
/// K <- 6; s <- sort(x1); z <- c(s[1], s[floor((1:(K-1))/K*40) + 1], s[40])
/// a <- as.numeric(cut(x1, z, right = FALSE, include.lowest = TRUE)); b <- as.numeric(table(a))
/// v <- c(0, cumsum(tapply(f(z[a+1], x2) - f(z[a], x2), a, mean)))
/// v <- v - sum((v[1:K] + v[2:(K+1)])/2*b)/sum(b)
/// (v[1:K] + v[2:(K+1)])/2
/// ```
#[test]
fn values_belong_to_the_midpoints_of_the_bins() {
    let n = 40;
    let mut data = FdMatrix::zeros(n, 2);
    for i in 0..n {
        data[(i, 0)] = ((7 * i) % 41) as f64 / 8.0 - 2.0 + ((i * i) % 5) as f64 / 64.0;
        data[(i, 1)] = ((11 * i) % 17) as f64 / 8.0 - 1.0;
    }
    let model = Product {
        mean: vec![0.0; 2],
        weights: vec![1.0; 2],
        rotation: FdMatrix::from_column_major(vec![1.0, 0.0, 0.0, 1.0], 2, 2).unwrap(),
        scores: data.clone(),
    };
    let ale = generic_ale(&model, &data, None, 0, 6).unwrap();
    assert_eq!(
        ale.bin_edges,
        [-2.0, -1.234375, -0.3125, 0.5625, 1.3125, 2.140625, 3.0]
    );
    assert_eq!(ale.bin_counts, [6, 7, 7, 6, 7, 7]);
    let expected = [
        0.261727614630,
        -1.723263549805,
        -2.345665196010,
        -1.404258946010,
        0.755461338588,
        4.292779976981,
    ];
    let error = |(a, b): (&f64, &f64)| (a - b).abs();
    let largest = ale
        .ale_values
        .iter()
        .zip(&expected)
        .map(error)
        .fold(0.0, f64::max);
    assert!(largest < 1e-10, "{largest}: {:?}", ale.ale_values);
}
