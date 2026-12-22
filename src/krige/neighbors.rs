//! Radius search for local kriging: a k-d tree over the conditioning points.
//!
//! Uses [`kiddo::ImmutableKdTree`], whose dimension is a compile-time
//! constant. [`Neighbors`] dispatches on the dimension of the positions:
//! 1D to 4D (e.g. 3D + time) each get their own tree. More than 4 dimensions
//! are not supported.

use std::num::NonZeroUsize;

use kiddo::{ImmutableKdTree, SquaredEuclidean};
use ndarray::{ArrayView1, ArrayView2};

use crate::krige::KrigeError;

/// k-d tree over the conditioning points with a fixed search radius,
/// dispatched on the dimension.
pub(crate) enum Neighbors {
    /// 1D positions
    D1(Tree<1>),
    /// 2D positions
    D2(Tree<2>),
    /// 3D positions
    D3(Tree<3>),
    /// 4D positions
    D4(Tree<4>),
}

impl Neighbors {
    /// Build the tree over the columns of `cond_pos` (shape `(dim, n)`,
    /// `dim` 1 to 4, finite values).
    pub(crate) fn new(cond_pos: ArrayView2<'_, f64>, radius: f64) -> Result<Self, KrigeError> {
        match cond_pos.nrows() {
            1 => Tree::new(cond_pos, radius).map(Self::D1),
            2 => Tree::new(cond_pos, radius).map(Self::D2),
            3 => Tree::new(cond_pos, radius).map(Self::D3),
            4 => Tree::new(cond_pos, radius).map(Self::D4),
            dim => Err(KrigeError::InvalidInput(format!(
                "local kriging supports 1 to 4 dimensions, got {dim}"
            ))),
        }
    }

    /// Conditioning points within the radius of `target`, sorted by
    /// distance: `(indices, distances)`, both empty if there are none.
    pub(crate) fn within(&self, target: ArrayView1<'_, f64>) -> (Vec<usize>, Vec<f64>) {
        match self {
            Self::D1(tree) => tree.within(target),
            Self::D2(tree) => tree.within(target),
            Self::D3(tree) => tree.within(target),
            Self::D4(tree) => tree.within(target),
        }
    }

    /// The `n` conditioning points nearest to `target` within the radius,
    /// sorted by distance: `(indices, distances)`. Fewer if the radius holds
    /// fewer points.
    pub(crate) fn nearest(
        &self,
        target: ArrayView1<'_, f64>,
        n: NonZeroUsize,
    ) -> (Vec<usize>, Vec<f64>) {
        match self {
            Self::D1(tree) => tree.nearest(target, n),
            Self::D2(tree) => tree.nearest(target, n),
            Self::D3(tree) => tree.nearest(target, n),
            Self::D4(tree) => tree.nearest(target, n),
        }
    }
}

/// k-d tree for `K`-dimensional points (items are the column indices).
pub(crate) struct Tree<const K: usize> {
    tree: ImmutableKdTree<f64, K>,
    /// squared radius: the tree compares squared distances (no square roots)
    radius_sq: f64,
}

impl<const K: usize> Tree<K> {
    /// Errors if the tree can't be built, e.g. for more points than its
    /// `u32` item indices can number (`u32::MAX + 1`).
    fn new(cond_pos: ArrayView2<'_, f64>, radius: f64) -> Result<Self, KrigeError> {
        let points: Vec<[f64; K]> = cond_pos.columns().into_iter().map(point::<K>).collect();
        let tree = ImmutableKdTree::new_from_slice(&points).map_err(|e| {
            KrigeError::InvalidInput(format!("cannot build the neighbor search tree: {e}"))
        })?;
        Ok(Self {
            tree,
            radius_sq: radius * radius,
        })
    }

    fn within(&self, target: ArrayView1<'_, f64>) -> (Vec<usize>, Vec<f64>) {
        self.tree
            .query(&point::<K>(target))
            .within::<SquaredEuclidean<f64>>(self.radius_sq)
            .execute()
            .into_iter()
            .map(|nb| (nb.item as usize, nb.distance.sqrt()))
            .unzip()
    }

    fn nearest(&self, target: ArrayView1<'_, f64>, n: NonZeroUsize) -> (Vec<usize>, Vec<f64>) {
        self.tree
            .query(&point::<K>(target))
            .nearest_n::<SquaredEuclidean<f64>>(n)
            .within(self.radius_sq)
            .execute()
            .into_iter()
            .map(|nb| (nb.item as usize, nb.distance.sqrt()))
            .unzip()
    }
}

/// Copy a position (length `K`) into a `K`-array.
fn point<const K: usize>(pos: ArrayView1<'_, f64>) -> [f64; K] {
    debug_assert_eq!(pos.len(), K, "position has the wrong dimension");
    std::array::from_fn(|d| pos[d])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::krige::test_util::Lcg;
    use ndarray::{array, Array1, Array2};

    /// All points within `radius`, sorted by distance (brute force).
    fn brute_force(cond_pos: &Array2<f64>, target: &Array1<f64>, radius: f64) -> Vec<usize> {
        let mut found: Vec<(f64, usize)> = cond_pos
            .columns()
            .into_iter()
            .enumerate()
            .map(|(i, p)| ((&p - target).mapv(|d| d * d).sum().sqrt(), i))
            .filter(|&(d, _)| d <= radius)
            .collect();
        found.sort_by(|a, b| a.partial_cmp(b).unwrap());
        found.into_iter().map(|(_, i)| i).collect()
    }

    #[test]
    fn matches_brute_force_in_1d_to_4d() {
        let mut rng = Lcg(3);
        for dim in 1..=4 {
            let cond_pos = Array2::from_shape_fn((dim, 500), |_| rng.uniform(0.0, 10.0));
            let nb = Neighbors::new(cond_pos.view(), 2.0).unwrap();
            for _ in 0..50 {
                let target = Array1::from_shape_fn(dim, |_| rng.uniform(-1.0, 11.0));
                let (idx, dist) = nb.within(target.view());
                assert_eq!(idx, brute_force(&cond_pos, &target, 2.0), "dim {dim}");
                assert!(dist.windows(2).all(|w| w[0] <= w[1]), "sorted by distance");
                assert!(dist.iter().all(|&d| d <= 2.0));
            }
        }
    }

    #[test]
    fn nearest_are_the_first_points_within_the_radius() {
        let mut rng = Lcg(4);
        for dim in 1..=4 {
            let cond_pos = Array2::from_shape_fn((dim, 300), |_| rng.uniform(0.0, 10.0));
            for radius in [2.0, f64::INFINITY] {
                let nb = Neighbors::new(cond_pos.view(), radius).unwrap();
                for n in [1, 5, 40, 1000] {
                    let target = Array1::from_shape_fn(dim, |_| rng.uniform(-1.0, 11.0));
                    let (idx, dist) = nb.nearest(target.view(), NonZeroUsize::new(n).unwrap());
                    let mut all = brute_force(&cond_pos, &target, radius);
                    all.truncate(n);
                    assert_eq!(idx, all, "dim {dim}, radius {radius}, n {n}");
                    assert!(dist.windows(2).all(|w| w[0] <= w[1]), "sorted by distance");
                }
            }
        }
    }

    #[test]
    fn radius_is_inclusive() {
        // points at exactly the radius belong to the neighborhood
        let cond_pos = array![[0.0, 3.0, 3.0 + 1e-9], [0.0, 4.0, 4.0]];
        let nb = Neighbors::new(cond_pos.view(), 5.0).unwrap();
        let (idx, dist) = nb.within(array![0.0, 0.0].view());
        assert_eq!(idx, vec![0, 1]);
        assert_eq!(dist, vec![0.0, 5.0]);
        let (idx, _) = nb.nearest(array![0.0, 0.0].view(), NonZeroUsize::new(3).unwrap());
        assert_eq!(idx, vec![0, 1]);
    }

    #[test]
    fn more_than_four_dimensions_is_an_error() {
        let cond_pos = Array2::<f64>::zeros((5, 10));
        assert!(matches!(
            Neighbors::new(cond_pos.view(), 1.0),
            Err(KrigeError::InvalidInput(_))
        ));
    }
}
