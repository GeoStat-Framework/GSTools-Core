use super::{c_strides, flat_index, flat_index_iter};
use ndarray::{ArrayView1, ArrayView2};

#[derive(Clone)]
pub(super) struct Neighbor {
    pub(super) flat: usize,
    pub(super) lag: Vec<i64>,
}

pub(super) struct CachedNode {
    pub(super) by_variable: Vec<Vec<Neighbor>>,
    pub(super) level: usize,
}

fn active_neighbor(
    coords: ArrayView1<'_, i64>,
    offset: ArrayView1<'_, i64>,
    shape: ArrayView1<'_, i64>,
    strides: &[i64],
    mask: Option<ArrayView1<'_, u8>>,
) -> Option<usize> {
    let mut candidate = Vec::with_capacity(shape.len());
    for axis in 0..shape.len() {
        let coordinate = coords[axis] + offset[axis];
        if coordinate < 0 || coordinate >= shape[axis] {
            return None;
        }
        candidate.push(coordinate);
    }
    let flat = flat_index(&candidate, strides);
    mask.is_none_or(|active| active[flat] != 0).then_some(flat)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn build_neighbor_cache(
    path: ArrayView2<'_, i64>,
    sim_shape: ArrayView1<'_, i64>,
    offsets: ArrayView2<'_, i64>,
    conditioned: ArrayView2<'_, u8>,
    n_neighbors: ArrayView1<'_, i64>,
    max_radius: ArrayView1<'_, f64>,
    active_mask: Option<ArrayView1<'_, u8>>,
) -> Vec<CachedNode> {
    let variable_count = conditioned.nrows();
    let sg_size = sim_shape.iter().product::<i64>() as usize;
    let strides = c_strides(sim_shape);
    let path_flat: Vec<usize> = path
        .rows()
        .into_iter()
        .map(|coords| flat_index_iter(coords.iter().copied(), &strides))
        .collect();

    let mut path_maps = vec![vec![-1_i64; sg_size]; variable_count];
    for variable in 0..variable_count {
        for (index, &flat) in path_flat.iter().enumerate() {
            path_maps[variable][flat] = index as i64;
        }
        for flat in 0..sg_size {
            if conditioned[(variable, flat)] != 0 {
                path_maps[variable][flat] = -1;
            }
        }
    }

    let mut levels = vec![0_usize; path.nrows()];
    let mut cache = Vec::with_capacity(path.nrows());
    for node in 0..path.nrows() {
        let coords = path.row(node);
        let mut by_variable = Vec::with_capacity(variable_count);
        let mut level = 0_usize;
        for variable in 0..variable_count {
            let radius_sq = if max_radius[variable].is_finite() {
                Some(max_radius[variable] * max_radius[variable])
            } else {
                None
            };
            let mut selected =
                Vec::with_capacity((n_neighbors[variable] as usize).min(offsets.nrows()));
            for offset in offsets.rows() {
                let distance_sq: f64 = offset
                    .iter()
                    .map(|&component| (component as f64) * (component as f64))
                    .sum();
                if radius_sq.is_some_and(|limit| distance_sq > limit) {
                    break;
                }
                let Some(flat) = active_neighbor(coords, offset, sim_shape, &strides, active_mask)
                else {
                    continue;
                };
                let dependency = path_maps[variable][flat];
                if dependency == -1 || dependency < node as i64 {
                    if dependency >= 0 {
                        level = level.max(levels[dependency as usize] + 1);
                    }
                    selected.push(Neighbor {
                        flat,
                        lag: offset.to_vec(),
                    });
                    if selected.len() == n_neighbors[variable] as usize {
                        break;
                    }
                }
            }
            by_variable.push(selected);
        }
        levels[node] = level;
        cache.push(CachedNode { by_variable, level });
    }
    cache
}

/// Neighbour cache for a post-processing (cleanup) pass.
///
/// Unlike [`build_neighbor_cache`], every in-bounds cell within radius is an
/// eligible neighbour: a cleanup pass runs over an already-complete field, so
/// the neighbourhood is fully informed (Meerschman et al. 2013, Sect. 4) and
/// is independent of visit order. Each node keeps the nearest
/// `n_neighbors[variable]` offsets. A separate position-oriented dependency DAG
/// preserves Gauss-Seidel read/write order during parallel execution.
pub(super) fn build_cleanup_neighbor_cache(
    path: ArrayView2<'_, i64>,
    sim_shape: ArrayView1<'_, i64>,
    offsets: ArrayView2<'_, i64>,
    n_neighbors: ArrayView1<'_, i64>,
    max_radius: ArrayView1<'_, f64>,
    variable_count: usize,
    active_mask: Option<ArrayView1<'_, u8>>,
) -> Vec<CachedNode> {
    let strides = c_strides(sim_shape);
    let mut cache = Vec::with_capacity(path.nrows());
    for node in 0..path.nrows() {
        let coords = path.row(node);
        let mut by_variable = Vec::with_capacity(variable_count);
        for variable in 0..variable_count {
            let radius_sq = if max_radius[variable].is_finite() {
                Some(max_radius[variable] * max_radius[variable])
            } else {
                None
            };
            let mut selected =
                Vec::with_capacity((n_neighbors[variable] as usize).min(offsets.nrows()));
            for offset in offsets.rows() {
                let distance_sq: f64 = offset
                    .iter()
                    .map(|&component| (component as f64) * (component as f64))
                    .sum();
                if radius_sq.is_some_and(|limit| distance_sq > limit) {
                    break;
                }
                let Some(flat) = active_neighbor(coords, offset, sim_shape, &strides, active_mask)
                else {
                    continue;
                };
                selected.push(Neighbor {
                    flat,
                    lag: offset.to_vec(),
                });
                if selected.len() == n_neighbors[variable] as usize {
                    break;
                }
            }
            by_variable.push(selected);
        }
        cache.push(CachedNode {
            by_variable,
            level: 0,
        });
    }
    cache
}

/// Deterministic dependency levels for a parallel cleanup pass.
///
/// Edges are oriented by *visit position*: for every eligible-node neighbour
/// pair the lower position precedes the higher, so the visit order is itself a
/// topological order (Meerschman et al. 2013, Sect. 4, realised as a DAG). An
/// earlier-position neighbour is a read-after-write true dependency (the node
/// reads its refreshed value); a later-position neighbour is a write-after-read
/// anti-dependency (the node reads its stale value, so it must run before that
/// neighbour overwrites). Because `n_neighbors` truncation makes the read
/// relation asymmetric, a pair may be found from either endpoint — taking the
/// union (any sighting creates the edge) yields the same levels regardless.
///
/// `level[node]` is one past the deepest lower-position neighbour. Nodes in one
/// level are mutually non-adjacent (an edge forces distinct levels), so a
/// read-the-snapshot/commit-after-level scheduler reproduces serial
/// Gauss-Seidel at any thread count. Returns the per-level node groups, the
/// level count, and the widest level.
pub(super) fn build_cleanup_levels(
    cache: &[CachedNode],
    path: ArrayView2<'_, i64>,
    sim_shape: ArrayView1<'_, i64>,
) -> (Vec<Vec<usize>>, usize, usize) {
    let n = path.nrows();
    let strides = c_strides(sim_shape);
    let sg_size = sim_shape.iter().product::<i64>() as usize;
    // Visit position of each eligible node by flat cell (-1 = frozen / absent).
    let mut pos_map = vec![-1_i64; sg_size];
    for (i, coords) in path.rows().into_iter().enumerate() {
        pos_map[flat_index_iter(coords.iter().copied(), &strides)] = i as i64;
    }
    // Lower-position neighbours per node (duplicates are harmless for the max).
    let mut lower_adj: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (i, cached) in cache.iter().enumerate() {
        for by_var in &cached.by_variable {
            for neighbor in by_var {
                let other = pos_map[neighbor.flat];
                if other < 0 || other as usize == i {
                    continue;
                }
                let other = other as usize;
                let (lo, hi) = if other < i { (other, i) } else { (i, other) };
                lower_adj[hi].push(lo);
            }
        }
    }
    let mut node_level = vec![0_usize; n];
    for hi in 0..n {
        let level = lower_adj[hi]
            .iter()
            .map(|&lo| node_level[lo] + 1)
            .max()
            .unwrap_or(0);
        node_level[hi] = level;
    }
    let level_count = node_level.iter().copied().max().map_or(0, |l| l + 1);
    let mut levels = vec![Vec::new(); level_count];
    for (node, &level) in node_level.iter().enumerate() {
        levels[level].push(node);
    }
    let max_width = levels.iter().map(Vec::len).max().unwrap_or(0);
    (levels, level_count, max_width)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn active_mask_excludes_holes_from_main_and_cleanup_neighbors() {
        let path = array![[0_i64], [2_i64]];
        let shape = array![3_i64];
        let offsets = array![[-1_i64], [1_i64], [-2_i64], [2_i64]];
        let conditioned = array![[0_u8, 0, 0]];
        let neighbors = array![2_i64];
        let radius = array![f64::NAN];
        let mask = array![1_u8, 0, 1];
        let cache = build_neighbor_cache(
            path.view(),
            shape.view(),
            offsets.view(),
            conditioned.view(),
            neighbors.view(),
            radius.view(),
            Some(mask.view()),
        );
        assert!(cache[0].by_variable[0].is_empty());
        assert_eq!(cache[1].by_variable[0].len(), 1);
        assert_eq!(cache[1].by_variable[0][0].flat, 0);
        let cleanup = build_cleanup_neighbor_cache(
            path.view(),
            shape.view(),
            offsets.view(),
            neighbors.view(),
            radius.view(),
            1,
            Some(mask.view()),
        );
        assert_eq!(cleanup[0].by_variable[0].len(), 1);
        assert_eq!(cleanup[0].by_variable[0][0].flat, 2);
        assert_eq!(cleanup[1].by_variable[0][0].flat, 0);
    }

    #[test]
    fn cleanup_levels_order_mutual_neighbours_by_visit_position() {
        // Three colinear eligible nodes 0,1,2 at positions 0,1,2 with nearest
        // neighbours: each adjacent pair is an edge, so levels are 0,1,2 (a
        // chain) -- the Gauss-Seidel sweep cannot parallelise colinear reads.
        let path = array![[0_i64], [1_i64], [2_i64]];
        let cache = build_cleanup_neighbor_cache(
            path.view(),
            array![3_i64].view(),
            array![[-1_i64], [1_i64]].view(),
            array![2_i64].view(),
            array![f64::NAN].view(),
            1,
            None,
        );
        let (levels, level_count, max_width) =
            build_cleanup_levels(&cache, path.view(), array![3_i64].view());
        assert_eq!(level_count, 3);
        assert_eq!(max_width, 1);
        assert_eq!(levels, vec![vec![0], vec![1], vec![2]]);
    }
}
