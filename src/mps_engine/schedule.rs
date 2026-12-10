use super::input::PreparedPass;
use ndarray::{ArrayView1, ArrayView2};

pub(super) struct OffsetTable<'a> {
    pub(super) rows: ArrayView2<'a, i64>,
    distances: Vec<OffsetDistance>,
}

struct OffsetDistance {
    squared: f64,
    euclidean: f64,
}

impl<'a> OffsetTable<'a> {
    pub(super) fn new(rows: ArrayView2<'a, i64>) -> Self {
        let distances = rows
            .rows()
            .into_iter()
            .map(|offset| {
                let squared: f64 = offset
                    .iter()
                    .map(|&component| (component as f64) * (component as f64))
                    .sum();
                OffsetDistance {
                    squared,
                    euclidean: squared.sqrt(),
                }
            })
            .collect();
        Self { rows, distances }
    }

    pub(super) fn norm(&self, index: usize) -> f64 {
        self.distances[index].euclidean
    }
}

pub(super) struct Neighbor {
    pub(super) flat: usize,
    pub(super) offset_index: usize,
}

/// Selected neighbours of one visit, per variable.
pub(super) struct CachedNode {
    pub(super) by_variable: Vec<Vec<Neighbor>>,
}

/// Visit position of each scheduled grid cell, compact when the path allows it.
pub(super) enum PositionMap {
    Compact(Vec<u32>),
    Wide(Vec<usize>),
}

impl PositionMap {
    /// Map each cell of `path_flat` to its visit position. Returns `None` for a
    /// repeated cell. Every entry of `path_flat` must be below `size`.
    pub(super) fn new(path_flat: &[usize], size: usize) -> Option<Self> {
        // `u32::MAX` marks an unvisited cell, so compact positions stay below it.
        if let Ok(len) = u32::try_from(path_flat.len()) {
            let mut map = vec![u32::MAX; size];
            for (&cell, position) in path_flat.iter().zip(0..len) {
                if map[cell] != u32::MAX {
                    return None;
                }
                map[cell] = position;
            }
            Some(Self::Compact(map))
        } else {
            let mut map = vec![usize::MAX; size];
            for (position, &cell) in path_flat.iter().enumerate() {
                if map[cell] != usize::MAX {
                    return None;
                }
                map[cell] = position;
            }
            Some(Self::Wide(map))
        }
    }

    pub(super) fn get(&self, cell: usize) -> Option<usize> {
        match self {
            Self::Compact(map) => (map[cell] != u32::MAX).then_some(map[cell] as usize),
            Self::Wide(map) => (map[cell] != usize::MAX).then_some(map[cell]),
        }
    }
}

/// Flat index of an in-bounds, active neighbour cell.
fn active_neighbor(
    coords: ArrayView1<'_, i64>,
    offset: ArrayView1<'_, i64>,
    shape: ArrayView1<'_, i64>,
    strides: &[usize],
    mask: Option<ArrayView1<'_, u8>>,
) -> Option<usize> {
    let mut flat = 0_usize;
    for axis in 0..shape.len() {
        // Validation bounds offsets so that the sum cannot overflow.
        let coordinate = coords[axis] + offset[axis];
        if coordinate >= shape[axis] {
            return None;
        }
        flat += usize::try_from(coordinate).ok()? * strides[axis];
    }
    mask.is_none_or(|active| active[flat] != 0).then_some(flat)
}

/// Nearest eligible neighbours for each variable of one visit.
///
/// `eligible(variable, flat)` reports whether an active in-bounds cell can be
/// used. Selection stops at the radius or at `n_neighbors`.
fn select_neighbors(
    pass: &PreparedPass<'_>,
    node: usize,
    mut eligible: impl FnMut(usize, usize) -> bool,
) -> CachedNode {
    let coords = pass.path.coords.row(node);
    let offsets = &pass.offsets;
    let by_variable = pass
        .variables
        .iter()
        .enumerate()
        .map(|(variable, config)| {
            let radius_sq = config.max_radius.map(|r| r * r);
            let mut selected = Vec::with_capacity(config.n_neighbors.min(offsets.rows.nrows()));
            for (offset_index, (offset, distance)) in offsets
                .rows
                .rows()
                .into_iter()
                .zip(&offsets.distances)
                .enumerate()
            {
                if radius_sq.is_some_and(|limit| distance.squared > limit) {
                    break;
                }
                let Some(flat) = active_neighbor(
                    coords,
                    offset,
                    pass.grid.shape,
                    &pass.grid_strides,
                    pass.grid.active_mask,
                ) else {
                    continue;
                };
                if eligible(variable, flat) {
                    selected.push(Neighbor { flat, offset_index });
                    if selected.len() == config.n_neighbors {
                        break;
                    }
                }
            }
            selected
        })
        .collect();
    CachedNode { by_variable }
}

/// Neighbour cache and dependency level of every visit in a simulation pass.
///
/// A neighbour is usable when it is hard data or was visited earlier. A visit
/// is one level past the deepest earlier visit it reads.
pub(super) fn build_neighbor_cache(pass: &PreparedPass<'_>) -> (Vec<CachedNode>, Vec<usize>) {
    let conditioned = pass.grid.conditioned;
    let visits = pass.path_flat.len();
    let mut levels = vec![0_usize; visits];
    let mut cache = Vec::with_capacity(visits);
    for node in 0..visits {
        let mut level = 0_usize;
        let cached = select_neighbors(pass, node, |variable, flat| {
            let dependency = if conditioned[(variable, flat)] == 0 {
                pass.positions.get(flat)
            } else {
                None
            };
            match dependency {
                None => true,
                Some(position) if position < node => {
                    level = level.max(levels[position] + 1);
                    true
                }
                Some(_) => false,
            }
        });
        levels[node] = level;
        cache.push(cached);
    }
    (cache, levels)
}

/// Neighbour cache for a post-processing (cleanup) pass.
///
/// Unlike [`build_neighbor_cache`], every in-bounds cell within radius is an
/// eligible neighbour: a cleanup pass runs over an already-complete field, so
/// the neighbourhood is fully informed (Meerschman et al. 2013, Sect. 4) and
/// is independent of visit order. Each node keeps the nearest
/// `n_neighbors[variable]` offsets. A separate position-oriented dependency DAG
/// preserves Gauss-Seidel read/write order during parallel execution.
pub(super) fn build_cleanup_neighbor_cache(pass: &PreparedPass<'_>) -> Vec<CachedNode> {
    (0..pass.path_flat.len())
        .map(|node| select_neighbors(pass, node, |_, _| true))
        .collect()
}

/// Deterministic dependency level of every visit in a cleanup pass.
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
/// Gauss-Seidel at any thread count.
pub(super) fn build_cleanup_levels(cache: &[CachedNode], positions: &PositionMap) -> Vec<usize> {
    let n = cache.len();
    // Lower-position neighbours per node (duplicates are harmless for the max).
    let mut lower_adj: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (i, cached) in cache.iter().enumerate() {
        for by_var in &cached.by_variable {
            for neighbor in by_var {
                let Some(other) = positions.get(neighbor.flat) else {
                    continue;
                };
                if other == i {
                    continue;
                }
                let (lo, hi) = if other < i { (other, i) } else { (i, other) };
                lower_adj[hi].push(lo);
            }
        }
    }
    let mut node_level = vec![0_usize; n];
    for hi in 0..n {
        node_level[hi] = lower_adj[hi]
            .iter()
            .map(|&lo| node_level[lo] + 1)
            .max()
            .unwrap_or(0);
    }
    node_level
}

/// Group visits by dependency level, keeping path order within each level.
pub(super) fn group_levels(node_level: &[usize]) -> Vec<Vec<usize>> {
    let level_count = node_level.iter().max().map_or(0, |&level| level + 1);
    let mut levels = vec![Vec::new(); level_count];
    for (node, &level) in node_level.iter().enumerate() {
        levels[level].push(node);
    }
    levels
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mps_engine::{
        Grid, PassInputs, PassMode, PathInputs, SearchParams, TrainingImages, VariableConfig,
        Variables,
    };
    use ndarray::{array, Array1, Array2};

    fn two_neighbors() -> VariableConfig {
        VariableConfig {
            n_neighbors: 2,
            max_radius: None,
            weight: 1.0,
            metric: crate::mps::Metric::Categorical,
            distance_power: 0.0,
            cond_weight: 1.0,
        }
    }

    /// Prepare a one-dimensional pass over `fields` and call `check` with it.
    fn with_pass(
        mode: PassMode,
        path: Array2<i64>,
        fields: Array2<f64>,
        conditioned: Array2<u8>,
        mask: Option<Array1<u8>>,
        offsets: Array2<i64>,
        check: impl FnOnce(&PreparedPass<'_>),
    ) {
        let visits = path.nrows();
        let shape = array![fields.ncols() as i64];
        let configs: Vec<_> = (0..fields.nrows()).map(|_| two_neighbors()).collect();
        let ti = Array2::from_shape_fn((fields.nrows(), 4), |(_, i)| (i % 2) as f64);
        let ranges = Array1::ones(fields.nrows());
        let u_start = Array1::zeros(visits);
        let u_fallback = Array2::zeros((visits, 1));
        let domain = Array1::zeros(visits);
        let ti_shape = array![4_i64];
        let penalty = Array1::<f64>::zeros(0);
        let inputs = PassInputs {
            training: TrainingImages {
                rows: ti.view(),
                shape: ti_shape.view(),
                ranges: ranges.view(),
                zones: None,
            },
            grid: Grid {
                shape: shape.view(),
                fields: fields.view(),
                conditioned: conditioned.view(),
                active_mask: mask.as_ref().map(|mask| mask.view()),
            },
            path: PathInputs {
                coords: path.view(),
                lag_matrices: None,
                u_start: u_start.view(),
                u_fallback: u_fallback.view(),
                domain: domain.view(),
            },
            offsets: offsets.view(),
            variables: Variables {
                configs: &configs,
                penalty: penalty.view(),
            },
            search: SearchParams {
                threshold: 0.0,
                scan_fraction: 1.0,
                random_scan: false,
                partial_boundary: false,
                num_threads: 1,
            },
        };
        check(&inputs.prepare(mode).expect("valid test pass"));
    }

    #[test]
    fn active_mask_excludes_holes_from_main_and_cleanup_neighbors() {
        for mode in [PassMode::Simulation, PassMode::Cleanup] {
            with_pass(
                mode,
                array![[0_i64], [2_i64]],
                array![[0.0, f64::NAN, 1.0]],
                array![[0_u8, 0, 0]],
                Some(array![1_u8, 0, 1]),
                array![[-1_i64], [1_i64], [-2_i64], [2_i64]],
                |pass| {
                    if mode.is_cleanup() {
                        let cleanup = build_cleanup_neighbor_cache(pass);
                        assert_eq!(cleanup[0].by_variable[0].len(), 1);
                        assert_eq!(cleanup[0].by_variable[0][0].flat, 2);
                        assert_eq!(cleanup[1].by_variable[0][0].flat, 0);
                    } else {
                        let (cache, levels) = build_neighbor_cache(pass);
                        assert!(cache[0].by_variable[0].is_empty());
                        assert_eq!(cache[1].by_variable[0].len(), 1);
                        assert_eq!(cache[1].by_variable[0][0].flat, 0);
                        assert_eq!(levels, [0, 1]);
                    }
                },
            );
        }
    }

    #[test]
    fn shared_positions_treat_conditioning_per_variable() {
        with_pass(
            PassMode::Simulation,
            array![[0_i64], [1], [2]],
            array![[f64::NAN, 1.0, f64::NAN], [f64::NAN, f64::NAN, f64::NAN]],
            array![[0_u8, 1, 0], [0, 0, 0]],
            None,
            array![[-1_i64], [1]],
            |pass| {
                let (cache, levels) = build_neighbor_cache(pass);
                assert_eq!(cache[0].by_variable[0][0].flat, 1);
                assert!(cache[0].by_variable[1].is_empty());
                assert_eq!(levels, [0, 1, 2]);
                assert_eq!(group_levels(&levels), vec![vec![0], vec![1], vec![2]]);
            },
        );
    }

    #[test]
    fn position_map_marks_visits_and_rejects_repeats() {
        let positions = PositionMap::new(&[2, 0], 3).expect("unique path");
        assert_eq!(positions.get(0), Some(1));
        assert_eq!(positions.get(1), None);
        assert_eq!(positions.get(2), Some(0));
        assert!(PositionMap::new(&[], 3).is_some_and(|map| map.get(0).is_none()));
        assert!(PositionMap::new(&[1, 0, 1], 3).is_none());
    }

    #[test]
    fn group_levels_keeps_path_order_within_levels() {
        assert_eq!(
            group_levels(&[1, 0, 1, 0, 2]),
            vec![vec![1, 3], vec![0, 2], vec![4]]
        );
        assert!(group_levels(&[]).is_empty());
    }

    #[test]
    fn cleanup_levels_order_mutual_neighbours_by_visit_position() {
        // Three colinear eligible nodes 0,1,2 at positions 0,1,2 with nearest
        // neighbours: each adjacent pair is an edge, so levels are 0,1,2 (a
        // chain) -- the Gauss-Seidel sweep cannot parallelise colinear reads.
        with_pass(
            PassMode::Cleanup,
            array![[0_i64], [1_i64], [2_i64]],
            array![[0.0, 1.0, 0.0]],
            array![[0_u8, 0, 0]],
            None,
            array![[-1_i64], [1_i64]],
            |pass| {
                let cache = build_cleanup_neighbor_cache(pass);
                let levels = build_cleanup_levels(&cache, &pass.positions);
                assert_eq!(levels, [0, 1, 2]);
            },
        );
    }
}
