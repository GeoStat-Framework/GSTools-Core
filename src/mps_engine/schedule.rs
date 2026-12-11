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
    shape: ArrayView1<'_, usize>,
    strides: &[usize],
    mask: Option<ArrayView1<'_, u8>>,
) -> Option<usize> {
    let mut flat = 0_usize;
    for axis in 0..shape.len() {
        // Validation bounds offsets so that the sum cannot overflow.
        let coordinate = usize::try_from(coords[axis] + offset[axis]).ok()?;
        if coordinate >= shape[axis] {
            return None;
        }
        flat += coordinate * strides[axis];
    }
    mask.is_none_or(|active| active[flat] != 0).then_some(flat)
}

/// Visit the nearest eligible neighbours of one variable at one visit.
///
/// Offsets are tried in distance order. `accept(offset_index, flat)` is called
/// for every active in-bounds cell and returns whether the cell is used.
/// Selection stops at the radius or after `n_neighbors` accepted cells. The
/// result depends only on the path, the masks and the conditioning, never on
/// field values, so the level builders and the node kernel select the same
/// neighbours.
pub(super) fn select_neighbors(
    pass: &PreparedPass<'_>,
    node: usize,
    variable: usize,
    mut accept: impl FnMut(usize, usize) -> bool,
) {
    let config = &pass.variables[variable];
    let coords = pass.path.coords.row(node);
    let offsets = &pass.offsets;
    let radius_sq = config.max_radius.map(|r| r * r);
    let mut selected = 0_usize;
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
        if accept(offset_index, flat) {
            selected += 1;
            if selected == config.n_neighbors {
                break;
            }
        }
    }
}

/// Dependency of a simulation visit on a neighbour cell.
pub(super) enum Dependency {
    /// The cell cannot be read: it is visited later and not hard data.
    Unavailable,
    /// The cell is hard data or informed outside the path.
    Fixed,
    /// The cell is written by the visit at this earlier position.
    Visit(usize),
}

/// Whether simulation visit `node` may read `flat` for `variable`. A cell is
/// usable when it is hard data for that variable or visited earlier.
pub(super) fn simulation_dependency(
    pass: &PreparedPass<'_>,
    node: usize,
    variable: usize,
    flat: usize,
) -> Dependency {
    if pass.grid.conditioned[(variable, flat)] != 0 {
        return Dependency::Fixed;
    }
    match pass.positions.get(flat) {
        None => Dependency::Fixed,
        Some(position) if position < node => Dependency::Visit(position),
        Some(_) => Dependency::Unavailable,
    }
}

/// Dependency level of every visit in a simulation pass: one level past the
/// deepest earlier visit it reads.
pub(super) fn simulation_levels(pass: &PreparedPass<'_>) -> Vec<usize> {
    let mut levels = vec![0_usize; pass.path_flat.len()];
    for node in 0..levels.len() {
        let mut level = 0_usize;
        for variable in 0..pass.variables.len() {
            select_neighbors(pass, node, variable, |_, flat| match simulation_dependency(
                pass, node, variable, flat,
            ) {
                Dependency::Unavailable => false,
                Dependency::Fixed => true,
                Dependency::Visit(position) => {
                    level = level.max(levels[position] + 1);
                    true
                }
            });
        }
        levels[node] = level;
    }
    levels
}

/// Deterministic dependency level of every visit in a cleanup pass.
///
/// A cleanup pass runs over a complete field, so every active in-bounds cell
/// is an eligible neighbour (Meerschman et al. 2013, Sect. 4). A visit reads
/// the refreshed values of earlier visits and the stale values of later ones,
/// so every pair of visits where one reads the other is ordered by visit
/// position. `n_neighbors` truncation makes reading asymmetric, so a pair can
/// be found from either endpoint. Nodes in one level are never such a pair,
/// so a read-the-snapshot/commit-after-level scheduler reproduces serial
/// Gauss–Seidel at any thread count.
pub(super) fn cleanup_levels(pass: &PreparedPass<'_>) -> Vec<usize> {
    levels_in_path_order(pass.path_flat.len(), |node, read| {
        for variable in 0..pass.variables.len() {
            select_neighbors(pass, node, variable, |_, flat| {
                if let Some(position) = pass.positions.get(flat) {
                    read.push(position);
                }
                true
            });
        }
    })
}

/// Longest-path levels of the graph that orders every read pair by position.
///
/// `reads(node, out)` appends the positions read by `node`. In path order, a
/// node first takes one past the levels of the earlier nodes it reads; earlier
/// nodes that read it have already raised its level. Its level is then final
/// and is pushed to the later nodes it reads.
fn levels_in_path_order(
    visits: usize,
    mut reads: impl FnMut(usize, &mut Vec<usize>),
) -> Vec<usize> {
    let mut levels = vec![0_usize; visits];
    let mut read = Vec::new();
    for node in 0..visits {
        read.clear();
        reads(node, &mut read);
        for &other in &read {
            if other < node {
                levels[node] = levels[node].max(levels[other] + 1);
            }
        }
        let level = levels[node];
        for &other in &read {
            if other > node {
                levels[other] = levels[other].max(level + 1);
            }
        }
    }
    levels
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
        let shape = array![fields.ncols()];
        let configs: Vec<_> = (0..fields.nrows()).map(|_| two_neighbors()).collect();
        let ti = Array2::from_shape_fn((fields.nrows(), 4), |(_, i)| (i % 2) as f64);
        let ranges = Array1::ones(fields.nrows());
        let u_start = Array1::zeros(visits);
        let u_fallback = Array2::zeros((visits, 1));
        let domain = Array1::zeros(visits);
        let ti_shape = array![4_usize];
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
                num_threads: Some(1),
            },
        };
        check(
            &inputs
                .prepare(fields.view(), mode)
                .expect("valid test pass"),
        );
    }

    /// Selected neighbour cells of one variable, as the node kernel reads them.
    fn selected(
        pass: &PreparedPass<'_>,
        mode: PassMode,
        node: usize,
        variable: usize,
    ) -> Vec<usize> {
        let mut cells = Vec::new();
        select_neighbors(pass, node, variable, |_, flat| {
            let usable = mode.is_cleanup()
                || !matches!(
                    simulation_dependency(pass, node, variable, flat),
                    Dependency::Unavailable
                );
            if usable {
                cells.push(flat);
            }
            usable
        });
        cells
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
                        assert_eq!(selected(pass, mode, 0, 0), [2]);
                        assert_eq!(selected(pass, mode, 1, 0), [0]);
                        assert_eq!(cleanup_levels(pass), [0, 1]);
                    } else {
                        assert!(selected(pass, mode, 0, 0).is_empty());
                        assert_eq!(selected(pass, mode, 1, 0), [0]);
                        assert_eq!(simulation_levels(pass), [0, 1]);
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
                assert_eq!(selected(pass, PassMode::Simulation, 0, 0), [1]);
                assert!(selected(pass, PassMode::Simulation, 0, 1).is_empty());
                let levels = simulation_levels(pass);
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
        // Three colinear nodes read their adjacent nodes, so the levels form a
        // chain: the Gauss–Seidel sweep cannot parallelise colinear reads.
        with_pass(
            PassMode::Cleanup,
            array![[0_i64], [1_i64], [2_i64]],
            array![[0.0, 1.0, 0.0]],
            array![[0_u8, 0, 0]],
            None,
            array![[-1_i64], [1_i64]],
            |pass| assert_eq!(cleanup_levels(pass), [0, 1, 2]),
        );
    }

    /// Previous construction: collect every lower-position neighbour of each
    /// node from both endpoints, then take levels in path order.
    fn adjacency_levels(reads: &[Vec<usize>]) -> Vec<usize> {
        let mut lower_adj = vec![Vec::new(); reads.len()];
        for (node, read) in reads.iter().enumerate() {
            for &other in read {
                if other != node {
                    lower_adj[node.max(other)].push(node.min(other));
                }
            }
        }
        let mut levels = vec![0_usize; reads.len()];
        for node in 0..reads.len() {
            levels[node] = lower_adj[node]
                .iter()
                .map(|&lower| levels[lower] + 1)
                .max()
                .unwrap_or(0);
        }
        levels
    }

    fn path_order_levels(reads: &[Vec<usize>]) -> Vec<usize> {
        levels_in_path_order(reads.len(), |node, out| out.extend(&reads[node]))
    }

    #[test]
    fn path_order_levels_handle_edges_found_from_the_later_node() {
        // Node 2 reads 3 before 1. Pushing to 3 before node 2's own level is
        // final would give [0, 1, 2, 1] and let 3 run beside 1.
        let reads = vec![vec![], vec![0], vec![3, 1], vec![]];
        assert_eq!(path_order_levels(&reads), [0, 1, 2, 3]);
        assert_eq!(adjacency_levels(&reads), [0, 1, 2, 3]);
    }

    #[test]
    fn path_order_levels_match_adjacency_levels() {
        let mut state = 5_u64;
        let mut next = |bound: u64| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 33) % bound
        };
        // Every directed read graph on up to four visits, in both read orders.
        for visits in 1..=4_usize {
            let pairs: Vec<(usize, usize)> = (0..visits)
                .flat_map(|a| (0..visits).map(move |b| (a, b)))
                .filter(|(a, b)| a != b)
                .collect();
            for bits in 0..1_u32 << pairs.len() {
                let mut reads = vec![Vec::new(); visits];
                for (index, &(a, b)) in pairs.iter().enumerate() {
                    if bits >> index & 1 == 1 {
                        reads[a].push(b);
                    }
                }
                assert_eq!(path_order_levels(&reads), adjacency_levels(&reads));
                reads.iter_mut().for_each(|read| read.reverse());
                assert_eq!(path_order_levels(&reads), adjacency_levels(&reads));
            }
        }
        // Larger random graphs with self reads and duplicates.
        for _ in 0..2000 {
            let visits = 1 + next(64) as usize;
            let reads: Vec<Vec<usize>> = (0..visits)
                .map(|_| (0..next(9)).map(|_| next(visits as u64) as usize).collect())
                .collect();
            assert_eq!(path_order_levels(&reads), adjacency_levels(&reads));
        }
    }
}
