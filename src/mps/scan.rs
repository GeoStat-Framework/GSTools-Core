use super::distance::{
    categorical_candidate_distance, categorical_penalty_candidate_distance,
    continuous_candidate_distance, pruned_candidate_distance, variation_candidate_distance,
    with_ti_row, Cutoff, EventView, TiRow,
};
use ndarray::ArrayView1;
use std::borrow::Cow;
use std::collections::HashMap;

/// Metric applied to a variable's event.
#[derive(Clone, Copy)]
pub enum Metric {
    /// Weighted categorical mismatch.
    Categorical,
    /// Normalized continuous Lp distance.
    Lp {
        /// Positive exponent.
        p: f64,
    },
    /// Common-support mean-centered distance.
    Variation {
        /// Positive exponent.
        p: f64,
    },
    /// Weighted categorical mismatch using a packed penalty matrix.
    CategoricalPenalty {
        /// Start of the row-major matrix.
        offset: usize,
        /// Number of categories in the square matrix.
        ncat: usize,
    },
}

/// One variable's event, scored against its TI row at every candidate.
pub(crate) struct PreparedEvent<'a> {
    pub(crate) ti: TiRow<'a>,
    pub(crate) event: EventView<'a>,
    pub(crate) variable_weight: f64,
    pub(crate) metric: Metric,
    pub(crate) masked: bool,
    pub(crate) range: f64,
}

/// Candidate order and search budget for one scan.
#[derive(Clone, Copy)]
pub(crate) struct ScanOrder {
    /// Starting window index for sequential traversal.
    pub(crate) start: usize,
    /// Maximum candidates visited.
    pub(crate) budget: usize,
    /// Zero for best-candidate search with exact-match early exit.
    pub(crate) threshold: f64,
    /// Whether to sample a random prefix.
    pub(crate) random: bool,
    /// Seed for random candidate order.
    pub(crate) seed: u64,
}

/// Box of candidate centres in TI coordinates, enumerated in C order.
pub(crate) struct ScanWindow<'a> {
    lo: &'a [i64],
    shape: &'a [usize],
    ti_strides: &'a [i64],
    size: usize,
}

impl<'a> ScanWindow<'a> {
    /// Returns `None` for an empty window or one whose size overflows `usize`.
    /// The caller guarantees that every centre lies inside the TI.
    pub(crate) fn new(lo: &'a [i64], shape: &'a [usize], ti_strides: &'a [i64]) -> Option<Self> {
        let dim = lo.len();
        if dim == 0 || shape.len() != dim || ti_strides.len() != dim {
            return None;
        }
        let size = shape
            .iter()
            .try_fold(1_usize, |size, &extent| size.checked_mul(extent))?;
        if size == 0 {
            return None;
        }
        Some(Self {
            lo,
            shape,
            ti_strides,
            size,
        })
    }

    pub(crate) fn size(&self) -> usize {
        self.size
    }

    /// Flat TI index of the centre at C-order `position` in the window.
    fn flat_base(&self, mut position: usize) -> i64 {
        debug_assert!(position < self.size);
        let mut flat = 0_i64;
        for axis in (1..self.shape.len()).rev() {
            let extent = self.shape[axis];
            // The window lies inside the TI, so coordinates fit `i64`.
            let local = (position % extent) as i64;
            position /= extent;
            flat += (self.lo[axis] + local) * self.ti_strides[axis];
        }
        // What is left is the coordinate along the first axis.
        flat + (self.lo[0] + position as i64) * self.ti_strides[0]
    }

    /// Flat TI indices of the centres in C order from `start`, wrapping around
    /// at the end of the window. Only the first centre of a row is located.
    fn sequential(&self, start: usize) -> impl Iterator<Item = i64> + '_ {
        let last = self.shape.len() - 1;
        let (row_len, stride) = (self.shape[last], self.ti_strides[last]);
        let mut next_row = start;
        let mut base = 0;
        let mut left = 0;
        std::iter::from_fn(move || {
            if left == 0 {
                next_row %= self.size;
                base = self.flat_base(next_row);
                left = row_len - next_row % row_len;
                next_row += left;
            } else {
                base += stride;
            }
            left -= 1;
            Some(base)
        })
    }
}

pub(crate) struct ScanAnchor {
    /// Flat TI index of the winning candidate centre.
    pub(crate) flat: usize,
}

pub(crate) fn contiguous_slice<T: Clone>(view: ArrayView1<'_, T>) -> Cow<'_, [T]> {
    // Strided views must be copied in logical row-major order.
    match view.to_slice() {
        Some(slice) => Cow::Borrowed(slice),
        None => Cow::Owned(view.to_vec()),
    }
}

/// One step of a SplitMix64 PRNG; good avalanche, no low-bit structure.
#[inline]
fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Uniform integer in `[0, bound)` via Lemire's method with rejection; unbiased
/// (no modulo bias), `bound > 0`.
#[inline]
fn bounded_u64(state: &mut u64, bound: u64) -> u64 {
    let mut product = (splitmix64(state) as u128) * (bound as u128);
    let mut low = product as u64;
    if low < bound {
        let threshold = bound.wrapping_neg() % bound;
        while low < threshold {
            product = (splitmix64(state) as u128) * (bound as u128);
            low = product as u64;
        }
    }
    (product >> 64) as u64
}

/// Entries of the random scan's virtual array that were swapped. Reused across
/// nodes and cleared before every scan.
pub(crate) type ScanScratch = HashMap<usize, usize>;

/// Distinct positions in `[0, size)`, uniformly sampled WITHOUT replacement in
/// an order that depends only on `seed` and `size`.
///
/// Partial Fisher–Yates over a virtual array holding `k` at slot `k`, where
/// `swapped` stores only the slots that differ. Positions are drawn on demand,
/// so a scan pays only for the candidates it visits. Every draw is uniform over
/// the remaining positions, so a prefix of any length is an unbiased sample.
fn random_positions(
    size: usize,
    seed: u64,
    swapped: &mut ScanScratch,
) -> impl Iterator<Item = usize> + '_ {
    // Mix the node seed once so a zero seed is not a degenerate SplitMix start.
    let mut state = seed ^ 0xD1B5_4A32_D192_ED03;
    swapped.clear();
    (0..size).map(move |k| {
        // Draw slot j uniformly in [k, size); emit a[j], move a[k] into j.
        let j = k + bounded_u64(&mut state, (size - k) as u64) as usize;
        // Slot k is never read again: later draws only use slots above k.
        let displaced = swapped.remove(&k).unwrap_or(k);
        if j == k {
            displaced
        } else {
            swapped.insert(j, displaced).unwrap_or(j)
        }
    })
}

/// Unweighted distance of one variable's event at candidate centre `base`,
/// or `None` once `cutoff` rules the candidate out. Unmasked categorical,
/// penalty, L1 and L2 events test the cutoff after every lag; the other
/// metrics are scored in full and tested by the caller.
#[inline(always)]
fn variable_distance(
    event: &PreparedEvent<'_>,
    base: i64,
    penalty: &[f64],
    cutoff: &Cutoff,
) -> Option<f64> {
    #[cfg(test)]
    tests::SCORED.with(|count| count.set(count.get() + 1));
    let PreparedEvent {
        ti,
        event,
        metric,
        masked,
        range,
        ..
    } = *event;
    with_ti_row!(ti, row, {
        if !masked {
            if let Some(distance) =
                pruned_candidate_distance(base, event, row, metric, range, penalty, cutoff)
            {
                #[cfg(test)]
                if distance.is_none() {
                    tests::PRUNED.with(|count| count.set(count.get() + 1));
                }
                return distance;
            }
        }
        Some(match metric {
            Metric::Categorical => categorical_candidate_distance(base, event, row, masked),
            Metric::CategoricalPenalty { offset, ncat } => categorical_penalty_candidate_distance(
                base, event, row, penalty, offset, ncat, masked,
            ),
            Metric::Lp { p } => continuous_candidate_distance(base, event, row, range, p, masked),
            Metric::Variation { p } => {
                variation_candidate_distance(base, event, row, range, p, masked)
            }
        })
    })
}

/// Divide a combined distance by the active weight total when it lies in
/// `(0, 1)`; otherwise return it unchanged.
#[inline(always)]
pub(super) fn normalize(distance: f64, active_weight_total: f64) -> f64 {
    if active_weight_total > 0.0 && active_weight_total < 1.0 {
        distance / active_weight_total
    } else {
        distance
    }
}

/// Scan the window in the requested order and return the selected anchor.
pub(crate) fn scan_prepared(
    window: &ScanWindow<'_>,
    events: &[PreparedEvent<'_>],
    order: &ScanOrder,
    penalty: &[f64],
    active_weight_total: f64,
    center_is_eligible: impl Fn(usize) -> bool,
    scratch: &mut ScanScratch,
) -> Option<ScanAnchor> {
    // Each order is lazy and gets its own copy of the scoring loop.
    if order.random {
        let bases = random_positions(window.size, order.seed, scratch)
            .take(order.budget)
            .map(|position| window.flat_base(position));
        select_candidate(
            bases,
            events,
            order.threshold,
            penalty,
            active_weight_total,
            center_is_eligible,
        )
    } else {
        let budget = order.budget.min(window.size);
        select_candidate(
            window.sequential(order.start).take(budget),
            events,
            order.threshold,
            penalty,
            active_weight_total,
            center_is_eligible,
        )
    }
}

/// Select among the candidate centres `bases`, given as flat TI indices.
///
/// With a positive threshold the first candidate below it is accepted;
/// otherwise a zero distance is accepted at once. Without acceptance the
/// first minimum in scan order wins. Candidates with NaN distance are never
/// selected.
fn select_candidate(
    bases: impl Iterator<Item = i64>,
    events: &[PreparedEvent<'_>],
    threshold: f64,
    penalty: &[f64],
    active_weight_total: f64,
    center_is_eligible: impl Fn(usize) -> bool,
) -> Option<ScanAnchor> {
    let dsbc = threshold <= 0.0;
    let mut best_distance = f64::INFINITY;
    let mut best_anchor = None;
    for base in bases {
        if !center_is_eligible(base as usize) {
            continue;
        }

        // Remaining terms are nonnegative (or NaN, which is never selected),
        // so a normalized prefix that cannot beat the incumbent or the
        // threshold rules the candidate out without scoring the rest.
        let (leading, last) = match events.split_last() {
            Some((last, leading)) => (leading, Some(last)),
            None => (events, None),
        };
        let bound = best_distance.max(threshold);
        let cutoff = |prior, event: &PreparedEvent<'_>| Cutoff {
            prior,
            weight: event.variable_weight,
            total: active_weight_total,
            bound,
        };
        let mut distance = 0.0_f64;
        let mut rejected = false;
        for event in leading {
            let Some(score) = variable_distance(event, base, penalty, &cutoff(distance, event))
            else {
                rejected = true;
                break;
            };
            distance += event.variable_weight * score;
            let lower = normalize(distance, active_weight_total);
            if lower.is_finite() && lower >= bound {
                rejected = true;
                break;
            }
        }
        if rejected {
            continue;
        }
        if let Some(last) = last {
            let Some(score) = variable_distance(last, base, penalty, &cutoff(distance, last))
            else {
                continue;
            };
            distance += last.variable_weight * score;
        }
        let distance = normalize(distance, active_weight_total);

        if (dsbc && distance <= 0.0) || (!dsbc && distance < threshold) {
            return Some(ScanAnchor {
                flat: base as usize,
            });
        }
        if distance < best_distance {
            best_distance = distance;
            best_anchor = Some(ScanAnchor {
                flat: base as usize,
            });
        }
    }
    best_anchor
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::{array, Array2};
    use std::cell::Cell;

    thread_local! {
        /// Variable distances evaluated on this thread.
        pub(super) static SCORED: Cell<usize> = const { Cell::new(0) };
        /// Candidates rejected inside one variable's lag loop on this thread.
        pub(super) static PRUNED: Cell<usize> = const { Cell::new(0) };
    }

    /// The first `count` positions of the random scan order.
    fn random_scan_positions(size: usize, seed: u64, count: usize) -> Vec<usize> {
        random_positions(size, seed, &mut ScanScratch::default())
            .take(count)
            .collect()
    }

    /// Scanner without early rejection: score every eligible candidate fully.
    fn reference_scan(
        window: &ScanWindow<'_>,
        events: &[PreparedEvent<'_>],
        order: &ScanOrder,
        penalty: &[f64],
        total: f64,
    ) -> Option<usize> {
        let size = window.size();
        let count = order.budget.min(size);
        let positions: Vec<usize> = if order.random {
            random_scan_positions(size, order.seed, count)
        } else {
            (0..count).map(|k| (order.start + k) % size).collect()
        };
        let mut best = (f64::INFINITY, None);
        for position in positions {
            let base = window.flat_base(position);
            let mut distance = 0.0_f64;
            for event in events {
                distance += event.variable_weight
                    * variable_distance(event, base, penalty, &Cutoff::NONE).unwrap();
            }
            let distance = normalize(distance, total);
            if (order.threshold <= 0.0 && distance <= 0.0)
                || (order.threshold > 0.0 && distance < order.threshold)
            {
                return Some(base as usize);
            }
            if distance < best.0 {
                best = (distance, Some(base as usize));
            }
        }
        best.1
    }

    fn lcg(state: &mut u64) -> u64 {
        *state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        *state >> 33
    }

    #[test]
    fn early_rejection_selects_the_unpruned_anchor() {
        let mut state = 3_u64;
        let mut scored = (0_usize, 0_usize);
        PRUNED.with(|count| count.set(0));
        for case in 0..3000 {
            let size = 24_usize;
            let variables = 1 + (lcg(&mut state) % 4) as usize;
            let extreme = case % 17 == 0;
            let ti = Array2::from_shape_fn((variables, size + 4), |(v, i)| {
                let value = (lcg(&mut state) % 4) as f64;
                if v == 1 && case % 5 == 0 && i % 7 == 3 {
                    f64::NAN
                } else if extreme && v > 0 {
                    value * 8.0e307
                } else {
                    value
                }
            });
            let lags: Vec<Vec<i64>> = (0..variables)
                .map(|_| (0..1 + lcg(&mut state) % 4).map(|k| k as i64).collect())
                .map(|lags: Vec<i64>| {
                    if case % 2 == 0 {
                        (0..4).collect()
                    } else {
                        lags
                    }
                })
                .collect();
            let values: Vec<Vec<f64>> = lags
                .iter()
                .map(|l| l.iter().map(|_| (lcg(&mut state) % 4) as f64).collect())
                .collect();
            let weights: Vec<Vec<f64>> = lags
                .iter()
                .map(|l| {
                    let raw: Vec<f64> = l.iter().map(|_| (lcg(&mut state) % 3) as f64).collect();
                    let sum: f64 = raw.iter().sum();
                    raw.iter()
                        .map(|w| if sum > 0.0 { w / sum } else { 0.0 })
                        .collect()
                })
                .collect();
            let penalty = [
                0.0, 0.25, 0.5, 1.0, 0.75, 0.0, 0.5, 0.25, 0.5, 0.125, 0.0, 1.0, 0.0, 1.0, 0.5, 0.0,
            ];
            let variable_weights: Vec<f64> = (0..variables)
                .map(|_| [0.0, 0.1, 0.25, 0.4, 1.0][(lcg(&mut state) % 5) as usize])
                .collect();
            let events: Vec<_> = (0..variables)
                .filter(|&v| variable_weights[v] != 0.0)
                .map(|v| PreparedEvent {
                    ti: TiRow::new(ti.row(v)),
                    event: EventView {
                        values: &values[v],
                        lags: &lags[v],
                        weights: &weights[v],
                    },
                    variable_weight: variable_weights[v],
                    metric: match (v + case) % 6 {
                        0 => Metric::Categorical,
                        1 => Metric::Lp { p: 1.0 },
                        2 => Metric::Lp { p: 2.5 },
                        3 => Metric::Variation { p: 2.0 },
                        4 => Metric::Lp { p: 2.0 },
                        _ => Metric::CategoricalPenalty { offset: 0, ncat: 4 },
                    },
                    masked: v == 1 && case % 5 == 0,
                    range: 3.0,
                })
                .collect();
            let total = ndarray::Array1::from_iter(events.iter().map(|e| e.variable_weight)).sum();
            let (lo, shape, strides) = (array![0_i64], array![size], array![1_i64]);
            let window = ScanWindow::new(
                lo.as_slice().unwrap(),
                shape.as_slice().unwrap(),
                strides.as_slice().unwrap(),
            )
            .unwrap();
            // Thresholds include exact candidate distances and their neighbours.
            let threshold = match case % 6 {
                0 | 1 => 0.0,
                2 => 0.25,
                3 => f64::from_bits(0.25_f64.to_bits() + 1),
                4 => f64::from_bits(0.5_f64.to_bits() - 1),
                _ => 0.5,
            };
            let order = ScanOrder {
                start: (lcg(&mut state) % size as u64) as usize,
                budget: 1 + (lcg(&mut state) % (size as u64 + 3)) as usize,
                threshold,
                random: case % 3 == 0,
                seed: lcg(&mut state),
            };
            SCORED.with(|count| count.set(0));
            let expected = reference_scan(&window, &events, &order, &penalty, total);
            let full = SCORED.with(Cell::get);
            SCORED.with(|count| count.set(0));
            let got = scan_prepared(
                &window,
                &events,
                &order,
                &penalty,
                total,
                |_| true,
                &mut ScanScratch::default(),
            )
            .map(|anchor| anchor.flat);
            let pruned = SCORED.with(Cell::get);
            assert_eq!(got, expected, "case {case}");
            assert!(pruned <= full);
            scored = (scored.0 + full, scored.1 + pruned);
        }
        // Early rejection must actually skip work on these scans, both
        // between variables and inside one variable's lags.
        assert!(scored.1 < scored.0, "{scored:?}");
        assert!(PRUNED.with(Cell::get) > 0);
    }

    #[test]
    fn sampler_prefixes_cover_permutations_and_cap_budgets() {
        for size in [1, 2, 3, 4, 7, 8, 10, 31] {
            for seed in [0, 1, u64::MAX, 0x8000_0000_0000_0000] {
                let full = random_scan_positions(size, seed, size);
                let mut sorted = full.clone();
                sorted.sort_unstable();
                assert_eq!(sorted, (0..size).collect::<Vec<_>>());
                assert_eq!(full, random_scan_positions(size, seed, size + 7));
                for count in 0..=size {
                    assert_eq!(full[..count], random_scan_positions(size, seed, count));
                }
            }
        }
        assert!(random_scan_positions(0, 0, 5).is_empty());
    }

    #[test]
    fn sampler_ordered_prefix_frequency_regression() {
        // Fixed sample and predeclared generous tolerance: every ordered triple
        // of four distinct positions has probability 1/24. This detects gross
        // prefix bias, not a proof of PRNG uniformity or stream independence.
        let mut counts = std::collections::HashMap::new();
        for seed in 0..24_000 {
            *counts.entry(random_scan_positions(4, seed, 3)).or_insert(0) += 1;
        }
        assert_eq!(counts.len(), 24);
        assert!(counts.values().all(|&n| (800..=1200).contains(&n)));
    }

    #[test]
    fn bounded_integer_rejects_low_product_region() {
        let bound = (1_u64 << 63) + 1;
        let threshold = bound.wrapping_neg() % bound;
        let initial = (0..100)
            .find(|&seed| {
                let mut state = seed;
                ((splitmix64(&mut state) as u128 * bound as u128) as u64) < threshold
            })
            .unwrap();
        let mut expected_state = initial;
        let mut draws = 0;
        let expected = loop {
            let product = splitmix64(&mut expected_state) as u128 * bound as u128;
            draws += 1;
            if product as u64 >= threshold {
                break (product >> 64) as u64;
            }
        };
        assert!(draws > 1);
        let mut state = initial;
        assert_eq!(bounded_u64(&mut state, bound), expected);
        assert_eq!(state, expected_state);
    }

    #[test]
    fn bounded_integer_edges_stay_in_range() {
        for bound in [1, 2, 3, 7, 8, u64::MAX / 2 + 1, u64::MAX] {
            let mut state = u64::MAX;
            for _ in 0..1000 {
                assert!(bounded_u64(&mut state, bound) < bound);
            }
        }
    }

    #[test]
    fn random_scan_positions_are_distinct_and_in_range() {
        use std::collections::HashSet;
        // Full window: a permutation of [0, win_size).
        let full = random_scan_positions(10, 12345, 10);
        assert_eq!(full.len(), 10);
        assert_eq!(full.iter().copied().collect::<HashSet<_>>().len(), 10);
        assert!(full.iter().all(|&p| p < 10));
        // Non-power-of-two window, partial budget: still distinct + in range.
        let partial = random_scan_positions(7, 999, 5);
        assert_eq!(partial.len(), 5);
        assert_eq!(partial.iter().copied().collect::<HashSet<_>>().len(), 5);
        assert!(partial.iter().all(|&p| p < 7));
        // Deterministic for a fixed seed; different seeds generally differ.
        assert_eq!(
            random_scan_positions(64, 42, 8),
            random_scan_positions(64, 42, 8)
        );
        assert_ne!(
            random_scan_positions(64, 42, 8),
            random_scan_positions(64, 43, 8)
        );
    }

    #[test]
    fn random_scan_first_position_is_unbiased() {
        // A 4-cell window with a budget of 1 must be able to
        // pick every position first. The old power-of-two LCG produced only
        // 1 or 2 mod 4 first, never 0 or 3.
        use std::collections::HashSet;
        let firsts: HashSet<usize> = (0..64u64)
            .map(|seed| random_scan_positions(4, seed, 1)[0])
            .collect();
        assert_eq!(firsts, HashSet::from([0, 1, 2, 3]));
    }

    /// One variable's event for a test scan over a one-dimensional TI.
    struct Var<'a> {
        row: usize,
        values: &'a [f64],
        lags: &'a [i64],
        weights: &'a [f64],
        weight: f64,
        metric: Metric,
        masked: bool,
        range: f64,
    }

    impl<'a> Var<'a> {
        fn new(row: usize, values: &'a [f64], lags: &'a [i64], weights: &'a [f64]) -> Self {
            Self {
                row,
                values,
                lags,
                weights,
                weight: 1.0,
                metric: Metric::Categorical,
                masked: false,
                range: 1.0,
            }
        }
    }

    /// Scan window positions `0..size` and return the winning flat centre.
    /// With `targets`, centres need finite values in those TI rows.
    fn scan(
        ti: &Array2<f64>,
        size: i64,
        vars: &[Var<'_>],
        order: (usize, usize, f64),
        targets: Option<&[usize]>,
    ) -> Option<usize> {
        let (lo, shape, strides) = (array![0_i64], array![size as usize], array![1_i64]);
        let window = ScanWindow::new(
            lo.as_slice().unwrap(),
            shape.as_slice().unwrap(),
            strides.as_slice().unwrap(),
        )
        .unwrap();
        let total = ndarray::Array1::from_iter(vars.iter().map(|var| var.weight)).sum();
        let events: Vec<_> = vars
            .iter()
            .filter(|var| var.weight != 0.0)
            .map(|var| PreparedEvent {
                ti: TiRow::new(ti.row(var.row)),
                event: EventView {
                    values: var.values,
                    lags: var.lags,
                    weights: var.weights,
                },
                variable_weight: var.weight,
                metric: var.metric,
                masked: var.masked,
                range: var.range,
            })
            .collect();
        let (start, budget, threshold) = order;
        let order = ScanOrder {
            start,
            budget,
            threshold,
            random: false,
            seed: 0,
        };
        scan_prepared(
            &window,
            &events,
            &order,
            &[],
            total,
            |base| targets.is_none_or(|rows| rows.iter().all(|&row| ti[(row, base)].is_finite())),
            &mut ScanScratch::default(),
        )
        .map(|anchor| anchor.flat)
    }

    #[test]
    fn full_scan_multivariate_uses_one_shared_anchor() {
        let ti = array![[0.0, 1.0, 1.0, 0.0], [0.0, 9.0, 2.0, 5.0]];
        let vars = [
            Var {
                weight: 0.5,
                ..Var::new(0, &[1.0], &[0], &[1.0])
            },
            Var {
                weight: 0.5,
                metric: Metric::Lp { p: 1.0 },
                range: 10.0,
                ..Var::new(1, &[2.0], &[0], &[1.0])
            },
        ];
        assert_eq!(scan(&ti, 4, &vars, (0, 4, 0.0), None), Some(2));
    }

    #[test]
    fn full_scan_ds_threshold_is_strict() {
        let ti = array![[0.5, 0.4]];
        let vars = [Var {
            metric: Metric::Lp { p: 1.0 },
            ..Var::new(0, &[0.0], &[0], &[1.0])
        }];
        assert_eq!(scan(&ti, 2, &vars, (0, 2, 0.5), None), Some(1));
    }

    #[test]
    fn full_scan_dsbc_tie_keeps_first_in_scan_order() {
        let ti = array![[0.0, 1.0, 1.0]];
        let vars = [Var::new(0, &[1.0], &[0], &[1.0])];
        assert_eq!(scan(&ti, 3, &vars, (1, 2, 0.0), None), Some(1));
    }

    #[test]
    fn full_scan_skips_invalid_target_centres_and_can_return_none() {
        let vars = [Var::new(0, &[1.0], &[0], &[1.0])];
        let ti = array![[1.0, 1.0, 1.0], [f64::NAN, 7.0, 8.0]];
        assert_eq!(scan(&ti, 3, &vars, (0, 3, 0.0), Some(&[1])), Some(1));
        let all_invalid = array![[1.0, 1.0, 1.0], [f64::NAN, f64::NAN, f64::NAN]];
        assert_eq!(scan(&all_invalid, 3, &vars, (0, 3, 0.0), Some(&[1])), None);
    }

    #[test]
    fn full_scan_supports_l1_l2_lp_and_variation() {
        let ti = array![[0.0, 0.0, 1.0, 3.0]];
        for metric in [
            Metric::Lp { p: 1.0 },
            Metric::Lp { p: 2.0 },
            Metric::Lp { p: 3.0 },
            Metric::Variation { p: 1.5 },
        ] {
            let vars = [Var {
                metric,
                range: 3.0,
                ..Var::new(0, &[1.0, 3.0], &[0, 1], &[0.5, 0.5])
            }];
            assert_eq!(scan(&ti, 3, &vars, (0, 3, 0.0), None), Some(2));
        }
    }

    #[test]
    fn full_scan_masked_event_renormalizes_common_support() {
        let ti = array![[1.0, f64::NAN, 0.0]];
        let vars = [Var {
            metric: Metric::Lp { p: 1.0 },
            masked: true,
            range: 2.0,
            ..Var::new(0, &[1.0, 2.0], &[0, 1], &[0.25, 0.75])
        }];
        assert_eq!(scan(&ti, 2, &vars, (0, 2, 0.0), None), Some(0));
    }

    #[test]
    fn sequential_steps_match_located_positions() {
        for (lo, shape, strides) in [
            (vec![2_i64], vec![7_usize], vec![1_i64]),
            (vec![1, 2], vec![3, 4], vec![9, 1]),
            (vec![0, 3, 1], vec![2, 3, 1], vec![40, 5, 1]),
        ] {
            let window = ScanWindow::new(&lo, &shape, &strides).unwrap();
            let size = window.size();
            for start in 0..size {
                let stepped: Vec<_> = window.sequential(start).take(2 * size).collect();
                let located: Vec<_> = (0..2 * size)
                    .map(|k| window.flat_base((start + k) % size))
                    .collect();
                assert_eq!(stepped, located);
            }
        }
    }

    #[test]
    fn random_order_is_pinned() {
        // Changing the draws changes every random-scan simulation: update
        // these values only on purpose.
        assert_eq!(
            random_scan_positions(10, 0, 10),
            [1, 5, 6, 0, 7, 8, 4, 9, 3, 2]
        );
        assert_eq!(
            random_scan_positions(1_000_000, 42, 8),
            [784633, 231250, 285462, 4389, 654668, 241420, 405622, 296118]
        );
    }

    #[test]
    fn random_order_draws_only_visited_positions() {
        let mut swapped = ScanScratch::default();
        assert_eq!(random_positions(1000, 7, &mut swapped).take(3).count(), 3);
        assert!(swapped.len() <= 3);
    }
}
