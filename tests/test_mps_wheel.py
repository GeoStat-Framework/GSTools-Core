"""Smoke test for the Direct Sampling functions of an installed wheel."""

import subprocess
import sys

import numpy as np
import pytest

import gstools_core as core


def engine_inputs(fields, mask=None):
    """A one-dimensional, single-variable categorical simulation."""
    size = fields.shape[1]
    cells = np.arange(size) if mask is None else np.flatnonzero(mask)
    return dict(
        training=dict(
            rows=np.array([[0.0, 1.0, 0.0, 1.0]]),
            shape=np.array([4], dtype=np.int64),
            ranges=np.ones(1),
            zones=None,
        ),
        grid=dict(
            shape=np.array([size], dtype=np.int64),
            fields=fields,
            conditioned=np.zeros((1, size), dtype=np.uint8),
            active_mask=mask,
        ),
        path=dict(
            coords=cells.reshape(-1, 1).astype(np.int64),
            u_start=np.zeros(cells.size),
            u_fallback=np.full((cells.size, 1), 0.1),
            domain=np.zeros(cells.size, dtype=np.int64),
            lag_matrices=None,
        ),
        offsets=np.array([[-1], [1]], dtype=np.int64),
        variables=dict(
            configs=[
                dict(
                    n_neighbors=2,
                    max_radius=None,
                    weight=1.0,
                    metric=dict(kind="categorical"),
                    distance_power=0.0,
                    cond_weight=1.0,
                )
            ],
            penalty=np.empty(0),
        ),
        search=dict(
            threshold=0.0,
            scan_fraction=1.0,
            random_scan=False,
            partial_boundary=False,
            num_threads=1,
        ),
    )


def test_api_version():
    assert core.mps_api_version() == 8


def test_simulate_and_cleanup():
    field, *diagnostics = core.mps_simulate(**engine_inputs(np.full((1, 3), np.nan)))
    np.testing.assert_array_equal(field, [[0.0, 1.0, 0.0]])
    assert diagnostics == [0, 3, 1, 1, 0]

    cleaned, *diagnostics = core.mps_cleanup_pass(**engine_inputs(field))
    np.testing.assert_array_equal(cleaned, field)
    assert diagnostics == [0, 0, 1]


def test_inactive_cells_stay_missing():
    mask = np.array([1, 0, 1], dtype=np.uint8)
    field = core.mps_simulate(**engine_inputs(np.full((1, 3), np.nan), mask))[0]
    assert np.isnan(field[0, 1]) and not np.isnan(field[0, [0, 2]]).any()


def test_block_distance():
    event = dict(
        values=np.array([1.0, 0.0]),
        lags=np.array([0, 1], dtype=np.int64),
        weights=np.array([0.5, 0.5]),
    )
    ti = np.array([1.0, 0.0, 0.0])
    bases = np.array([0, 1], dtype=np.int64)
    distance = core.mps_dist_block(event, ti, bases, {"kind": "categorical"})
    np.testing.assert_array_equal(distance, [0.0, 0.5])


def test_invalid_input_raises_instead_of_aborting():
    # With panic = "abort" a Rust panic would kill the interpreter, so the
    # call runs in a child process.
    code = (
        "import numpy as np, gstools_core as core\n"
        "try:\n"
        "    core.mps_dist_block(dict(values=np.ones(1), lags=np.array([5], dtype=np.int64),\n"
        "        weights=np.ones(1)), np.ones(3), np.array([0], dtype=np.int64), {'kind': 'categorical'})\n"
        "except ValueError:\n"
        "    raise SystemExit(0)\n"
        "raise SystemExit(1)\n"
    )
    result = subprocess.run([sys.executable, "-c", code], timeout=60)
    assert result.returncode == 0


@pytest.mark.parametrize("threads", [1, 2])
def test_simulation_is_thread_independent(threads):
    inputs = engine_inputs(np.full((1, 3), np.nan))
    inputs["search"]["num_threads"] = threads
    np.testing.assert_array_equal(core.mps_simulate(**inputs)[0], [[0.0, 1.0, 0.0]])
