"""Smoke test for the Direct Sampling functions of an installed wheel."""

import os
import subprocess
import sys
from pathlib import Path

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
    assert core.mps_api_version() == 1


def test_simulate_and_cleanup_update_fields_in_place():
    field = np.full((1, 3), np.nan)
    diagnostics = core.mps_simulate(**engine_inputs(field))
    np.testing.assert_array_equal(field, [[0.0, 1.0, 0.0]])
    assert diagnostics == (0, 3, 1, 1, 0)

    simulated = field.copy()
    diagnostics = core.mps_cleanup_pass(**engine_inputs(field))
    np.testing.assert_array_equal(field, simulated)
    assert diagnostics == (0, 0, 1)


def test_inactive_cells_stay_missing():
    mask = np.array([1, 0, 1], dtype=np.uint8)
    field = np.full((1, 3), np.nan)
    core.mps_simulate(**engine_inputs(field, mask))
    assert np.isnan(field[0, 1]) and not np.isnan(field[0, [0, 2]]).any()


def test_invalid_input_leaves_fields_unchanged():
    field = np.full((1, 3), np.nan)
    inputs = engine_inputs(field)
    inputs["path"]["u_start"] = np.full(3, 1.5)
    with pytest.raises(ValueError, match="uniforms"):
        core.mps_simulate(**inputs)
    assert np.isnan(field).all()


def test_read_only_fields_are_rejected():
    field = np.full((1, 3), np.nan)
    field.flags.writeable = False
    with pytest.raises(ValueError):
        core.mps_simulate(**engine_inputs(field))


def test_invalid_input_raises_instead_of_aborting():
    # With panic = "abort" a Rust panic would kill the interpreter, so the
    # call runs in a child process.
    code = (
        "import numpy as np, gstools_core as core\n"
        "from test_mps_wheel import engine_inputs\n"
        "inputs = engine_inputs(np.full((1, 3), np.nan))\n"
        "inputs['path']['coords'][0, 0] = 5\n"
        "try:\n"
        "    core.mps_simulate(**inputs)\n"
        "except ValueError:\n"
        "    raise SystemExit(0)\n"
        "raise SystemExit(1)\n"
    )
    env = dict(os.environ, PYTHONPATH=str(Path(__file__).parent))
    result = subprocess.run([sys.executable, "-c", code], timeout=60, env=env)
    assert result.returncode == 0


@pytest.mark.parametrize("threads", [None, 0, 1, 2])
def test_simulation_is_thread_independent(threads):
    field = np.full((1, 3), np.nan)
    inputs = engine_inputs(field)
    inputs["search"]["num_threads"] = threads
    core.mps_simulate(**inputs)
    np.testing.assert_array_equal(field, [[0.0, 1.0, 0.0]])


def test_default_threads_use_the_rayon_pool():
    # The global Rayon pool is sized once per process, so use a child.
    code = (
        "import numpy as np, gstools_core as core\n"
        "from test_mps_wheel import engine_inputs\n"
        "size = 600\n"
        "inputs = engine_inputs(np.full((1, size), np.nan))\n"
        "inputs['search']['num_threads'] = None\n"
        "assert core.mps_simulate(**inputs)[3] == 2\n"
    )
    env = dict(os.environ, RAYON_NUM_THREADS="2", PYTHONPATH=str(Path(__file__).parent))
    subprocess.run([sys.executable, "-c", code], check=True, timeout=120, env=env)
