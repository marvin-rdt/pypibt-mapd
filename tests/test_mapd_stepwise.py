"""Tests for the step-wise MAPD extension (setup / step_once / update_blocked)."""

import os
import tempfile

import pytest

from pypibt import MAPD
from pypibt.mapd_utils import Task


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _flat(coord: tuple[int, int], width: int = 5) -> int:
    """Convert a (y, x) grid coordinate to a flat (row-major) node ID."""
    return coord[0] * width + coord[1]


def _make_5x5_mapd(num_agents: int = 3, seed: int = 0) -> tuple[MAPD, str, str]:
    """Create a MAPD instance on a 5×5 all-free grid.

    Returns:
        (mapd_instance, map_path, config_path) — callers must delete the
        temporary files when finished.
    """
    map_content = (
        "type octile\n"
        "height 5\n"
        "width 5\n"
        "map\n"
        ".....\n"
        ".....\n"
        ".....\n"
        ".....\n"
        ".....\n"
    )
    config_content = "task_frequency=1.0\ntask_num=10\n"

    map_fd, map_path = tempfile.mkstemp(suffix=".map")
    cfg_fd, cfg_path = tempfile.mkstemp(suffix=".txt")
    try:
        with os.fdopen(map_fd, "w") as f:
            f.write(map_content)
        with os.fdopen(cfg_fd, "w") as f:
            f.write(config_content)
    except Exception:
        os.unlink(map_path)
        os.unlink(cfg_path)
        raise

    mapd = MAPD(cfg_path, map_file=map_path, num_agents=num_agents, seed=seed)
    return mapd, map_path, cfg_path


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_stepwise_blocked_nodes():
    """Step-wise blocking test.

    1. Creates a 5×5 grid MAPD instance.
    2. Calls setup() with 3 agents and 3 pre-built tasks.
    3. Calls update_blocked({7}) then step_once() ten times.
    4. Asserts no agent ever occupies node 7 (flat index 7 = grid cell (1, 2)).
    5. Calls update_blocked(set()) and verifies node 7 becomes reachable
       again by placing a single agent optimally adjacent to it and confirming
       it steps into the cell on the next planning iteration.
    """
    mapd, map_path, cfg_path = _make_5x5_mapd(num_agents=3, seed=0)

    try:
        # --- Step 2: setup() ---
        # Three agents at corners / edges of the 5×5 grid.
        agents = [(0, 0), (0, 4), (4, 0)]

        # Three tasks whose paths pass through or near node 7 = (1, 2).
        tasks = [
            Task(
                id=0,
                loc_pickup=(1, 0),
                loc_delivery=(1, 4),
                loc_current=(1, 0),
                timestep_appear=1,
                timestep_finished=None,
                assigned=False,
            ),
            Task(
                id=1,
                loc_pickup=(0, 2),
                loc_delivery=(4, 2),
                loc_current=(0, 2),
                timestep_appear=1,
                timestep_finished=None,
                assigned=False,
            ),
            Task(
                id=2,
                loc_pickup=(4, 3),
                loc_delivery=(0, 3),
                loc_current=(4, 3),
                timestep_appear=1,
                timestep_finished=None,
                assigned=False,
            ),
        ]

        mapd.setup(agents, tasks)

        # --- Steps 3 & 4: block node 7, run 10 steps, assert no visit ---
        mapd.update_blocked({7})

        for step in range(10):
            mapd.step_once()
            current_positions = mapd.solution[-1]
            occupied_flat = {_flat(pos) for pos in current_positions}
            assert 7 not in occupied_flat, (
                f"Agent occupied blocked node 7 at step {step + 1} "
                f"(positions: {current_positions})"
            )

        # --- Step 5a: clear the block ---
        mapd.update_blocked(set())
        assert mapd._blocked_nodes == set(), (
            "_blocked_nodes should be empty after update_blocked(set())"
        )

        # --- Step 5b: verify node 7 is reachable in subsequent steps ---
        # Use a fresh single-agent setup where the optimal path from the
        # starting position to the delivery goal passes directly through
        # node 7 = (1, 2).
        #
        # Agent starts at (1, 1); task delivery is at (1, 3).
        # Distances from (1,1)'s neighbours to (1,3) on a 5×5 all-free grid
        # (BFS == Manhattan for uniform grids):
        #   (1, 2)  → 1   ← minimum; agent should step here
        #   (1, 1)  → 2   (stay)
        #   (0, 1)  → 3
        #   (2, 1)  → 3
        #   (1, 0)  → 3
        # With no blocking, the planner picks (1, 2) = node 7.
        mapd_single, _, _ = _make_5x5_mapd(num_agents=1, seed=0)
        try:
            task_through_7 = Task(
                id=0,
                loc_pickup=(1, 1),
                loc_delivery=(1, 3),
                loc_current=(1, 1),
                timestep_appear=1,
                timestep_finished=None,
                assigned=False,
            )
            mapd_single.setup([(1, 1)], [task_through_7])
            # No blocking — node 7 must be reachable.
            mapd_single.step_once()
            agent_pos = mapd_single.solution[-1][0]
            assert agent_pos == (1, 2), (
                f"Expected agent at node 7 = (1, 2) when unblocked, "
                f"but got {agent_pos} (flat index {_flat(agent_pos)})"
            )
        finally:
            # map_path / cfg_path are shared; only unlink once in outer finally.
            pass

    finally:
        os.unlink(map_path)
        os.unlink(cfg_path)


def test_setup_raises_if_step_once_called_without_setup():
    """step_once() must raise RuntimeError when setup() has not been called."""
    mapd, map_path, cfg_path = _make_5x5_mapd(num_agents=2, seed=0)
    try:
        with pytest.raises(RuntimeError, match="setup"):
            mapd.step_once()
    finally:
        os.unlink(map_path)
        os.unlink(cfg_path)


def test_setup_and_step_once_completes_tasks():
    """setup() + step_once() loop completes all injected tasks."""
    mapd, map_path, cfg_path = _make_5x5_mapd(num_agents=2, seed=0)
    try:
        tasks = [
            Task(
                id=0,
                loc_pickup=(0, 0),
                loc_delivery=(4, 4),
                loc_current=(0, 0),
                timestep_appear=1,
                timestep_finished=None,
                assigned=False,
            ),
            Task(
                id=1,
                loc_pickup=(4, 0),
                loc_delivery=(0, 4),
                loc_current=(4, 0),
                timestep_appear=1,
                timestep_finished=None,
                assigned=False,
            ),
        ]

        mapd.setup([(0, 0), (4, 0)], tasks)
        mapd.update_blocked(set())

        still_working = True
        for _ in range(200):
            still_working = mapd.step_once()
            if not still_working:
                break

        assert not still_working, "All tasks should be completed within 200 steps"
        assert len(mapd.completed_tasks) == 2
    finally:
        os.unlink(map_path)
        os.unlink(cfg_path)


def test_existing_run_unaffected():
    """The batch run() method still works correctly after the new additions."""
    mapd, map_path, cfg_path = _make_5x5_mapd(num_agents=2, seed=42)
    try:
        solution = mapd.run(max_timestep=100)
        assert len(solution) > 0
        assert solution[0] == mapd.starts
    finally:
        os.unlink(map_path)
        os.unlink(cfg_path)
