"""Tests for the step-wise GraphMAPD extension (setup / step_once / update_blocked)."""
import os

import pytest

from pypibt import GraphMAPD
from pypibt.graph_mapd import GraphTask

# ---------------------------------------------------------------------------
# Shared assets
# ---------------------------------------------------------------------------

_ASSETS = os.path.join(os.path.dirname(__file__), "..", "assets", "graph-mapd")
LIF_FILE = os.path.join(_ASSETS, "lif_example.json")
TRANSPORT_FILE = os.path.join(_ASSETS, "transport_example.json")


def _make_solver(
    num_agents: int = 2,
    task_num: int = 10,
    seed: int = 0,
    task_mode: str = "global",
) -> GraphMAPD:
    return GraphMAPD(
        LIF_FILE, TRANSPORT_FILE,
        num_agents=num_agents, task_num=task_num, seed=seed, task_mode=task_mode,
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_graphmapd_stepwise_blocked_nodes():
    """Step-wise blocking test for GraphMAPD.

    1. Creates a GraphMAPD instance on the LIF example graph.
    2. Calls setup() with 2 agents and 3 pre-built tasks.
    3. Calls update_blocked({6}) then step_once() ten times.
       Node 6 (N7) is a well-connected transit node adjacent to station S1 (node 0).
    4. Asserts no agent ever occupies node 6.
    5. Calls update_blocked(set()) and verifies node 6 becomes reachable
       again in subsequent steps by placing a single agent adjacent to it
       with a task whose delivery is node 6.
    """
    BLOCKED = 6  # NodeIdx for N7, a transit node adjacent to station S1 (node 0)

    gm = _make_solver(num_agents=2, task_num=6, seed=0, task_mode="global")

    # --- Step 2: setup() with injected tasks ---
    # Tasks are routed between station nodes (indices 0–5) so agents will
    # naturally navigate through the transit nodes including node 6.
    tasks = [
        GraphTask(
            id=0, node_pickup=0, node_delivery=2,
            station_from="S1", station_to="S3",
            timestep_appear=1, timestep_finished=None, assigned=False,
        ),
        GraphTask(
            id=1, node_pickup=3, node_delivery=0,
            station_from="S4", station_to="S1",
            timestep_appear=1, timestep_finished=None, assigned=False,
        ),
        GraphTask(
            id=2, node_pickup=1, node_delivery=4,
            station_from="S2", station_to="S5",
            timestep_appear=1, timestep_finished=None, assigned=False,
        ),
    ]
    agents = list(gm.starts)
    gm.setup(agents, tasks)

    # --- Steps 3 & 4: block node 6, run 10 steps, assert no visit ---
    gm.update_blocked({BLOCKED})

    for step in range(10):
        gm.step_once()
        positions = gm.solution[-1]
        assert BLOCKED not in positions, (
            f"Agent occupied blocked node {BLOCKED} at step {step + 1} "
            f"(positions: {positions})"
        )

    # --- Step 5a: clear the block ---
    gm.update_blocked(set())
    assert gm._blocked_nodes == set(), (
        "_blocked_nodes should be empty after update_blocked(set())"
    )

    # --- Step 5b: verify node 6 is reachable when not blocked ---
    # Use a fresh single-agent solver.  Agent starts at node 0 (station S1),
    # whose first outgoing neighbour is node 6, and is given a task with
    # delivery at node 6.  With no blocking the agent should step to node 6
    # on the very first planning call.
    gm_single = _make_solver(num_agents=1, task_num=1, seed=0, task_mode="global")
    task_to_6 = GraphTask(
        id=0, node_pickup=0, node_delivery=BLOCKED,
        station_from="S1", station_to="S1",
        timestep_appear=1, timestep_finished=None, assigned=False,
    )
    gm_single.setup([0], [task_to_6])
    # No blocking — the planner must be allowed to step to node 6.
    gm_single.update_blocked(set())
    # Run up to 30 steps; agent must visit node 6 at some point.
    visited_node_6 = False
    for _ in range(30):
        gm_single.step_once()
        if BLOCKED in gm_single.solution[-1]:
            visited_node_6 = True
            break
    assert visited_node_6, (
        f"Expected agent to visit node {BLOCKED} when unblocked, "
        f"but it never appeared in {30} steps. "
        f"Final positions: {gm_single.solution[-1]}"
    )


def test_graphmapd_step_once_raises_without_setup():
    """step_once() must raise RuntimeError when setup() has not been called."""
    gm = _make_solver(num_agents=2, task_num=4, seed=0)
    with pytest.raises(RuntimeError, match="setup"):
        gm.step_once()


def test_graphmapd_setup_and_step_once_completes_tasks():
    """setup() + step_once() loop completes all injected tasks."""
    gm = _make_solver(num_agents=2, task_num=4, seed=0, task_mode="global")
    tasks = [
        GraphTask(
            id=0, node_pickup=0, node_delivery=2,
            station_from="S1", station_to="S3",
            timestep_appear=1, timestep_finished=None, assigned=False,
        ),
        GraphTask(
            id=1, node_pickup=3, node_delivery=5,
            station_from="S4", station_to="S6",
            timestep_appear=1, timestep_finished=None, assigned=False,
        ),
    ]
    gm.setup(list(gm.starts), tasks)
    gm.update_blocked(set())

    still_working = True
    for _ in range(300):
        still_working = gm.step_once()
        if not still_working:
            break

    assert not still_working, "All tasks should be completed within 300 steps"
    assert len(gm.completed_tasks) == 2


def test_graphmapd_setup_empty_tasks_uses_original_schedule():
    """setup() with empty tasks re-creates the normal task schedule."""
    gm = _make_solver(num_agents=2, task_num=6, seed=0, task_mode="global")
    starts = list(gm.starts)
    gm.setup(starts, [])
    # Instance should have the same task_num as constructed.
    assert gm.instance.task_num == 6
    # Global queue should be populated (task_mode="global").
    assert len(gm.instance.global_task_queue) == 6


def test_graphmapd_existing_run_unaffected():
    """The batch run() method still works correctly after the new additions."""
    gm = _make_solver(num_agents=2, task_num=10, seed=42, task_mode="per_agent")
    solution = gm.run(max_timestep=200)
    assert len(solution) > 0
    assert solution[0] == gm.starts
    assert "tasks_completed" in gm.stats
