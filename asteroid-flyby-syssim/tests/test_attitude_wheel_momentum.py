"""Use the actual scheduler to check wheel/bus inertial momentum conservation."""

from dataclasses import replace

import numpy as np
from asteroid_flyby_syssim.nodes.rwa.reaction_wheel import ReactionWheelConfig
from asteroid_flyby_syssim.flyby_sim import FlybyRunConfig, build_flyby_system
from asteroid_flyby_syssim.nodes.attitude.dynamics import NodeAttitudeDynamics
from asteroid_flyby_syssim.nodes.common import TETRAHEDRAL_WHEEL_AXES, to_numpy
from asteroid_flyby_syssim.nodes.rwa.reaction_wheel import (
    NodeReactionWheel,
    NodeWheelAggregator,
)
from scipy.spatial.transform import Rotation
from syssim.core import NodeSystem


def momentum_audit(dt, stale_order=False):
    config = ReactionWheelConfig()
    axes = np.asarray(TETRAHEDRAL_WHEEL_AXES)
    inertia = np.array([70.0, 60.0, 45.0])
    rate0 = np.array([0.001, -0.002, 0.001])
    wheels = [
        NodeReactionWheel(i, config, axes[i], name=f"wheel_{i}") for i in range(4)
    ]
    aggregator = NodeWheelAggregator(name="aggregator")
    attitude = NodeAttitudeDynamics(
        tuple(inertia), np.r_[[1.0, 0.0, 0.0, 0.0], rate0], name="attitude"
    )
    system = NodeSystem()
    for node in [*wheels, aggregator, attitude]:
        system.add_node(node)
    for i, wheel in enumerate(wheels):
        wheel.o.h_rw >> getattr(aggregator.i, f"h_rw_{i}")
        wheel.o.tau_rw >> getattr(aggregator.i, f"tau_rw_{i}")
    aggregator.o.h_rw_total >> attitude.i.h_rw_body
    aggregator.o.tau_rw_total >> attitude.i.tau_body
    if stale_order:
        attitude.depends = list  # Positive control for the previous scheduling defect.
    system.initialize(dt)
    errors, impulses, previous_h = [], [], np.zeros(3)
    for step in range(1, round(60.0 / dt) + 1):
        t = step * dt
        command = np.array([0.12, -0.08, 0.03, -0.05]) if 5 < t <= 25 else np.zeros(4)
        for wheel in wheels:
            wheel.i.tau_cmd.write(command, t - dt)
            wheel.i.enabled_wheels.write(np.full(4, t <= 25), t - dt)
        system.step(dt)
        q, rate = to_numpy(attitude.state[:4]), to_numpy(attitude.state[4:])
        h, tau = (
            to_numpy(aggregator.o.h_rw_total.read().value),
            to_numpy(aggregator.o.tau_rw_total.read().value),
        )
        rotation = Rotation.from_quat(q[[1, 2, 3, 0]]).as_matrix()
        errors.append(np.linalg.norm(rotation @ (inertia * rate + h) - inertia * rate0))
        impulses.append(np.linalg.norm(tau * dt + h - previous_h))
        previous_h = h
    return {
        "dt": dt,
        "stale_order": stale_order,
        "max_inertial_momentum_error_nms": float(max(errors)),
        "final_inertial_momentum_error_nms": float(errors[-1]),
        "max_local_impulse_error_nms": float(max(impulses)),
        "execution_order": [n.name for n in system.compile()],
    }


def test_actual_wheel_bus_schedule_conserves_inertial_momentum_and_converges():
    current = momentum_audit(0.5)
    refined = momentum_audit(0.1)
    stale = momentum_audit(0.5, stale_order=True)
    assert current["execution_order"].index("aggregator") < current[
        "execution_order"
    ].index("attitude")
    assert current["max_local_impulse_error_nms"] < 1e-12
    assert current["max_inertial_momentum_error_nms"] < 0.004
    assert (
        refined["max_inertial_momentum_error_nms"]
        < 0.25 * current["max_inertial_momentum_error_nms"]
    )
    assert stale["max_inertial_momentum_error_nms"] > 0.08


def test_full_flyby_graph_consumes_current_wheel_outputs_without_a_cycle(tmp_path):
    config = FlybyRunConfig()
    config.output.output_dir = str(tmp_path)
    system, _ = build_flyby_system(config)
    order = [node.name for node in system.compile()]
    assert (
        max(order.index(f"wheel_{i}") for i in range(4))
        < order.index("aggregator")
        < order.index("attitude")
    )
    assert order.index("attitude") < order.index("recorder")
