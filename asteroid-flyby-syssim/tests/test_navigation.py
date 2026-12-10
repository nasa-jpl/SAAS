import numpy as np

from asteroid_flyby_syssim.flyby_sim import FlybyRunConfig, build_flyby_system
from asteroid_flyby_syssim.nodes.attitude.navigation import AttitudeEstimatorConfig, NodeAttitudeEstimator, NodeStarTracker, StarTrackerConfig
from asteroid_flyby_syssim.nodes.attitude.dynamics import NodeAttitudeDynamics
from asteroid_flyby_syssim.nodes.common import to_numpy


def test_star_tracker_zero_noise_matches_truth_quaternion():
    node = NodeStarTracker(
        config=StarTrackerConfig(attitude_noise_std_rad=0.0, walk_bounds_rad=(0.0, 0.0, 0.0)),
        name="star_tracker",
    )
    q_true = np.array([0.92387953, 0.0, 0.0, 0.38268343], dtype=float)
    node.initialize()
    node.i.q.write(q_true, 0.0)
    node.update(0.0)

    assert np.allclose(node.o.q.read().value, q_true / np.linalg.norm(q_true))
    assert node.o.valid.read().value is True
    assert node.o.time_tag_s.read().value == 0.0


def test_star_tracker_noisy_output_is_normalized_and_seeded():
    config = StarTrackerConfig(attitude_noise_std_rad=1e-4, walk_bounds_rad=(1e-3, 1e-3, 1e-3), rng_seed=12)
    q_true = np.array([1.0, 0.0, 0.0, 0.0], dtype=float)
    nodes = [NodeStarTracker(config=config, name=f"star_tracker_{idx}") for idx in range(2)]
    outputs = []
    for node in nodes:
        node.initialize()
        node.i.q.write(q_true, 5.0)
        node.update(5.0)
        outputs.append(node.o.q.read().value)

    assert np.isclose(np.linalg.norm(outputs[0]), 1.0)
    assert np.allclose(outputs[0], outputs[1])


def test_attitude_estimator_holds_finite_outputs_through_gyro_dropout():
    node = NodeAttitudeEstimator(config=AttitudeEstimatorConfig(), name="attitude_estimator")
    node.initialize()
    node.i.gyro_measurement.write(np.array([np.nan, np.nan, np.nan]), 0.5)
    node.i.star_tracker_q.write(np.array([1.0, 0.0, 0.0, 0.0]), 0.5)
    node.i.star_tracker_valid.write(False, 0.5)
    node.i.star_tracker_time_tag_s.write(0.5, 0.5)
    node.update(0.5)

    assert np.all(np.isfinite(to_numpy(node.o.q.read().value)))
    assert np.all(np.isfinite(to_numpy(node.o.w.read().value)))
    assert node.o.gyro_valid.read().value is False


def test_attitude_dynamics_publishes_configured_initial_state():
    q_initial = np.array([0.5, 0.5, 0.5, 0.5])
    node = NodeAttitudeDynamics(
        inertia_kgm2=(70.0, 60.0, 45.0),
        x0=np.concatenate((q_initial, np.zeros(3))),
        name="attitude",
    )

    node.initialize()

    assert np.allclose(to_numpy(node.o.q.read().value), q_initial)
    assert np.allclose(to_numpy(node.o.w.read().value), 0.0)


def test_attitude_estimator_aligns_to_first_valid_star_measurement():
    node = NodeAttitudeEstimator(config=AttitudeEstimatorConfig(), name="attitude_estimator")
    q_star = np.array([0.5, 0.5, 0.5, 0.5])
    node.initialize()
    node.i.gyro_measurement.write(np.zeros(3), 5.0)
    node.i.star_tracker_q.write(q_star, 5.0)
    node.i.star_tracker_valid.write(True, 5.0)
    node.i.star_tracker_time_tag_s.write(5.0, 5.0)

    node.update(5.0)

    assert np.allclose(to_numpy(node.o.q.read().value), q_star)
    assert node.o.star_update_used.read().value is True


def test_attitude_estimator_bias_moves_against_repeated_star_residuals():
    node = NodeAttitudeEstimator(
        config=AttitudeEstimatorConfig(star_correction_gain=0.5, gyro_bias_gain=0.1),
        name="attitude_estimator",
    )
    node.initialize()
    for time_s in (1.0, 2.0):
        node.i.gyro_measurement.write(np.array([0.0, 0.0, 0.1]), time_s)
        node.i.star_tracker_q.write(np.array([1.0, 0.0, 0.0, 0.0]), time_s)
        node.i.star_tracker_valid.write(True, time_s)
        node.i.star_tracker_time_tag_s.write(time_s, time_s)
        node.update(time_s)

    assert node.o.gyro_bias.read().value[2] > 0.0
    assert node.o.star_update_used.read().value is True


def test_flyby_graph_uses_estimator_for_attitude_control():
    cfg = FlybyRunConfig()
    system, _ = build_flyby_system(cfg)
    controller = system.get_node("controller")

    assert controller.i.q.source.node.name == "attitude_estimator"
    assert controller.i.w.source.node.name == "attitude_estimator"
