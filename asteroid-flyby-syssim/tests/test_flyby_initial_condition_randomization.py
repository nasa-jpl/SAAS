import json

from asteroid_flyby_syssim.flyby_sim import FlybyRunConfig, _effective_flyby_config, build_flyby_system, run_flyby


def test_flyby_randomization_disabled_preserves_exact_values():
    cfg = FlybyRunConfig()
    cfg.flyby.randomize_initial_conditions = False
    cfg.flyby.periapsis_radius_m = 900000.0
    cfg.flyby.external_angle_deg = 130.0
    cfg.flyby.true_anomaly0_deg = -80.0

    flyby = _effective_flyby_config(cfg.flyby)

    assert flyby is cfg.flyby
    assert flyby.periapsis_radius_m == 900000.0
    assert flyby.external_angle_deg == 130.0
    assert flyby.true_anomaly0_deg == -80.0


def test_flyby_randomization_uses_seed_and_bounds():
    cfg_a = FlybyRunConfig()
    cfg_b = FlybyRunConfig()
    cfg_a.flyby.randomize_initial_conditions = True
    cfg_b.flyby.randomize_initial_conditions = True
    cfg_a.flyby.random_seed = 42
    cfg_b.flyby.random_seed = 42

    flyby_a = _effective_flyby_config(cfg_a.flyby)
    flyby_b = _effective_flyby_config(cfg_b.flyby)

    assert flyby_a == flyby_b
    assert 0.8 * cfg_a.flyby.periapsis_radius_m <= flyby_a.periapsis_radius_m <= 1.2 * cfg_a.flyby.periapsis_radius_m
    assert 95.0 <= flyby_a.external_angle_deg <= 175.0
    assert -170.0 <= flyby_a.true_anomaly0_deg <= 170.0
    assert -180.0 <= flyby_a.inbound_ra_deg <= 180.0
    assert -85.0 <= flyby_a.inbound_dec_deg <= 85.0
    assert -180.0 <= flyby_a.bplane_angle_deg <= 180.0
    assert flyby_a != cfg_a.flyby


def test_build_flyby_system_randomized_seed_changes_initial_state(tmp_path):
    base = FlybyRunConfig()
    base.output.output_dir = str(tmp_path)
    base.flyby.randomize_initial_conditions = True
    base.flyby.random_seed = 42

    exact = FlybyRunConfig()
    exact.output.output_dir = str(tmp_path)
    exact.flyby.randomize_initial_conditions = False

    randomized, _ = build_flyby_system(base)
    nominal, _ = build_flyby_system(exact)

    assert not (randomized.get_node("translational").initial_state == nominal.get_node("translational").initial_state).all()


def test_run_flyby_metrics_record_sampled_flyby_config(tmp_path):
    cfg = FlybyRunConfig()
    cfg.sim.duration_s = 1.0
    cfg.sim.dt_s = 0.5
    cfg.output.output_dir = str(tmp_path)
    cfg.output.run_name = "randomized"
    cfg.output.trajectory_fps = 1.0
    cfg.flyby.random_seed = 7
    cfg.flyby.randomize_initial_conditions = True

    artifacts = run_flyby(cfg)

    metrics = json.loads((artifacts.output_dir / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["flyby"]["randomize_initial_conditions"] is False
    assert metrics["flyby"]["periapsis_radius_m"] != cfg.flyby.periapsis_radius_m
