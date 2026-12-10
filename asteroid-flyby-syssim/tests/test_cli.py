"""Public/research entry points share the real optical scenario, without a run."""

from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import tyro

from asteroid_flyby_syssim import __main__ as cli
from asteroid_flyby_syssim import scenario


def test_default_cli_is_rotating_eros_with_nominal_sequence_and_no_visualization():
    cfg = cli.CliArgs().run
    assert cfg.asteroid.asteroid == 'Eros' and cfg.asteroid.gravity_lmax == 8
    assert cfg.sim.duration_s == 36000. and cfg.flyby.periapsis_radius_m == 4e6
    assert cfg.flyby.true_anomaly0_deg == -75.
    assert cfg.optical.shape_model_path == scenario.EROS_SHAPE_PATH
    assert cfg.optical.spin_period_s == pytest.approx(360*86400/1639.38864745)
    assert cfg.optical.width == 256 and cfg.optical.fov_deg == .8
    assert cfg.optical.exposure_s == .05 and cfg.optical.sample_period_s == 2.
    assert cfg.rwa.initial_speed_rad_s == (160.,)*4
    assert not cfg.output.render_video and not cfg.output.trajectory_animation
    assert asdict(cfg) == asdict(scenario.vision_config())


def test_factory_preserves_controls_seeds_and_independent_instances():
    first = scenario.vision_config(4000., -30., spin=False, seed=7)
    second = scenario.vision_config(4000., -30., spin=False, seed=7)
    assert asdict(first) == asdict(second)
    assert first.optical.spin_period_s == 0. and first.sim.duration_s == 4000.
    assert first.flyby.true_anomaly0_deg == -30.
    assert first.optical.rng_seed != scenario.vision_config(seed=8).optical.rng_seed
    second.optical.exposure_s = .025
    assert first.optical.exposure_s == .05
    np.testing.assert_allclose(first.safe_mode.sun_environment.sun_direction_i,
                               scenario.vision_config().safe_mode.sun_environment.sun_direction_i)


def test_cli_override_does_not_restore_the_old_default():
    args = tyro.cli(cli.CliArgs, args=['--run.sim.duration-s', '20',
                                     '--run.output.run-name', 'cli-unit-test',
                                     '--run.optical.spin-period-s', '0'])
    assert args.run.sim.duration_s == 20. and args.run.optical.spin_period_s == 0.
    assert args.run.output.run_name == 'cli-unit-test'
    assert args.run.asteroid.asteroid == 'Eros'


@pytest.mark.parametrize('missing', [None, '/definitely/not/a/local/eros_plate.tab'])
def test_missing_mesh_fails_actionably_without_fallback(missing):
    cfg = scenario.vision_config()
    cfg.optical.shape_model_path = missing
    with pytest.raises(FileNotFoundError, match='No shape fallback'):
        scenario.require_shape_asset(cfg)
    assert cfg.optical.shape_model_path == missing


def test_cli_checks_overridden_asset_before_running(monkeypatch, tmp_path, capsys):
    args = cli.CliArgs()
    args.run.optical.shape_model_path = str(tmp_path/'eros_plate.tab')
    monkeypatch.setattr(cli.tyro, 'cli', lambda kind: args)
    called = []

    def run(config, **kwargs):
        called.append((config, kwargs))
        return SimpleNamespace(output_dir=tmp_path, trajectory_animation=None,
            log_csv=tmp_path/'timeseries.csv', log_npz=tmp_path/'timeseries.npz', rendered_video=None)

    monkeypatch.setattr(cli, 'run_flyby', run)
    with pytest.raises(FileNotFoundError):
        cli.main()
    assert called == []
    # Existence check only; this unit test never constructs a mesh or mission.
    Path(args.run.optical.shape_model_path).touch()
    assert cli.main() == 0 and called[0][0] is args.run
    assert called[0][1]['fault_scenario'] == 'none'
    assert 'Rendered video: disabled' in capsys.readouterr().out
