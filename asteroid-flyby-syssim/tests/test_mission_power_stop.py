"""Graph terminal routing and same-tick science suppression; no research case tuning."""

from dataclasses import replace

import numpy as np

from asteroid_flyby_syssim.flyby_sim import FlybyRunConfig, build_flyby_system, mission_power_lost
from asteroid_flyby_syssim.nodes.mission.mission_phase import MISSION_PHASE_IDS
from asteroid_flyby_syssim.nodes.imaging.measurement import ImageTruth
from asteroid_flyby_syssim.nodes.mission.science import NodeOpticalScience
from test_mitsuba_camera import sphere


def test_lost_essential_bus_suppresses_even_an_accepted_science_slot():
    science = NodeOpticalScience()
    science.initialize()
    science.i.phase_id.write(MISSION_PHASE_IDS['encounter_science'], 0.)
    science.i.payload_enabled.write(True, 0.)
    science.i.safe_requested.write(False, 0.)
    science.i.essential_power_lost.write(False, 0.)
    science.update(0.)
    truth = ImageTruth(2., 1., 0., 100., (0., 0.), np.ones((2, 2), bool),
                       motion_contrast_retention=1.)
    science.i.truth.write(truth, 2.)
    science.update(2.)
    assert science.o.effective_science_s.read().value == 2.
    science.i.truth.write(replace(truth, time_s=4.), 4.)
    science.i.essential_power_lost.write(True, 4.)
    science.update(4.)
    assert science.o.effective_science_s.read().value == 0.
    assert not science.o.payload_enabled.read().value
    assert science.pending_opportunity == 0.


def test_graph_stops_after_failing_tick_and_records_terminal_in_physical_telemetry(monkeypatch):
    mesh = sphere()
    monkeypatch.setattr('asteroid_flyby_syssim.nodes.imaging.assets.load_shape',
                        lambda *args, **kwargs: mesh.asset)
    cfg = FlybyRunConfig()
    cfg.optical.starfield = False
    # Boundary test only: no sunlight, no initial energy; production unchanged.
    cfg.safe_mode.survival_resources.initial_state_of_charge = 0.
    cfg.safe_mode.survival_resources.solar_array_power_1au_w = 0.
    system, _ = build_flyby_system(cfg)
    recorder = system.get_node('recorder')
    recorder.finalize = lambda **kwargs: None
    system.simulate(10., dt=.5, show_progress=False, stop_when=mission_power_lost)
    resource = system.get_node('survival_resources')
    assert mission_power_lost(system)
    assert resource.o.essential_power_loss_time_s.read().value == .5
    assert recorder._rows[-1]['t'] == .5
    assert recorder._rows[-1]['essential_power_lost']
    assert recorder._rows[-1]['effective_science_s'] == 0.
    assert recorder._rows[-1]['unserved_essential_energy_wh'] > 0.
    assert system.get_node('science_return').i.essential_power_lost.source is resource.o.essential_power_lost
