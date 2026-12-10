"""Coherent EPS acquisition/delivery under independently refined plant clocks."""

from dataclasses import FrozenInstanceError, replace

import numpy as np
import pytest
from asteroid_flyby_syssim.nodes.resources.power_thermal import (
    EPSAcquisitionPacket,
    EPSTelemetryConfig,
    NodeEPSAcquisition,
    NodeEPSTelemetry,
)


def acquire(node, time=1.):
    fields = {'solar_power_true_w': 280., 'load_power_true_w': 100.,
              'state_of_charge_true': .8, 'sun_direction_body': np.array([0., 0., 1.]),
              'sun_sensor_signals': np.ones(8), 'sun_sensor_valid': True, 'load_shed': False}
    for key, value in fields.items():
        getattr(node.i, key).write(value, time)
    node.update(time)
    return node.o.packet.read().value


def test_acquisition_is_immutable_and_delivery_has_one_sample_latency():
    sampler = NodeEPSAcquisition()
    delivery = NodeEPSTelemetry()
    sampler.o.packet >> delivery.i.packet
    sampler.initialize()
    delivery.initialize()
    packet = acquire(sampler)
    assert packet.valid()
    with pytest.raises(FrozenInstanceError):
        packet.time_s = 2.
    # The copied tuple cannot change when a live input array changes afterwards.
    sampler.i.sun_sensor_signals.read().value[:] = 9.
    assert packet.sun_sensor_signals == (1.,)*8
    delivery.update(1.)
    assert not delivery.o.valid.read().value
    delivery.update(1.5)
    assert delivery.o.valid.read().value
    assert delivery.o.sample_time_s.read().value == 1.
    assert delivery.o.bus_voltage_measured_v.read().time == 1.5
    state = delivery._rng.bit_generator.state
    delivery.update(1.5)  # Replaying a packet cannot refresh validity or consume noise.
    assert not delivery.o.valid.read().value
    assert delivery._rng.bit_generator.state == state


@pytest.mark.parametrize('bad', ['missing', 'stale_power', 'future', 'nan', 'stale_css'])
def test_incoherent_acquisition_is_invalid_without_relabelling(bad):
    sampler = NodeEPSAcquisition()
    sampler.initialize()
    acquire(sampler)
    if bad == 'missing':
        sampler.i.load_power_true_w.write(None, 1.)
    elif bad == 'nan':
        sampler.i.load_power_true_w.write(float('nan'), 1.)
    elif bad == 'stale_css':
        sampler.i.sun_sensor_signals.write(np.ones(8), 0.)
    else:
        sampler.i.load_power_true_w.write(100., .75 if bad == 'stale_power' else 1.25)
    sampler.update(1.)
    assert sampler.o.packet.read().value is None


@pytest.mark.parametrize('packet_time,port_time,delivery_time', [(1., 1., 2.), (1., 0., 1.5), (2., 2., 1.5)])
def test_delayed_missing_or_mislabelled_packets_do_not_become_valid(packet_time, port_time, delivery_time):
    delivery = NodeEPSTelemetry()
    delivery.initialize()
    delivery.i.packet.write(EPSAcquisitionPacket(packet_time, 280., 100., .8,
        (0., 0., 1.), (1.,)*8, True, False), port_time)
    delivery.update(delivery_time)
    assert not delivery.o.valid.read().value


def test_default_noisy_stream_matches_original_sensor_arithmetic():
    cfg = replace(EPSTelemetryConfig(), voltage_quantization_v=0.,
        current_quantization_a=0., soc_quantization=0.)
    delivery = NodeEPSTelemetry(cfg)
    delivery.initialize()
    rng = np.random.default_rng(cfg.rng_seed)
    for epoch in (0., .5, 1.):
        delivery.i.packet.write(EPSAcquisitionPacket(epoch, 280., 100., .8,
            (0., 0., 1.), (1.,)*8, True, False), epoch)
        delivery.update(epoch+.5)
        expected = (28.+rng.normal(0., cfg.voltage_noise_std_v),
                    10.+rng.normal(0., cfg.current_noise_std_a),
                    -180./28.+rng.normal(0., cfg.current_noise_std_a),
                    .8+rng.normal(0., cfg.soc_noise_std))
        actual = tuple(getattr(delivery.o, name).read().value for name in
            ('bus_voltage_measured_v', 'solar_array_current_measured_a',
             'battery_current_measured_a', 'state_of_charge_estimate'))
        np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize('field,value', [('sample_period_s', 0.), ('bus_voltage_v', 0.),
                                       ('voltage_noise_std_v', np.nan), ('soc_noise_std', -1.)])
def test_invalid_delivery_calibration_is_rejected(field, value):
    cfg = replace(EPSTelemetryConfig(), **{field: value})
    with pytest.raises(ValueError, match='EPS|sample_period'):
        NodeEPSTelemetry(cfg).initialize()
