"""Common execution and numerical prediction for continuous recovery.

Bounded responses and verified resumption follow Barltrop, Levison & Kan (2006),
https://ntrs.nasa.gov/citations/20100021298, and Ferguson et al. (2018),
https://ai.jpl.nasa.gov/public/documents/papers/schaffer-isairas2018-clipper.pdf.
DS1's limited Borrelly search motivates the finite window, not our chosen constants:
https://www.jpl.nasa.gov/nmp/ds1/arch/mrlog70.html.
"""
from dataclasses import dataclass
import numpy as np
import torch
from syssim.core import NodeDifferential, InputPort, OutputPort, input_port, output_port
from ...nodes.imaging.tracking import TrackingState
from ...nodes.imaging.tracking import reference
from .logic import WORLDS, SEARCH_OFFSETS, advance_tracker, symbolic_histories, conditional_weights, explain
from .optimizer import Prediction


@dataclass
class ExecutiveInputs:
    """Previous-tick navigation acceptance, without rendering truth."""
    estimate: InputPort[TrackingState] = input_port(TrackingState)


@dataclass
class ExecutiveOutputs:
    """Continuous placement, shutter and timed acquisition commands."""
    placement: OutputPort[np.ndarray] = output_port(np.ndarray)
    acquire: OutputPort[bool] = output_port(bool)
    shutter_open: OutputPort[bool] = output_port(bool)
    exposure: OutputPort[float] = output_port(float)
    searching: OutputPort[bool] = output_port(bool)


class RecoveryExecutive(NodeDifferential):
    """Choose a placement once; run the same bounded reacquisition in every arm."""
    Inputs, Outputs = ExecutiveInputs, ExecutiveOutputs

    def __init__(self, initial, slots, config, **kwargs):
        """Retain scheduled exposures and the calibration preamble."""
        super().__init__(initial_state=0, **kwargs)
        self.initial, self.slots, self.config = np.asarray(initial), np.asarray(slots), config
        self.selected = self.initial.copy()

    def initialize(self):
        """Clear tracking counters and pending-slot accounting between rollouts."""
        self.tracker = (0, 0, 0, 0); self.pending = None; self.events = []
        self.search_index = 0; self.last_time = 0.
        self.o.placement.write(self.initial.copy(), 0.)
        self.o.acquire.write(False, 0.); self.o.searching.write(False, 0.)

    def select(self, placement, fallback=False):
        """Latch a continuous position before recovery; later replanning is excluded."""
        if self.last_time > self.config.decision_s+1e-9:
            raise RuntimeError('Recovery placement is chosen only once')
        self.selected = np.asarray(placement, float).copy()
        if fallback:
            self.tracker = (1, 0, 0, 0)

    def update(self, sim_time):
        """Consume a previous exposure before publishing the next acquisition."""
        c = self.config
        if self.pending is not None:
            packet = self.i.estimate.read().value
            accepted = bool(packet is not None and abs(packet.measurement_time-self.pending) < 1e-7 and packet.accepted)
            old = self.tracker
            self.tracker = advance_tracker(old, accepted)
            if self.tracker[0] == 1 and old[0] == 1 and not accepted:
                self.search_index = min(4, self.search_index+1)
            elif old[0] != self.tracker[0]:
                self.search_index = 0
            self.events.append(dict(time=float(self.pending), accepted=accepted,
                                    before=list(old), after=list(self.tracker)))
            self.pending = None
        before = sim_time < c.decision_s-1e-9
        point = self.initial if before else self.selected
        if not before and self.tracker[0] == 1:
            point = np.full(2, (c.width-1)/2)+SEARCH_OFFSETS[self.search_index]*c.width
        science = np.isclose(c.history_times, sim_time, atol=1e-8, rtol=0).any()
        dark = np.isclose(c.dark_times, sim_time, atol=1e-8, rtol=0).any()
        scheduled = np.isclose(self.slots, sim_time, atol=1e-8, rtol=0).any()
        if scheduled:
            self.pending = float(sim_time)
        self.o.placement.write(np.asarray(point).copy(), sim_time)
        self.o.acquire.write(bool(science or dark or (scheduled and self.tracker[0] != 2)), sim_time)
        self.o.shutter_open.write(not dark, sim_time)
        self.o.exposure.write(c.dark_exposure_s if dark else c.exposure_s, sim_time)
        self.o.searching.write(bool(self.tracker[0] == 1), sim_time)
        self.last_time = sim_time


def footprint_weights(points, radius, width, grid):
    """Integrate rectangular cell overlap with a predicted target footprint."""
    points = np.asarray(points)
    yy, xx = np.mgrid[:grid, :grid]
    low = np.column_stack((xx.ravel(), yy.ravel()))*width/grid-.5
    high = low+width/grid
    size = np.maximum(0., np.minimum(points[..., None, :]+radius, high)-np.maximum(points[..., None, :]-radius, low))
    weights = size.prod(-1)
    return weights/np.maximum(weights.sum(-1, keepdims=True), 1e-12)


def forecast(observation, field, placements, config, policy=None):
    """Propagate conditional histories in radians, retaining systematic bias.

    Four error states use angular rate per acquisition interval. Each accepted
    branch updates the mean error with the predicted signed bias and propagates
    its covariance. Thus a repeated bias is never replaced by independent zero-
    mean noise. This is an assumed-density approximation, checked in the pilot.
    The exact renderer/controller trajectory remains outside this predictor.
    """
    dtype = torch.float32
    point = torch.as_tensor(placements, dtype=dtype).reshape(-1, 2)
    n, h = len(point), 256
    states, complete, _ = symbolic_histories()
    bits = torch.as_tensor(WORLDS)
    mean = torch.zeros((n, h, 4), dtype=dtype)
    scale = np.diag([1., 1., observation.cadence, observation.cadence])
    covariance = torch.as_tensor(scale@observation.covariance@scale, dtype=dtype).expand(n, h, 4, 4).clone()
    f = torch.eye(4); f[:2, 2:] = torch.eye(2)
    half = torch.eye(4); half[:2, 2:] = .5*torch.eye(2)
    hh = torch.eye(4)[:2]
    process = torch.diag(torch.tensor([1e-8, 1e-8, 4e-8, 4e-8]))
    probabilities, errors, unavailable = [], [], torch.zeros((n, h))
    previous = torch.as_tensor(observation.placement, dtype=dtype).expand(n, h, 2)
    travel = torch.zeros((n, h))
    search_indices = np.zeros(h, int)
    radii = observation.radii_forecast
    base = torch.full((n, h, 2), (config.width-1)/2)
    for k in range(8):
        mode = states[:, k, 0]
        if k:
            previous_mode = states[:, k-1, 0]
            search_indices = np.where((mode == 1) & (previous_mode == 1) & ~WORLDS[:, k-1],
                                      np.minimum(search_indices+1, 4), search_indices)
            search_indices = np.where(mode != previous_mode, 0, search_indices)
        positions = point[:, None, :].expand(n, h, 2)
        search = base+torch.as_tensor(SEARCH_OFFSETS[search_indices]*config.width, dtype=dtype)[None]
        positions = torch.where(torch.as_tensor(mode == 1)[None, :, None], search, positions)
        distance = torch.linalg.vector_norm(positions-previous, dim=-1)/config.focal_pixels
        # Reserve rate authority for the shared predicted flyby motion. This
        # conservative budget prevents treating a fast target as stationary.
        rate = np.linalg.norm(reference(observation.slots[k], observation.ephemeris)[1]+observation.residual[2:])
        margin = max(observation.slew_rad_s-rate, 1e-12)
        ready = distance/margin+torch.where(distance > 1e-8, config.settle_s, 0.)+config.exposure_s <= observation.cadence
        travel = travel+distance/np.deg2rad(config.fov_deg)
        previous = positions
        # Integrate expected squared bearing error over the interval before
        # assimilating its final image. Persistent bias also contaminates coasts.
        first = mean[..., :2].square().sum(-1)+covariance[..., 0, 0]+covariance[..., 1, 1]
        middle_mean, middle_cov = mean@half.T, half@covariance@half.T+process/4
        middle = middle_mean[..., :2].square().sum(-1)+middle_cov[..., 0, 0]+middle_cov[..., 1, 1]
        mean = mean@f.T
        covariance = f@covariance@f.T+process
        last = mean[..., :2].square().sum(-1)+covariance[..., 0, 0]+covariance[..., 1, 1]
        errors.append((first+4*middle+last)/6/config.tolerance_rad**2)
        if k:
            entering = torch.as_tensor((mode == 1) & (states[:, k-1, 0] != 1))[None, :, None, None]
            expanded = covariance+torch.diag(torch.tensor([(.5*np.deg2rad(config.fov_deg))**2]*2+[0., 0.], dtype=dtype))
            covariance = torch.where(entering, expanded, covariance)
        # A biased estimated bearing moves the real asteroid away from the
        # requested film position; this is the feedback missing in the old study.
        center = positions-mean[..., :2]*torch.tensor([config.focal_pixels, -config.focal_pixels])
        values = field.query(center.reshape(-1, 2), float(radii[k]), k)
        bias = torch.as_tensor(values['bias'], dtype=dtype).reshape(n, h, 2)
        noise = torch.as_tensor(values['covariance'], dtype=dtype).reshape(n, h, 2, 2)
        dropout = torch.as_tensor(values['dropout'], dtype=dtype).reshape(n, h)
        visible = ((center+float(radii[k]) > -.5) & (center-float(radii[k]) < config.width-.5)).all(-1)
        innovation_gate = torch.where(torch.as_tensor(mode == 1)[None], .5*np.deg2rad(config.fov_deg), config.bearing_gate_rad)
        innovation = torch.linalg.vector_norm(bias-mean[..., :2], dim=-1)
        # A smooth innovation probability carries gradients while the executive
        # applies the actual hard measured gate to rendered images.
        gate_probability = torch.sigmoid((innovation_gate-innovation)/.0004)
        probability = (1-dropout)*gate_probability*visible*ready*torch.as_tensor(mode != 2)[None]
        probabilities.append(probability)
        unavailable = unavailable+(~ready).float()/8
        gain = torch.linalg.solve(covariance[..., :2, :2]+noise, covariance[..., :2, :]).transpose(-1, -2)
        updated = mean+(gain@(bias-mean[..., :2])[..., None]).squeeze(-1)
        a = torch.eye(4)-gain@hh
        updated_covariance = a@covariance@a.transpose(-1, -2)+gain@noise@gain.transpose(-1, -2)
        accept = bits[:, k][None, :, None]
        mean = torch.where(accept, updated, mean)
        covariance = torch.where(accept[..., None], updated_covariance, covariance)
    probability = torch.stack(probabilities, -1)
    weights = conditional_weights(probability)
    # Conditional trees have unit mass; this check catches history leakage.
    if not torch.allclose(weights.sum(-1).detach(), torch.ones(n), atol=2e-5):
        raise AssertionError('Conditional history probabilities lost unit mass')
    retained = policy(weights) if policy is not None else (weights*torch.as_tensor(complete)).sum(-1)
    error = (weights*torch.stack(errors, -1).mean(-1)).sum(-1)
    movement, downtime = (weights*travel).sum(-1), (weights*unavailable).sum(-1)
    objective = error+.05*movement+.10*downtime
    radius = max(radii)+1.
    violation = torch.relu(radius-point).sum(-1)+torch.relu(point+radius-(config.width-1)).sum(-1)
    return dict(error=error, risk=1-retained, travel=movement, unavailable=downtime,
                objective=objective, feasible=violation <= 0, violation=violation,
                weights=weights, conditional=probability)


class ForecastEvaluator:
    """Adapt a common tracking predictor to the bounded numerical optimizer."""

    def __init__(self, observation, field, config):
        """Keep observations separate from offline outcome tables and renderer truth."""
        self.observation, self.field, self.config = observation, field, config

    def __call__(self, point):
        """Evaluate one placement without rendering future images."""
        with torch.no_grad():
            result = forecast(self.observation, self.field, point, self.config)
        values = {key: float(result[key][0]) for key in ('error', 'risk', 'travel', 'unavailable', 'violation')}
        return Prediction(**values, feasible=bool(result['feasible'][0]),
                          details={'weights': result['weights'][0].numpy().tolist()})

    def explain(self, point):
        """Return rule witnesses for a chosen point or an evidence intervention."""
        prediction = self(point)
        return explain(np.asarray(prediction.details['weights']))
