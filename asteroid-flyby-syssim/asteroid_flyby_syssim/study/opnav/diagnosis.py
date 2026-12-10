"""Canonical constraint suspension and approximate spatial capability evidence.

The diagnosis engine credits MARPLE (Fesq, Stephan & McNamee, 1992),
https://doi.org/10.4271/929105. Dark calibration cannot establish healthy
photosensitivity. Pill & de Kleer (DX 2024), sections 3.1, 3.4, 3.5 and 3.12,
motivate this incomplete image-to-function model: https://doi.org/10.4230/OASIcs.DX.2024.6.
"""
from dataclasses import dataclass
import numpy as np
import torch
from scipy.ndimage import affine_transform
from syssim.core import Node, InputPort, OutputPort, input_port, output_port
from syssim.diagnosis import DiagnosisSystem, DiagnosisStatus, NumericResidual
from ...nodes.imaging.reconfiguration import dark_moments, cell_statistics
from .recovery import footprint_weights


@dataclass
class RelationInputs:
    """Expected discrepancies from an independently specified nominal model."""
    expected: InputPort[np.ndarray] = input_port(np.ndarray)


@dataclass
class RelationOutputs:
    """Vector residuals retain detector localization within one physical component."""
    observed: OutputPort[np.ndarray] = output_port(np.ndarray)


class Agreement(Node):
    """Nominal relation with a unit-normalized residual tolerance."""
    Inputs, Outputs = RelationInputs, RelationOutputs

    def __init__(self, **kwargs):
        """Attach the canonical numeric residual policy."""
        super().__init__(**kwargs)
        self.o.observed.residual_policy = NumericResidual(atol=1.)

    def update(self, sim_time):
        """Predict the independent nominal discrepancy, not the observation."""
        self.o.observed.write(self.i.expected.read().value.copy(), sim_time)


@dataclass
class DiagnosisEvidence:
    """Measured dark damage, unresolved appearance evidence and actual diagnoses."""
    damaged: np.ndarray
    dark_rate: np.ndarray
    registered: np.ndarray
    coverage: np.ndarray
    trouble: bool
    pointing_bad: bool
    records: list

    @property
    def features(self):
        """Expose the same diagnostic evidence to all hybrid neural baselines."""
        return np.r_[self.damaged, np.log1p(np.nan_to_num(self.dark_rate))/np.log1p(1e5),
                     np.nan_to_num(self.registered), self.coverage, self.trouble, self.pointing_bad].astype(np.float32)


def registered_residuals(o, config):
    """Register measured burst images, allowing 15% photometric model mismatch."""
    source = np.maximum(o.images[:3]-o.images[3]*config.exposure_s/config.dark_exposure_s, 0.)
    target = source[-1]
    residual, count = np.zeros_like(target), np.zeros_like(target)
    for j in range(2):
        ratio = max(o.radii[j], 2.)/max(o.radii[-1], 2.)
        offset = np.nan_to_num(o.centroids[j, ::-1]-ratio*o.centroids[-1, ::-1])
        aligned = affine_transform(source[j], np.eye(2)*ratio, offset=offset, order=1, mode='constant')
        valid = affine_transform(np.ones_like(target), np.eye(2)*ratio, offset=offset, order=0) > .5
        lit = valid & (np.maximum(target, aligned) > 5*config.read_noise_e)
        noise = np.sqrt(target+aligned+2*config.read_noise_e**2+(.15*np.maximum(target, aligned))**2)
        residual += np.where(lit, np.abs(target-aligned)/np.maximum(noise, 1.), 0.)
        count += lit
    coverage = cell_statistics((count > 0).astype(float), config.grid)[:, 0]
    mean = cell_statistics(residual/np.maximum(count, 1), config.grid)[:, 0]
    return np.where(coverage > .02, mean/np.maximum(coverage, .02)/config.dark_sigma, np.nan)


def diagnose(o, config, registration=False):
    """Check dark, bearing and pointing relations with persistent dark evidence."""
    system = DiagnosisSystem(max_suspended=4)
    names = ['dark_response', 'bearing_agreement', 'pointing_agreement']+(['registered_appearance'] if registration else [])
    nodes = [Agreement(name=name) for name in names]
    for node in nodes:
        system.add_node(node)
        system.bind_measurement(node.name+'_expected', node.i.expected, suspendable=False)
        system.bind_measurement(node.name+'_observed', node.o.observed, suspendable=False)
    mean, variance = dark_moments(config.dark_exposure_s, config.dark_current_e_s, config.read_noise_e)
    sigma = np.sqrt(variance/(config.width/config.grid)**2)
    dark = (o.dark_statistics[..., 0]-mean)/(config.dark_sigma*sigma)
    coverage = np.isfinite(dark).sum(0) >= 3
    damaged = (dark > 1).sum(0) >= 3
    dark_rate = np.maximum(0., (np.nanmean(o.dark_statistics[..., 0], axis=0)-mean)/config.dark_exposure_s)
    dark_rate[~coverage] = np.nan
    registered = registered_residuals(o, config) if registration else np.full_like(dark_rate, np.nan)
    history, isolated = [], []
    system.initialize(time=0.)
    for j in range(5):
        values = [dark[j], np.linalg.norm(o.innovation, axis=1)/config.bearing_gate_rad,
                  o.attitude_error/config.pointing_gate_rad]+([registered] if registration else [])
        measurements = {}
        for node, value in zip(nodes, values):
            measurements[node.name+'_expected'] = np.zeros_like(value)
            measurements[node.name+'_observed'] = np.nan_to_num(value)
        result = system.step(float(j+1), measurements)
        isolated.append([result.labels[n.name] == DiagnosisStatus.ISOLATED for n in nodes])
        history.append(dict(labels={k: v.value for k, v in result.labels.items()},
                            candidates=[list(c.suspended) for c in result.candidates],
                            no_explanation=result.no_explanation))
    flags = np.sum(isolated, axis=0) >= 3
    return DiagnosisEvidence(damaged & flags[0], dark_rate, registered, coverage,
                             bool(flags[1]), bool(flags[2]), history)


class SpatialEvidence:
    """Approximate image quality by footprint-weighted detector response moments.

    The uniform footprint cannot reconstruct unknown shape/reflectance. Registered
    evidence is a stronger classical alternative. A truth-supplied response map
    is permitted only for the explicitly labeled offline predictor adequacy test.
    """

    def __init__(self, observation, config, evidence=None, *, response=None, blind=False):
        """Prepare one field; normal inference never accepts a simulator scene."""
        self.observation, self.config = observation, config
        g = config.grid
        self.response = np.ones(g*g) if response is None else np.asarray(response).reshape(-1).copy()
        self.coverage = observation.coverage
        self.kind = 'offline_field' if response is not None else ('blind' if blind else 'mbd')
        if evidence is not None and not blind:
            # A diagnosed high-dark patch is masked by the COMMON image processor;
            # its remaining consequence is lost illuminated support, not a fake star.
            self.response[evidence.damaged] = 0.
            if np.isfinite(evidence.registered).any() and response is None:
                self.response *= np.clip(1-.35*np.nan_to_num(evidence.registered), .1, 1.)
        yy, xx = np.mgrid[:g, :g]
        self.cells = np.column_stack(((xx.ravel()+.5)*config.width/g-.5, (yy.ravel()+.5)*config.width/g-.5))

    def query(self, points, radius, slot):
        """Predict signed centroid bias, covariance and missed-detection probability."""
        c, o = self.config, self.observation
        points = points.detach().numpy() if isinstance(points, torch.Tensor) else np.asarray(points)
        weights = footprint_weights(points, radius, c.width, c.grid)
        surviving = weights*self.response
        flux = surviving.sum(-1)
        healthy_center = weights@self.cells
        center = surviving@self.cells/np.maximum(flux[:, None], 1e-12)
        bias = (center-healthy_center)/[c.focal_pixels, -c.focal_pixels]
        photons = max(o.brightness, 1.)*flux
        snr = photons/np.sqrt(photons+c.read_noise_e**2)
        coverage = weights@o.coverage
        sigma = np.hypot(1/np.maximum(snr, 1.), .12*radius)/c.focal_pixels
        sigma *= np.sqrt(1+np.maximum(0., 1-coverage))
        noise = sigma[:, None, None]**2*np.eye(2)[None]
        dropout = 1/(1+np.exp(np.clip((snr-5.)/1.5, -40, 40)))
        dropout = np.maximum(dropout, (flux < .02).astype(float))
        return dict(bias=bias.astype(np.float32), covariance=noise.astype(np.float32),
                    dropout=dropout.astype(np.float32), coverage=coverage.astype(np.float32))
