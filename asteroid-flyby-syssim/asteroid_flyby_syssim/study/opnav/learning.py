"""Matched continuous-value, supervised-evidence and NSP learning experiments.

Only NSP sends recovery regret through the Scallop history join. Named outputs
are not themselves explanations: evaluate calibration and interventions as in
Koh et al. (ICML 2020), https://proceedings.mlr.press/v119/koh20a.html.
All three methods receive the same observations, outcome labels and separately
budgeted semantic annotations; no fully annotated warm start is hidden here.
"""
from dataclasses import dataclass
from copy import deepcopy
from time import perf_counter
import numpy as np
from scipy.ndimage import zoom
import torch
from torch import nn
from torch.nn import functional as F
from .simulation import FORMAT
from .diagnosis import diagnose
from .logic import HistoryPolicy
from .recovery import forecast
from .optimizer import Prediction, ranking


def image_views(o):
    """Retain full-frame coordinates/radiometry and measured, not truth-located crops."""
    output = np.empty((9, 48, 48), np.float32)
    for j, image in enumerate(o.images):
        output[j] = zoom(image, (48/image.shape[0], 48/image.shape[1]), order=1)
    for j in range(3):
        side = int(np.clip(2*o.radii[j]+8, 8, o.images.shape[-1]))
        center = np.nan_to_num(o.centroids[j], nan=(o.images.shape[-1]-1)/2)
        left, top = np.rint(center-side/2).astype(int)
        image = np.pad(o.images[j], side)
        left, top = np.clip([left, top], -side, o.images.shape[-1])
        crop = image[side+top:side+top+side, side+left:side+left+side]
        output[4+j] = zoom(crop, (48/side, 48/side), order=1)
    output[:7] = np.log1p(np.maximum(output[:7], 0))/np.log1p(30000.)
    output[7], output[8] = np.mgrid[-1:1:48j, -1:1:48j][::-1]
    return output


def measured_features(o, evidence):
    """Give every hybrid method the same measured and canonical MBD features."""
    return np.nan_to_num(np.r_[o.features, evidence.features]).astype(np.float32)


class CapabilityEvidence(nn.Module):
    """Small image encoder with spatial response, measurement and continuous-value heads."""

    def __init__(self, features, grid=6):
        """Share the 16/32-channel encoder across all equally supervised methods."""
        super().__init__()
        self.grid, self.features = grid, features
        self.image = nn.Sequential(nn.Conv2d(9, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2), nn.AdaptiveAvgPool2d((grid, grid)))
        self.spatial = nn.Conv2d(32, 1, 1)
        self.measurement = nn.Sequential(nn.Linear(64+features+5, 64), nn.ReLU(), nn.Linear(64, 6))
        self.value = nn.Sequential(nn.Linear(64+features+5, 64), nn.ReLU(), nn.Linear(64, 2))

    def encode(self, image):
        """Compute image features once and reuse them at continuous query positions."""
        return self.image(image)


class NeuralField:
    """Continuous measurement evidence conditioned solely on initial observations."""

    def __init__(self, model, observation, evidence, config, mean, scale):
        """Cache the common image/context encoding while retaining training gradients."""
        self.model, self.observation, self.config = model, observation, config
        self.encoded = model.encode(torch.as_tensor(image_views(observation))[None])
        self.features = torch.as_tensor((measured_features(observation, evidence)-mean)/scale)
        self.coverage = torch.as_tensor(observation.coverage, dtype=torch.float32).reshape(1, 1, config.grid, config.grid)

    def input_at(self, points, radius, slot):
        """Sample detector-coordinate features without rasterizing a recovery action."""
        points = torch.as_tensor(points, dtype=torch.float32).reshape(-1, 2)
        normalized = points/(self.config.width-1)*2-1
        grid = normalized.reshape(1, 1, -1, 2)
        local = F.grid_sample(self.encoded, grid, align_corners=True).squeeze(0).squeeze(1).T
        coverage = F.grid_sample(self.coverage, grid, align_corners=True).reshape(-1, 1)
        global_features = torch.cat((self.encoded.mean((2, 3)).flatten(), self.features)).expand(len(points), -1)
        query = torch.cat((points/self.config.width, torch.full((len(points), 1), radius/self.config.width),
                           torch.full((len(points), 1), slot/7), coverage), 1)
        return torch.cat((local, global_features, query), 1), coverage[:, 0]

    def query(self, points, radius, slot):
        """Predict signed bias, positive-definite covariance and dropout probability."""
        inputs, coverage = self.input_at(points, radius, slot)
        raw = self.model.measurement(inputs)
        bias = .005*torch.tanh(raw[:, :2])
        diagonal = .00005+.001*F.softplus(raw[:, 2:4])
        zero = torch.zeros_like(diagonal[:, 0])
        lower = torch.stack((diagonal[:, 0], zero, .001*torch.tanh(raw[:, 4]), diagonal[:, 1]), -1).reshape(-1, 2, 2)
        covariance = lower@lower.transpose(-1, -2)
        # Unobserved locations remain visibly uncovered, even if the network
        # proposes a confident hypothesis about their usefulness.
        return dict(bias=bias, covariance=covariance, dropout=raw[:, 5].sigmoid(), coverage=coverage)

    def values(self, points):
        """Predict error and encounter loss directly for the outcome-only control."""
        inputs, _ = self.input_at(points, float(self.observation.radii_forecast[-1]), 7)
        raw = self.model.value(inputs)
        return F.softplus(raw[:, 0]), raw[:, 1]


class DirectEvaluator:
    """Use a learned continuous value function with the common hard constraints."""

    def __init__(self, field, config):
        """Retain the same observable geometry and motion limits as structured arms."""
        self.field, self.config = field, config

    def __call__(self, point):
        """Return predicted error/risk; the shared optimizer still selects the position."""
        c, o = self.config, self.field.observation
        with torch.no_grad():
            log_error, loss_logit = self.field.values(np.asarray(point)[None])
        radius = max(o.radii_forecast)+1
        violation = np.maximum(0., radius-point).sum()+np.maximum(0., point+radius-(c.width-1)).sum()
        travel = np.linalg.norm(point-o.placement)/c.focal_pixels/np.deg2rad(c.fov_deg)
        return Prediction(float(torch.expm1(log_error[0]).clamp_max(1e8)), float(loss_logit[0].sigmoid()),
                          float(travel), 0., bool(violation == 0), float(violation))


@dataclass
class Checkpoint:
    """Frozen model, scaling, semantic-label budget and validation-selected operating point."""
    model: CapabilityEvidence
    mean: np.ndarray
    scale: np.ndarray
    method: str
    seed: int
    episodes: int
    annotations: int
    risk_limit: float
    curve: list
    seconds: float

    def field(self, observation, evidence, config):
        """Construct inference evidence without exposing future labels or true maps."""
        self.model.eval()
        with torch.no_grad():
            return NeuralField(self.model, observation, evidence, config, self.mean, self.scale)

    def save(self, path):
        """Persist provenance and reject fixed-action classifier checkpoints."""
        payload = {k: v for k, v in self.__dict__.items() if k != 'model'}
        torch.save(dict(format=FORMAT, grid=self.model.grid, features=self.model.features,
                        state=self.model.state_dict(), **payload), path)

    @classmethod
    def load(cls, path):
        """Reload trusted locally generated checkpoints after a version check."""
        value = torch.load(path, map_location='cpu', weights_only=False)
        if value.pop('format') != FORMAT:
            raise ValueError('Incompatible continuous-tracking checkpoint')
        model = CapabilityEvidence(value.pop('features'), value.pop('grid'))
        model.load_state_dict(value.pop('state'))
        return cls(model=model, **value)


def bank_scores(model, data, evidence, config, mean, scale, method):
    """Score the shared held-out bank; no evaluation outcomes enter the predictor."""
    predictions, risks, feasible = [], [], []
    model.eval()
    with torch.no_grad():
        for o, e, points in zip(data.observations, evidence, data.placements):
            field = NeuralField(model, o, e, config, mean, scale)
            if method == 'direct':
                log_error, logits = field.values(points)
                score, risk = torch.expm1(log_error), logits.sigmoid()
            else:
                result = forecast(o, field, points, config)
                score, risk = result['objective'], result['risk']
            radius = max(o.radii_forecast)+1
            fits = ((points >= radius) & (points+radius <= config.width-1)).all(1)
            predictions.append(score.numpy()); risks.append(risk.numpy()); feasible.append(fits)
    return np.asarray(predictions), np.asarray(risks), np.asarray(feasible)


def select_bank(scores, risks, feasible, points, current, limit):
    """Use the same lexicographic ranking as continuous deployment."""
    return np.array([min(range(len(row)), key=lambda j: ranking(
        Prediction(float(row[j]), float(risks[i, j]), feasible=bool(feasible[i, j]), violation=float(not feasible[i, j])),
        points[i, j], current[i], limit)) for i, row in enumerate(scores)])


def validation_selection(scores, risks, feasible, data, config):
    """Choose lowest-error operating points satisfying the common measured loss limit."""
    current = np.array([o.placement for o in data.observations]); rows = np.arange(len(scores))
    candidates = []
    for limit in (.01, .025, .05, .10, .20, .50):
        choices = select_bank(scores, risks, feasible, data.placements, current, limit)
        outcomes = data.outcomes[rows, choices]
        loss, error = float(outcomes[:, 1].mean()), float(outcomes[:, 0].mean())
        candidates.append(((loss > config.risk_limit, loss if loss > config.risk_limit else error, error), limit, loss, error))
    _, limit, loss, error = min(candidates)
    return limit, loss, error


def fit_models(training, validation, config, seed, annotations, progress=None):
    """Match encoder, labels, initialization and batches; add only NSP's rule regret."""
    torch.set_num_threads(1); torch.manual_seed(seed)
    evidence = [diagnose(o, config, registration=True) for o in training.observations]
    val_evidence = [diagnose(o, config, registration=True) for o in validation.observations]
    features = np.array([measured_features(o, e) for o, e in zip(training.observations, evidence)])
    mean, scale = features.mean(0), np.maximum(features.std(0), 1e-4)
    ids = list(dict.fromkeys(s['group'] for s in training.metadata['scenes']))
    annotated = set(ids[:annotations]); initial = CapabilityEvidence(features.shape[1], config.grid).state_dict()
    policy = HistoryPolicy(); saved = []; start = perf_counter()
    for objective in ('supervised', 'nsp'):
        model = CapabilityEvidence(features.shape[1], config.grid); model.load_state_dict(initial)
        optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
        rng = np.random.default_rng(seed+1); curve = []
        methods = ('direct', 'supervised') if objective == 'supervised' else ('nsp',)
        best = {m: (None, np.inf, np.inf, .05) for m in methods}
        for update in range(config.updates):
            model.train(); losses = []
            for i in rng.choice(len(training.observations), min(4, len(training.observations)), replace=False):
                o = training.observations[i]
                field = NeuralField(model, o, evidence[i], config, mean, scale)
                selected = rng.choice(len(training.placements[i]), min(4, len(training.placements[i])), replace=False)
                points = training.placements[i, selected]
                outcomes = torch.as_tensor(training.outcomes[i, selected], dtype=torch.float32)
                log_error, logits = field.values(points)
                loss = F.mse_loss(log_error, torch.log1p(outcomes[:, 0]))+F.binary_cross_entropy_with_logits(logits, outcomes[:, 1])
                if training.metadata['scenes'][i]['group'] in annotated:
                    semantic = torch.zeros(())
                    for k in range(8):
                        values = field.query(points, float(o.radii_forecast[k]), k)
                        y = torch.as_tensor(training.measurement_errors[i, selected, k], dtype=torch.float32)
                        valid = torch.isfinite(y).all(-1)
                        semantic += F.binary_cross_entropy(values['dropout'].clamp(1e-6, 1-1e-6), (~valid).float())/8
                        if valid.any():
                            delta = (y[valid]-values['bias'][valid])/.001
                            covariance = values['covariance'][valid]/1e-6
                            mahalanobis = (delta[..., None, :]@torch.linalg.solve(covariance, delta[..., None])).flatten()
                            semantic += .5*(mahalanobis+torch.linalg.slogdet(covariance)[1]).mean()/8
                    spatial = model.spatial(field.encoded).sigmoid().flatten()
                    coverage = torch.as_tensor(o.coverage > .02)
                    if coverage.any():
                        semantic += F.huber_loss(spatial[coverage], torch.as_tensor(training.response[i], dtype=torch.float32)[coverage])
                    loss = loss+.2*semantic
                if objective == 'nsp':
                    predicted = forecast(o, field, points, config, policy=policy)
                    # A soft selection trains the same continuous objective; the
                    # derivative-free search and renderer stay outside autodiff.
                    score = predicted['objective']+10*predicted['risk']+10*predicted['violation']/config.width
                    support = torch.softmax(-score/.25, dim=0)
                    actual = outcomes[:, 0]+10*outcomes[:, 1]+.05*outcomes[:, 2]+.1*outcomes[:, 3]
                    loss = loss+(support*(actual-actual.min())).sum()
                losses.append(loss)
            loss = torch.stack(losses).mean()
            optimizer.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 5.); optimizer.step()
            if not torch.isfinite(loss):
                raise RuntimeError('Non-finite continuous-recovery training loss')
            if (update+1) % 100 == 0 or update+1 == config.updates:
                row = dict(update=update+1, loss=float(loss.detach()), selection={})
                for method in methods:
                    scores, risks, feasible = bank_scores(model, validation, val_evidence, config, mean, scale, method)
                    limit, fail, error = validation_selection(scores, risks, feasible, validation, config)
                    row['selection'][method] = dict(loss=fail, error=error, risk_limit=limit)
                    old = best[method]
                    key = (fail > config.risk_limit, fail if fail > config.risk_limit else error, error)
                    oldkey = (old[1] > config.risk_limit, old[1] if old[1] > config.risk_limit else old[2], old[2])
                    if key < oldkey:
                        best[method] = (deepcopy(model.state_dict()), fail, error, limit)
                curve.append(row)
                if progress:
                    progress(objective, seed, row)
        for method in methods:
            state, _, _, limit = best[method]
            frozen = CapabilityEvidence(features.shape[1], config.grid); frozen.load_state_dict(state)
            saved.append(Checkpoint(frozen, mean, scale, method, seed, len(ids), annotations, limit, curve.copy(), perf_counter()-start))
    return saved
