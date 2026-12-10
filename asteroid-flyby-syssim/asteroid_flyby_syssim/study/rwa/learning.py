"""One fixed GRU trained through shared Scallop recovery, with outcome labels only.

The architecture is intentionally fixed: a 16-unit, one-layer GRU and a linear
head over the final and maximum-over-time hidden states. Pooling retains an early
exposure through the quiet interval. There is no architecture or history ablation
in this initial study, so its results cannot establish a GRU-specific advantage.
"""

from dataclasses import dataclass
from time import perf_counter

import numpy as np
import torch
from torch import nn

from .logic import UNAVAILABLE, minimum_change_loss


class RiskGRU(nn.Module):
    """Estimate whether continuing with the primary fails the declared task horizon."""

    def __init__(self, features):
        """Construct the single fixed architecture used for every initialization seed."""
        super().__init__()
        self.gru = nn.GRU(features, 16, batch_first=True)
        self.head = nn.Linear(32, 2)

    def forward(self, history):
        """Return exclusive usable/risky probabilities from the completed prefix only."""
        states, _ = self.gru(history)
        summary = torch.cat((states[:, -1], states.max(dim=1).values), dim=-1)
        return self.head(summary).softmax(dim=-1)


@dataclass
class LearnedEvidence:
    """A selected checkpoint and train-only normalization, with an optimization trace."""

    model: RiskGRU
    mean: np.ndarray
    scale: np.ndarray
    curve: list
    seconds: float
    seed: int

    def predict(self, history, *, device="cpu"):
        """Evaluate completed observable histories with the training normalization."""
        x = normalize(history, self.mean, self.scale, device=device)
        self.model.eval()
        with torch.no_grad():
            return self.model(x).cpu().numpy()[:, 1]


def normalization(history):
    """Fit feature moments on training episodes, ignoring unavailable interval zero."""
    mean = np.nanmean(history, axis=(0, 1))
    scale = np.nanstd(history, axis=(0, 1))
    return mean, np.maximum(scale, 1.e-4)


def normalize(history, mean, scale, *, device):
    """Impute missing values at the training mean and convert to a dense float tensor."""
    array = np.nan_to_num((history - mean) / scale, nan=0.)
    return torch.as_tensor(array, dtype=torch.float32, device=device)


def neural_worlds(probabilities):
    """Append a zero-probability unavailable world to an available neural prediction."""
    return torch.cat((probabilities, torch.zeros_like(probabilities[:, :1])), dim=-1)


def train(train_history, train_success, validation_history, validation_success, *,
          config, seed, policy, device="cpu", progress=None):
    """Optimize the fixed model through arm C, selecting by validation loss only."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    mean, scale = normalization(train_history)
    x = normalize(train_history, mean, scale, device=device)
    vx = normalize(validation_history, mean, scale, device=device)
    y = torch.as_tensor(train_success, dtype=torch.float32, device=device)
    vy = torch.as_tensor(validation_success, dtype=torch.float32, device=device)
    model = RiskGRU(x.shape[-1]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=.005)
    curve, best, checkpoint = [], float("inf"), None
    start = perf_counter()
    for update in range(config.updates):
        model.train()
        indices = rng.choice(len(x), size=min(64, len(x)), replace=False)
        prediction = model(x[indices])
        actions = policy(neural_worlds(prediction), UNAVAILABLE)
        loss = minimum_change_loss(actions, y[indices])
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5.)
        optimizer.step()
        elapsed = perf_counter() - start
        if update % 10 == 0 or update + 1 == config.updates or elapsed >= config.training_seconds:
            model.eval()
            with torch.no_grad():
                val_loss = float(minimum_change_loss(policy(neural_worlds(model(vx)), UNAVAILABLE), vy))
            curve.append({"update": update + 1, "seconds": perf_counter() - start,
                          "train_loss": float(loss.detach()), "validation_loss": val_loss})
            if val_loss < best:
                best = val_loss
                checkpoint = {key: value.detach().clone() for key, value in model.state_dict().items()}
            if progress is not None:
                progress(curve[-1])
        if perf_counter() - start >= config.training_seconds:
            break
    if checkpoint is None:
        raise ValueError("Training needs at least one update")
    model.load_state_dict(checkpoint)
    return LearnedEvidence(model, mean, scale, curve, perf_counter() - start, seed)
