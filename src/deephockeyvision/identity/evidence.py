"""Pool per-frame crop-net outputs into per-tracklet identity evidence.

Per-frame posteriors from adjacent frames are highly correlated, so evidence
uses the *mean* log-probability per frame (geometric-mean posterior), not the
sum — a 300-frame tracklet doesn't get 300x the confidence of a 10-frame one.
Frames are weighted by the net's own number-head max-probability (a legibility
proxy): frames where the net saw a number dominate the pooled number evidence,
while team/position pooling stays uniform (readable everywhere).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

_EPS = 1e-6


@dataclass
class TrackletEvidence:
    tracklet_id: int
    number_logp: np.ndarray  # (100,) pooled log-posterior over sweaters
    team_logp: np.ndarray  # (2,) home/away
    position_logp: np.ndarray  # (3,) G/D/F
    embedding: np.ndarray  # (D,) L2-normalized
    frames_used: int
    number_peak: float  # max single-frame number confidence (legibility proxy)
    reader_logp: np.ndarray | None = None  # (100,) digit reader's posterior (experimental)

    @property
    def best_number(self) -> tuple[int, float]:
        k = int(np.argmax(self.number_logp))
        return k, float(np.exp(self.number_logp[k]))


def sample_frame_indices(n_frames: int, max_samples: int = 40, stride: int = 3) -> list[int]:
    """Evenly thinned frame picks: every ``stride``-th, capped at ``max_samples``."""
    picks = list(range(0, n_frames, stride))
    if len(picks) > max_samples:
        idx = np.linspace(0, len(picks) - 1, max_samples).round().astype(int)
        picks = [picks[i] for i in idx]
    return picks


def pool_evidence(
    tracklet_id: int,
    number_probs: np.ndarray,  # (n, 100)
    team_probs: np.ndarray,  # (n, 2)
    position_probs: np.ndarray,  # (n, 3)
    embeddings: np.ndarray,  # (n, D)
) -> TrackletEvidence:
    n = len(number_probs)
    if n == 0:
        raise ValueError("no frames to pool")
    conf = number_probs.max(axis=1)
    weights = conf / max(float(conf.sum()), _EPS)

    number_logp = (np.log(number_probs + _EPS) * weights[:, None]).sum(axis=0)
    number_logp -= _logsumexp(number_logp)  # renormalize
    team_logp = np.log(team_probs + _EPS).mean(axis=0)
    team_logp -= _logsumexp(team_logp)
    position_logp = np.log(position_probs + _EPS).mean(axis=0)
    position_logp -= _logsumexp(position_logp)

    embedding = embeddings.mean(axis=0)
    norm = float(np.linalg.norm(embedding))
    if norm > _EPS:
        embedding = embedding / norm
    return TrackletEvidence(
        tracklet_id=tracklet_id,
        number_logp=number_logp,
        team_logp=team_logp,
        position_logp=position_logp,
        embedding=embedding,
        frames_used=n,
        number_peak=float(conf.max()),
    )


def _logsumexp(x: np.ndarray) -> float:
    m = float(np.max(x))
    return m + float(np.log(np.sum(np.exp(x - m))))
