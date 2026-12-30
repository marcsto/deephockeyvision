"""Clip-time shift between a tracking clock and video seconds."""

from __future__ import annotations


def clip_to_video(t_clip: float, delta: float) -> float:
    """Clip seconds -> video seconds: ``video = clip - delta``."""
    return t_clip - delta
