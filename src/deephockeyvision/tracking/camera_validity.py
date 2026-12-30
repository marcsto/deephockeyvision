"""Carry explicit non-broadcast camera decisions across sampling grids.

Ordinary raw/gate failures retain their existing consumer policies. An explicit
non-broadcast verdict must not disappear when a consumer searches only the
remaining good samples, or when it fills a short gap.
"""
from __future__ import annotations

from bisect import bisect_left
import os
from statistics import median


class CameraValidity:
    def __init__(self, payload: dict):
        rows = payload.get("frames") or []
        self.stride = int(payload.get("stride") or 1)
        self.indices, self.index_flags = self._rows(rows, "frame_index")
        self.times, self.time_flags = self._rows(rows, "video_time_sec")
        fps = payload.get("source_fps")
        steps = [b - a for a, b in zip(self.times, self.times[1:]) if b > a]
        self.time_tolerance = (self.stride / float(fps) if fps else
                               median(steps) if steps else 0.0)

    @staticmethod
    def _rows(rows, key):
        values = sorted((float(f[key]), f.get("camera_trust") == "non_broadcast")
                        for f in rows if f.get(key) is not None)
        return [r[0] for r in values], [r[1] for r in values]

    @staticmethod
    def _blocked(values, flags, value, tolerance):
        k = bisect_left(values, value)
        near = [(abs(values[j] - value), flags[j]) for j in (k - 1, k)
                if 0 <= j < len(values)]
        if not near:
            return False
        distance = min(d for d, _ in near)
        return distance <= tolerance + 1e-8 and any(
            blocked and abs(d - distance) < 1e-8 for d, blocked in near)

    def blocked_at_frame(self, frame_index: int) -> bool:
        return self._blocked(self.indices, self.index_flags, frame_index, self.stride)

    def blocked_at_time(self, video_time_sec: float) -> bool:
        return self._blocked(self.times, self.time_flags, video_time_sec, self.time_tolerance)


# Default True in production (2026-12-11, Tier A auto-promote): clear dangling
# player['track_id'] on non-broadcast frames or when filter_nonbroadcast_track_frames
# empties a track. Pass clear_orphan_track_ids=False to roll back.
DEFAULT_CLEAR_NONBROADCAST_TRACK_IDS: bool = True

# Default True in production (2026-12-16, Tier A auto-promote): drop all
# frames[].players[] detections and force passed_gate=False on non_broadcast
# frames so zero cutaway boxes leak downstream. Roll back via
# HOCKEYVISION_PRUNE_NONBROADCAST_FRAME_PLAYERS=0 or
# prune_nonbroadcast_players=False.
DEFAULT_PRUNE_NONBROADCAST_FRAME_PLAYERS: bool = True


def prune_nonbroadcast_frame_players_enabled(override: bool | None = None) -> bool:
    if override is not None:
        return bool(override)
    env = os.environ.get("HOCKEYVISION_PRUNE_NONBROADCAST_FRAME_PLAYERS", "").strip().lower()
    if env in ("1", "true", "yes", "on"):
        return True
    if env in ("0", "false", "no", "off"):
        return False
    return bool(DEFAULT_PRUNE_NONBROADCAST_FRAME_PLAYERS)


def filter_nonbroadcast_track_frames(
    payload: dict,
    *,
    clear_orphan_track_ids: bool | None = None,
    prune_nonbroadcast_players: bool | None = None,
) -> int:
    """Apply the camera mask after smoothing/identity recovery can add rows."""
    do_clear = (
        DEFAULT_CLEAR_NONBROADCAST_TRACK_IDS
        if clear_orphan_track_ids is None
        else bool(clear_orphan_track_ids)
    )
    do_prune = prune_nonbroadcast_frame_players_enabled(prune_nonbroadcast_players)
    validity = CameraValidity(payload)
    removed = 0
    for track in payload.get("tracks") or []:
        rows = track.get("frames") or []
        kept = [f for f in rows if not (
            validity.blocked_at_frame(f["frame_index"]) if f.get("frame_index") is not None
            else validity.blocked_at_time(f["video_time_sec"]) if f.get("video_time_sec") is not None
            else False)]
        removed += len(rows) - len(kept)
        track["frames"] = kept
        if kept and len(kept) != len(rows):
            if "start_frame" in track and kept[0].get("frame_index") is not None:
                track["start_frame"] = kept[0]["frame_index"]
            if "end_frame" in track and kept[-1].get("frame_index") is not None:
                track["end_frame"] = kept[-1]["frame_index"]
    if removed:
        payload["tracks"] = [t for t in payload["tracks"] if t.get("frames")]
        payload["n_tracks"] = len(payload["tracks"])
        payload["camera_blocked_track_frames"] = payload.get("camera_blocked_track_frames", 0) + removed
        if do_clear:
            valid_tids = {int(t["track_id"]) for t in payload["tracks"]}
            for frame in payload.get("frames") or []:
                fi = frame.get("frame_index")
                vt = frame.get("video_time_sec")
                is_blocked = (
                    validity.blocked_at_frame(fi)
                    if fi is not None
                    else validity.blocked_at_time(vt)
                    if vt is not None
                    else False
                )
                for player in frame.get("players") or []:
                    tid = player.get("track_id")
                    if tid is not None and (is_blocked or int(tid) not in valid_tids):
                        player["track_id"] = None
    if do_prune:
        has_blocked = any(validity.index_flags) or any(validity.time_flags)
        pruned_players = 0
        if has_blocked:
            for frame in payload.get("frames") or []:
                trust = frame.get("camera_trust")
                if trust == "non_broadcast":
                    is_blocked = True
                elif trust == "broadcast":
                    is_blocked = False
                else:
                    fi = frame.get("frame_index")
                    vt = frame.get("video_time_sec")
                    is_blocked = (
                        validity.blocked_at_frame(fi)
                        if fi is not None
                        else validity.blocked_at_time(vt)
                        if vt is not None
                        else False
                    )
                if is_blocked:
                    if frame.get("players"):
                        pruned_players += len(frame["players"])
                        frame["players"] = []
                    frame["passed_gate"] = False
                    if trust != "non_broadcast":
                        frame["camera_trust"] = "non_broadcast"
        if pruned_players:
            payload["camera_blocked_frame_players"] = (
                payload.get("camera_blocked_frame_players", 0) + pruned_players
            )
    return removed
