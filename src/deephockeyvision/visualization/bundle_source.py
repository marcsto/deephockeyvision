"""The production viewer's source for an output bundle (``bundle.export``).

Reads one bundle run (``<root>/<game>/runs/<run_id>``) as data only and builds
the same per-segment page data the viewer builds from a processed game:
player trajectories with names and numbers, the detector box of each player
row, the camera of every frame, the tracked and coasted puck, and the
inferred puck points (cut at the bundle's recommended probability unless
``inferred_min_prob`` says otherwise). Bundle positions are feet from centre
ice; the page draws the internal rink in inches, so they are converted back
(``bundle.coords``).

With ``video`` (the recording the bundle was made from) the page plays the
broadcast under the overlay; without it only the rink is drawn. Nothing here
needs the pipeline's models; the viewer's optional model probes still look
for them when asked.
"""

from __future__ import annotations

import json
import threading
from bisect import bisect_left
from collections import OrderedDict, defaultdict
from pathlib import Path

import numpy as np

from deephockeyvision.alignment.temporal import config as t_config
from deephockeyvision.bundle import coords

# the page's team / role vocabulary for a track
_PAGE_TEAM = {"official": "ref", "off_ice": "not_on_ice"}
PUCK_SNAP_FRAMES = 2  # the puck lattice is finer than the camera's; snap to within this


def resolve_run(path: str | Path) -> Path:
    """A run folder from a run folder, a game folder (its newest run) or a bundle root holding one game."""
    path = Path(path)
    if (path / "manifest.json").is_file():
        return path
    runs = sorted((path / "runs").glob("*/manifest.json")) if (path / "runs").is_dir() else []
    if not runs:
        games = [g for g in path.iterdir() if (g / "runs").is_dir()] if path.is_dir() else []
        if len(games) == 1:
            runs = sorted((games[0] / "runs").glob("*/manifest.json"))
    if not runs:
        raise SystemExit(f"no bundle run under {path} (expected <game>/runs/<run_id>/manifest.json)")
    return runs[-1].parent


def _read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _rows_by_segment(path: Path) -> dict[int, dict[str, list]]:
    import pyarrow.parquet as pq

    table = pq.read_table(path).to_pydict()
    order = defaultdict(list)
    for i, seg in enumerate(table.get("segment") or []):
        if seg is None:
            continue
        order[int(seg)].append(i)
    return {seg: {k: [v[i] for i in idx] for k, v in table.items()} for seg, idx in order.items()}


def _fmt_clock(remaining_sec: float | None) -> str | None:
    if remaining_sec is None or not np.isfinite(remaining_sec):
        return None
    sec = max(0, int(round(float(remaining_sec))))
    return f"{sec // 60:02d}:{sec % 60:02d}"


def _clean_float(val, ndigits: int = 2) -> float | None:
    if val is None:
        return None
    f = float(val)
    return None if not np.isfinite(f) else round(f, ndigits)


def _xy_in(x_ft, y_ft) -> tuple[float | None, float | None]:
    if x_ft is None or y_ft is None:
        return None, None
    xf, yf = float(x_ft), float(y_ft)
    if not (np.isfinite(xf) and np.isfinite(yf)):
        return None, None
    return round(float(coords.x_in(xf)), 2), round(float(coords.y_in(yf)), 2)


_PASS_TAG_COLS = (
    ("crosses_royal_road", "royal road"),
    ("to_slot", "to slot"),
    ("is_zone_entry_pass", "zone entry"),
    ("is_breakout", "breakout"),
    ("is_stretch_pass", "stretch"),
    ("is_cross_ice", "cross-ice"),
    ("is_d_to_d", "D-to-D"),
    ("is_one_touch_recv", "one-touch"),
)

_HIGHLIGHT_PASS_TAGS = frozenset({"royal road", "to slot", "zone entry", "stretch"})
_ZONE_KIND_LABEL = {"C": "carry", "D": "dump", "P": "pass"}


class BundleTracks:
    """Viewer source over one bundle run."""

    def __init__(self, bundle: str | Path, video: str | Path | None = None, *,
                 cache_dir: str | Path | None = None, inferred_min_prob: float | None = None) -> None:
        self.run_dir = resolve_run(bundle)
        self.manifest = _read(self.run_dir / "manifest.json")
        self.game_id = str(self.manifest["game_id"])
        self.run_id = str(self.manifest.get("run_id") or self.run_dir.name)
        self.schema_version = str(self.manifest.get("schema_version") or "")
        self.root = Path(cache_dir) if cache_dir else (
            Path.home() / ".cache" / "deephockeyvision" / "viewer" / self.game_id / self.run_id)
        self.segments_dir = self.run_dir
        info = self.manifest.get("input") or {}
        self.frame_size: tuple[int, int] = tuple(int(v) for v in (info.get("processing_frame_size") or (1280, 720)))
        self.fps = float(info.get("fps") or 60.0)
        self.stride = int(info.get("frame_stride") or 4)
        recommended = (((self.manifest.get("components") or {}).get("puck") or {}).get("inferred") or {}).get(
            "recommended_min_prob")
        self.inferred_min_prob = inferred_min_prob if inferred_min_prob is not None else recommended
        self.segments = {int(s["segment"]): s for s in _read(self.run_dir / "segments.json")}
        self.seg_paths: dict[int, Path] = {num: self.run_dir for num in sorted(self.segments)}
        self.roster = _read(self.run_dir / "roster.json") if (self.run_dir / "roster.json").is_file() else {}
        self.metrics = _read(self.run_dir / "metrics.json") if (self.run_dir / "metrics.json").is_file() else {}
        self.players_by_id: dict[int, dict] = {}
        self.positions: dict[int, str | None] = {}
        for p in self.roster.get("players", []):
            pid = p.get("player_id")
            if pid is not None:
                ipid = int(pid)
                self.players_by_id[ipid] = p
                self.positions[ipid] = p.get("position")
        self.periods_by_num: dict[int, dict] = {
            int(p["period"]): p for p in self.roster.get("periods", []) if p.get("period") is not None
        }
        self.video_path: str | None = str(video) if video else None
        self.video_warning = self._check_video(video, info)
        self._tables: dict[str, dict[int, dict[str, list]]] | None = None
        self._overview: dict | None = None
        self._cache: OrderedDict[int, dict] = OrderedDict()
        self._lock = threading.Lock()

    def _player_label(self, player_id, entity_id=None) -> str | None:
        if player_id is not None:
            info = self.players_by_id.get(int(player_id))
            if info:
                name = info.get("name") or ""
                sweater = info.get("sweater")
                if name and sweater is not None:
                    return f"#{sweater} {name}"
                if name:
                    return str(name)
                if sweater is not None:
                    return f"#{sweater}"
            return f"id:{int(player_id)}"
        if entity_id:
            s = str(entity_id)
            if s.isdigit():
                return self._player_label(int(s))
            return s
        return None

    def _player_team(self, player_id) -> str | None:
        if player_id is None:
            return None
        info = self.players_by_id.get(int(player_id))
        return info.get("team_side") if info else None

    def _team_abbrev(self, side: str | None) -> str:
        if not side:
            return ""
        teams = self.roster.get("teams") or {}
        tinfo = teams.get(side)
        if isinstance(tinfo, dict) and tinfo.get("abbrev"):
            return str(tinfo["abbrev"])
        return str(side).upper()

    def _remaining_clock(self, period, game_time_sec, explicit_remaining=None) -> float | None:
        if explicit_remaining is not None and np.isfinite(float(explicit_remaining)):
            return float(explicit_remaining)
        if period is None or game_time_sec is None:
            return None
        info = self.periods_by_num.get(int(period))
        if not info:
            return None
        start = info.get("start_game_time_sec")
        length = info.get("length_sec")
        if start is None or length is None:
            return None
        return max(0.0, float(start) + float(length) - float(game_time_sec))

    @staticmethod
    def _check_video(video, info: dict) -> str | None:
        if not video:
            return None
        path = Path(video)
        if not path.is_file():
            raise SystemExit(f"--video {path} does not exist")
        expected = info.get("recording_bytes")
        if expected and path.stat().st_size != int(expected):
            return (f"{path.name} is {path.stat().st_size:,} bytes but the bundle was made from a "
                    f"{int(expected):,}-byte recording: the overlay will not line up unless it is "
                    "the same recording")
        return None

    def _load(self) -> dict[str, dict[int, dict[str, list]]]:
        with self._lock:
            if self._tables is None:
                loaded: dict[str, dict[int, dict[str, list]]] = {
                    name: _rows_by_segment(self.run_dir / f"{name}.parquet")
                    for name in ("camera", "players", "tracks", "puck")
                }
                for opt in ("ownership", "passes", "shots", "events"):
                    p = self.run_dir / f"{opt}.parquet"
                    loaded[opt] = _rows_by_segment(p) if p.is_file() else {}
                self._tables = loaded
            return self._tables

    def _seg_frame_lookup(self, tables: dict[str, dict[int, dict[str, list]]], num: int) -> tuple[list[float], list[int], list[float | None]]:
        cam = tables["camera"].get(num) or {}
        fis = cam.get("frame_index") or []
        vts = cam.get("video_time_sec") or []
        rems = cam.get("period_clock_remaining_sec") or [None] * len(fis)
        pairs = sorted(
            (float(vt), int(fi), rem)
            for fi, vt, rem in zip(fis, vts, rems)
            if fi is not None and vt is not None
        )
        return [p[0] for p in pairs], [p[1] for p in pairs], [p[2] for p in pairs]

    @staticmethod
    def _snap_time_to_frame(times: list[float], fis: list[int], rems: list[float | None], t: float | None) -> tuple[int | None, float | None]:
        if t is None or not times:
            return None, None
        tf = float(t)
        j = bisect_left(times, tf)
        best = min((k for k in (j - 1, j) if 0 <= k < len(times)),
                   key=lambda k: abs(times[k] - tf), default=None)
        if best is None:
            return None, None
        return fis[best], rems[best]

    def _segment_events(
        self,
        num: int,
        tables: dict[str, dict[int, dict[str, list]]],
        times: list[float],
        fis: list[int],
        rems: list[float | None],
    ) -> list[dict]:
        out: list[dict] = []

        # Passes
        ps = tables.get("passes", {}).get(num) or {}
        for i in range(len(ps.get("pass_id") or [])):
            t = _clean_float(ps["video_time_sec"][i], 3)
            if t is None:
                continue
            t_end = _clean_float(ps["receive_video_sec"][i], 3) if "receive_video_sec" in ps else None
            x0, y0 = _xy_in(ps["origin_x_ft"][i], ps["origin_y_ft"][i])
            x1, y1 = _xy_in(ps["dest_x_ft"][i], ps["dest_y_ft"][i])
            if x0 is None or x1 is None:
                continue
            fi, cam_rem = self._snap_time_to_frame(times, fis, rems, t)
            tags = [label for col, label in _PASS_TAG_COLS if col in ps and ps[col][i]]
            side = ps["team_side"][i]
            passer = self._player_label(ps["passer_id"][i], ps.get("passer_entity_id", [None] * (i + 1))[i])
            receiver = self._player_label(ps["receiver_id"][i], ps.get("receiver_entity_id", [None] * (i + 1))[i])
            period = ps["period"][i]
            rem = self._remaining_clock(period, ps.get("game_time_sec", [None] * (i + 1))[i], cam_rem)
            out.append({
                "kind": "pass",
                "id": str(ps["pass_id"][i]),
                "segment": num,
                "fi": fi,
                "t": t,
                "t_end": t_end,
                "period": None if period is None else int(period),
                "clock": _fmt_clock(rem),
                "team_side": side,
                "passer": passer,
                "receiver": receiver,
                "x0": x0, "y0": y0, "x1": x1, "y1": y1,
                "dist_ft": _clean_float(ps["dist_ft"][i], 1) if "dist_ft" in ps else None,
                "speed_mph": _clean_float(ps["speed_mph"][i], 1) if "speed_mph" in ps else None,
                "confidence": _clean_float(ps["confidence"][i], 2) if "confidence" in ps else None,
                "tags": tags,
                "highlight": bool(set(tags) & _HIGHLIGHT_PASS_TAGS),
            })

        # Shots (and Goals + pre-shot passes)
        sh = tables.get("shots", {}).get(num) or {}
        for i in range(len(sh.get("event_id") or [])):
            if not sh["covered"][i]:
                continue
            t = _clean_float(sh["video_time_sec"][i], 3)
            if t is None:
                continue
            x, y = _xy_in(sh["x_ft"][i], sh["y_ft"][i])
            if x is None:
                x, y = _xy_in(sh.get("pbp_x_ft", [None] * (i + 1))[i], sh.get("pbp_y_ft", [None] * (i + 1))[i])
            fi, cam_rem = self._snap_time_to_frame(times, fis, rems, t)
            is_goal = bool(sh["is_goal"][i])
            has_psp = bool(sh["has_pre_shot_pass"][i])
            px0, py0 = (_xy_in(sh["pass_origin_x_ft"][i], sh["pass_origin_y_ft"][i])
                        if has_psp else (None, None))
            tags = []
            if sh.get("is_one_timer", [False] * (i + 1))[i]:
                tags.append("one-timer")
            elif sh.get("is_quick_release", [False] * (i + 1))[i]:
                tags.append("quick release")
            if sh.get("crosses_royal_road", [False] * (i + 1))[i]:
                tags.append("royal road")
            elif sh.get("is_cross_ice", [False] * (i + 1))[i]:
                tags.append("cross-ice")
            if has_psp:
                tags.append("pre-shot pass")
            period = sh["period"][i]
            rem = self._remaining_clock(period, sh.get("game_time_sec", [None] * (i + 1))[i], cam_rem)
            out.append({
                "kind": "goal" if is_goal else "shot",
                "id": f"shot:{sh['event_id'][i]}",
                "segment": num,
                "fi": fi,
                "t": t,
                "t_end": t,
                "period": None if period is None else int(period),
                "clock": _fmt_clock(rem),
                "team_side": sh["team_side"][i],
                "shooter": self._player_label(sh["shooter_id"][i]),
                "shot_type": sh.get("shot_sub_type", [None] * (i + 1))[i] or sh.get("type", [None] * (i + 1))[i],
                "is_goal": is_goal,
                "x": x, "y": y,
                "has_pre_shot_pass": has_psp,
                "passer": self._player_label(sh["passer_id"][i]) if has_psp else None,
                "pass_x0": px0, "pass_y0": py0,
                "pass_t": _clean_float(sh.get("pass_release_video_sec", [None] * (i + 1))[i], 3) if has_psp else None,
                "tags": tags,
                "highlight": True,
            })

        # Zone entries, exits, and turnovers from events.parquet
        ev = tables.get("events", {}).get(num) or {}
        actor_col = ev.get("actor_entity_id")
        for i in range(len(ev.get("event_id") or [])):
            etype = ev["event_type"][i]
            if etype not in ("zone_entry", "zone_exit", "turnover"):
                continue
            t = _clean_float(ev["video_time_sec"][i], 3)
            if t is None:
                continue
            fi, cam_rem = self._snap_time_to_frame(times, fis, rems, t)
            x, y = _xy_in(ev["x_ft"][i], ev["y_ft"][i])
            actor_ent = actor_col[i] if actor_col is not None else None
            player = self._player_label(ev["player_id"][i], actor_ent)
            other = self._player_label(ev["other_player_id"][i]) if "other_player_id" in ev else None
            period = ev["period"][i]
            rem = self._remaining_clock(
                period,
                ev.get("game_time_sec", [None] * (i + 1))[i],
                ev.get("period_clock_remaining_sec", [None] * (i + 1))[i] if cam_rem is None else ev.get("period_clock_remaining_sec", [None] * (i + 1))[i] or cam_rem,
            )
            raw_sub = ev.get("kind", [None] * (i + 1))[i]
            subkind = _ZONE_KIND_LABEL.get(raw_sub, raw_sub) if etype in ("zone_entry", "zone_exit") else raw_sub
            out.append({
                "kind": etype,
                "id": str(ev["event_id"][i]),
                "segment": num,
                "fi": fi,
                "t": t,
                "t_end": t,
                "period": None if period is None else int(period),
                "clock": _fmt_clock(rem),
                "team_side": ev["team_side"][i],
                "player": player,
                "other_player": other,
                "subkind": subkind,
                "rink_area": ev.get("rink_area", [None] * (i + 1))[i],
                "strength": ev.get("strength", [None] * (i + 1))[i],
                "x": x, "y": y,
                "highlight": etype == "turnover",
            })

        out.sort(key=lambda r: (r["t"], 0 if r["kind"] == "goal" else 1))
        return out

    def bundle_overview(self) -> dict:
        """Game-level summary and event index for the bundle viewer."""
        with self._lock:
            if self._overview is not None:
                return self._overview
        tables = self._load()
        index_events: list[dict] = []
        counts = defaultdict(int)
        for num in sorted(self.segments):
            times, fis, rems = self._seg_frame_lookup(tables, num)
            for item in self._segment_events(num, tables, times, fis, rems):
                kind = item["kind"]
                counts[kind] += 1
                team = self._team_abbrev(item.get("team_side"))
                if kind in ("goal", "shot"):
                    who = item.get("shooter") or "Unknown"
                    st = item.get("shot_type")
                    title = f"{who}" + (f" ({st})" if st else "")
                    sub_parts = []
                    if item.get("has_pre_shot_pass") and item.get("passer"):
                        sub_parts.append(f"from {item['passer']}")
                    if item.get("tags"):
                        sub_parts.append(", ".join(t for t in item["tags"] if t != "pre-shot pass"))
                    subtitle = " · ".join(p for p in sub_parts if p)
                elif kind == "pass":
                    p_name = item.get("passer") or "?"
                    r_name = item.get("receiver") or "?"
                    title = f"{p_name} → {r_name}"
                    sub_parts = []
                    if item.get("dist_ft") is not None:
                        sub_parts.append(f"{item['dist_ft']:.0f} ft")
                    if item.get("speed_mph") is not None:
                        sub_parts.append(f"{item['speed_mph']:.0f} mph")
                    if item.get("tags"):
                        sub_parts.append(", ".join(item["tags"]))
                    subtitle = " · ".join(sub_parts)
                elif kind == "zone_entry":
                    sub = item.get("subkind") or "entry"
                    who = item.get("player")
                    title = f"{sub.title()}" + (f" · {who}" if who else "")
                    subtitle = item.get("strength") or ""
                elif kind == "zone_exit":
                    sub = item.get("subkind") or "exit"
                    who = item.get("player")
                    title = f"{sub.title()}" + (f" · {who}" if who else "")
                    subtitle = item.get("strength") or ""
                else:
                    who = item.get("player")
                    other = item.get("other_player")
                    title = (f"{who}" if who else "Turnover") + (f" → {other}" if other else "")
                    sub_parts = [p for p in (item.get("subkind"), item.get("strength")) if p]
                    subtitle = " · ".join(sub_parts)
                index_events.append({
                    "id": item["id"],
                    "category": kind,
                    "segment": num,
                    "fi": item["fi"],
                    "t": item["t"],
                    "period": item["period"],
                    "clock": item["clock"],
                    "team_side": item.get("team_side"),
                    "team_abbrev": team,
                    "title": title,
                    "subtitle": subtitle,
                    "highlight": bool(item.get("highlight")),
                })
        overview = {
            "game_id": self.game_id,
            "run_id": self.run_id,
            "schema_version": self.schema_version,
            "has_video": bool(self.video_path),
            "video_warning": self.video_warning,
            "teams": self.roster.get("teams") or {},
            "periods": self.roster.get("periods") or [],
            "coverage": self.manifest.get("coverage") or {},
            "counts": dict(counts),
            "metrics": self.metrics,
            "events": index_events,
        }
        with self._lock:
            self._overview = overview
        return overview

    def segment_index(self) -> list[dict]:
        return [{"segment": num, "period": seg.get("period"),
                 "clock": seg.get("game_clock_elapsed_span_sec"), "span_sec": seg.get("video_span_sec")}
                for num, seg in sorted(self.segments.items())]

    def video_path_for(self, num: int) -> str:
        if not self.video_path:
            raise FileNotFoundError("no recording given: start the viewer with --video to see the broadcast")
        return self.video_path

    def segment_data(self, num: int) -> dict | None:
        with self._lock:
            if num in self._cache:
                self._cache.move_to_end(num)
                return self._cache[num]
        if num not in self.segments:
            return None
        data = self._build(num)
        with self._lock:
            self._cache[num] = data
            while len(self._cache) > 4:
                self._cache.popitem(last=False)
        return data

    def _build(self, num: int) -> dict:
        tables = self._load()
        cam = tables["camera"].get(num) or {}
        pl = tables["players"].get(num) or {}
        tr = tables["tracks"].get(num) or {}
        pk = tables["puck"].get(num) or {}
        width, height = self.frame_size

        camera_by_frame: dict[str, dict] = {}
        clock_by_frame: dict[str, dict] = {}
        homographies: dict[int, np.ndarray] = {}
        frame_indices = sorted(int(fi) for fi in cam.get("frame_index", []))
        cam_periods = cam.get("period") or [None] * len(cam.get("frame_index", []))
        cam_rems = cam.get("period_clock_remaining_sec") or [None] * len(cam.get("frame_index", []))
        cam_vts = cam.get("video_time_sec") or [None] * len(cam.get("frame_index", []))
        for i, fi in enumerate(cam.get("frame_index", [])):
            fi = int(fi)
            p_num = cam_periods[i]
            rem_s = cam_rems[i]
            vt = cam_vts[i]
            if p_num is not None or rem_s is not None or vt is not None:
                clock_by_frame[str(fi)] = {
                    "period": None if p_num is None else int(p_num),
                    "clock": _fmt_clock(rem_s),
                    "rem": _clean_float(rem_s, 1),
                    "t": _clean_float(vt, 3),
                }
            h_ft = [cam[f"h{a}{b}"][i] for a in range(3) for b in range(3)]
            if any(v is None for v in h_ft):
                continue
            h_in = coords.image_from_rink_inches(np.array(h_ft, np.float64).reshape(3, 3))
            homographies[fi] = h_in

            def inches(axis, value):
                return None if value is None else round(float(axis(value)), 1)
            centre = (None if cam["camera_x_ft"][i] is None else
                      [inches(coords.x_in, cam["camera_x_ft"][i]), inches(coords.y_in, cam["camera_y_ft"][i]),
                       inches(coords.height_in, cam["camera_z_ft"][i])])
            target = (None if cam["target_x_ft"][i] is None else
                      [inches(coords.x_in, cam["target_x_ft"][i]), inches(coords.y_in, cam["target_y_ft"][i])])
            camera_by_frame[str(fi)] = {
                "h": [round(float(v), 9) for v in h_in.reshape(-1)],
                "fov": cam["fov_deg"][i], "roll": cam["roll_deg"][i],
                "center": centre, "target": target, "chamfer": None, "prior_dev": None,
                "gate": bool(cam["valid"][i]), "gate_raw": bool(cam["valid_before_smoothing"][i]),
                "interpolated": bool(cam["interpolated"][i]), "smoothed": bool(cam["smoothed"][i]),
                "solve_mode": None, "num_features": None, "trust": None,
            }

        def project(fi: int, x: float, y: float) -> dict:
            h = homographies.get(fi)
            if h is None:
                return {}
            p = h @ np.array([x, y, 1.0])
            u, v = round(float(p[0] / p[2]), 1), round(float(p[1] / p[2]), 1)
            return {"u": u, "v": v, "in_frame": 0 <= u <= width and 0 <= v <= height}

        # tracks: identity and role from tracks.parquet, positions from players.parquet
        meta = {}
        for i, uid in enumerate(tr.get("track_uid", [])):
            role = tr["role"][i]
            team = _PAGE_TEAM.get(role, tr["team_side"][i])
            identity = None
            if tr["player_id"][i] is not None or tr["name"][i] is not None:
                pid = tr["player_id"][i]
                identity = {
                    "player_id": None if pid is None else str(pid), "name": tr["name"][i],
                    "sweater": tr["sweater"][i], "team_side": tr["team_side"][i],
                    "is_goalie": tr["is_goalie"][i], "position": self.positions.get(pid),
                    "assign_confidence": tr["identity_confidence"][i],
                    "join_coverage": tr["identity_coverage"][i], "join_purity": tr["identity_purity"][i],
                }
            meta[int(uid)] = {"id": int(tr["track_id"][i]), "team": team, "identity": identity,
                              "clf": {"pred": team} if team else None}
        frames_of: dict[int, list] = defaultdict(list)
        by_frame: dict[str, list[dict]] = defaultdict(list)
        for i, uid in enumerate(pl.get("track_uid", [])):
            info = meta.get(int(uid))
            if info is None:
                continue
            fi = int(pl["frame_index"][i])
            x, y = float(coords.x_in(pl["x_ft"][i])), float(coords.y_in(pl["y_ft"][i]))
            vx = None if pl["vx_ft_s"][i] is None else float(coords.vx_in(pl["vx_ft_s"][i]))
            vy = None if pl["vy_ft_s"][i] is None else float(coords.vy_in(pl["vy_ft_s"][i]))
            frames_of[int(uid)].append([fi, round(x, 2), round(y, 2), vx, vy,
                                        int(bool(pl["interpolated"][i])), int(bool(pl["ambiguous"][i]))])
            if pl["bbox_x0"][i] is not None:
                by_frame[str(fi)].append({
                    "t": info["id"], "source_t": info["id"], "product_t": info["id"], "compare_name": None,
                    "b": [pl["bbox_x0"][i], pl["bbox_y0"][i], pl["bbox_x1"][i], pl["bbox_y1"][i]],
                    "team": info["team"], "team_conf": None, "conf": None,
                    "clf": info["clf"]["pred"] if info["clf"] else None,
                    "u": None, "v": None, "um": None, "vm": None, "sigma": None,
                    "x": round(x, 2), "y": round(y, 2), "on_rink": None, "xy_source": None,
                })
        tracks = [{"id": info["id"], "source_id": info["id"], "team": info["team"],
                   "identity": info["identity"], "clf": info["clf"], "camera_persistence": None,
                   "frames": sorted(frames_of.get(uid, []))}
                  for uid, info in meta.items() if frames_of.get(uid)]

        # puck: tracked/coasted rows -> the puck lane, inferred rows -> the inferred lane
        lane_rows: dict[str, list[tuple[int, dict]]] = {"puck": [], "inferred": []}
        z_col = pk.get("z_ft")
        for i, fi in enumerate(pk.get("frame_index", [])):
            fi = int(fi)
            state = pk["state"][i]
            x, y = float(coords.x_in(pk["x_ft"][i])), float(coords.y_in(pk["y_ft"][i]))
            z_ft = _clean_float(z_col[i], 2) if z_col is not None else None
            if state == "inferred":
                prob = pk["inferred_prob"][i]
                if self.inferred_min_prob is not None and (prob is None or prob < self.inferred_min_prob):
                    continue
                row_inf = {"prior_fi": fi, "t": pk["video_time_sec"][i],
                           "x": round(x, 2), "y": round(y, 2), "prob": prob,
                           "source": pk["inferred_source"][i]}
                if z_ft is not None:
                    row_inf["z_ft"] = z_ft
                lane_rows["inferred"].append((fi, row_inf))
            else:
                sd = pk["position_sd_ft"][i]
                row_pk = {
                    "puck_fi": fi, "t": pk["video_time_sec"][i], "x": round(x, 2), "y": round(y, 2),
                    "vx": None if pk["vx_ft_s"][i] is None else float(coords.vx_in(pk["vx_ft_s"][i])),
                    "vy": None if pk["vy_ft_s"][i] is None else float(coords.vy_in(pk["vy_ft_s"][i])),
                    "sigma": None if sd is None else float(coords.length_in(sd)),
                    "state": state, "score": pk["detector_score"][i],
                }
                if z_ft is not None:
                    row_pk["z_ft"] = z_ft
                lane_rows["puck"].append((fi, row_pk))

        def snapped(rows: list[tuple[int, dict]], max_gap: int = PUCK_SNAP_FRAMES, *, do_project: bool = True) -> dict[str, dict]:
            rows.sort(key=lambda r: r[0])
            keys = [r[0] for r in rows]
            out = {}
            for fi in frame_indices:
                j = bisect_left(keys, fi)
                best = min((k for k in (j - 1, j) if 0 <= k < len(keys)),
                           key=lambda k: abs(keys[k] - fi), default=None)
                if best is None or abs(keys[best] - fi) > max_gap:
                    continue
                row = {"fi": fi, **rows[best][1]}
                if do_project and "x" in row and "y" in row:
                    row.update(project(fi, row["x"], row["y"]))
                out[str(fi)] = row
            return out

        puck_by_frame = snapped(lane_rows["puck"])
        has_entity_inf = any(str(r[1].get("source") or "").startswith("entity_puck") for r in lane_rows["inferred"])
        inf_gap = max(PUCK_SNAP_FRAMES, int(round(self.fps * 0.05))) if has_entity_inf else PUCK_SNAP_FRAMES
        inferred_by_frame = {
            fi_s: row
            for fi_s, row in snapped(lane_rows["inferred"], max_gap=inf_gap).items()
            if fi_s not in puck_by_frame
        }

        # ownership (10 Hz -> snapped onto camera frames; non-broadcast samples block borrowing)
        own_tbl = tables.get("ownership", {}).get(num) or {}
        own_rows: list[tuple[int, dict]] = []
        for i, fi in enumerate(own_tbl.get("frame_index", [])):
            fi = int(fi)
            if own_tbl["non_broadcast"][i]:
                own_rows.append((fi, {"_blocked": True}))
                continue
            opid = own_tbl["owner_player_id"][i]
            oent = own_tbl["owner_entity_id"][i]
            cpid = own_tbl["control_player_id"][i]
            cent = own_tbl["control_entity_id"][i]
            own_rows.append((fi, {
                "owner_player_id": None if opid is None else str(int(opid)),
                "owner_entity_id": None if oent is None else str(oent),
                "owner_name": self._player_label(opid, oent),
                "owner_team": self._player_team(opid),
                "owner_prob": _clean_float(own_tbl["owner_prob"][i], 3),
                "control_player_id": None if cpid is None else str(int(cpid)),
                "control_entity_id": None if cent is None else str(cent),
                "control_name": self._player_label(cpid, cent),
                "control_prob": _clean_float(own_tbl["control_prob"][i], 3),
                "turnover_prob": _clean_float(own_tbl["turnover_prob"][i], 3),
            }))
        own_gap = max(PUCK_SNAP_FRAMES, int(round(self.fps * 0.08)))
        ownership_by_frame = {
            fi_s: row
            for fi_s, row in snapped(own_rows, max_gap=own_gap, do_project=False).items()
            if not row.get("_blocked")
        }

        # segment-local overlay events (passes, shots, goals, entries, exits, turnovers)
        seg_times, seg_fis, seg_rems = self._seg_frame_lookup(tables, num)
        bundle_events = self._segment_events(num, tables, seg_times, seg_fis, seg_rems)

        puck_comp = ((self.manifest.get("components") or {}).get("puck") or {})
        inf_version = ((puck_comp.get("inferred") or {}).get("version") or "bundle")
        seg = self.segments[num]
        return {
            "segment": num,
            "clip_id": None,
            "mode": "bundle",
            "frame_size": [width, height],
            "fps": self.fps,
            "stride": int(seg.get("frame_stride") or self.stride),
            "frame_indices": frame_indices,
            "n_tracks": len(tracks),
            "tracks": tracks,
            "by_frame": dict(by_frame),
            "camera_by_frame": camera_by_frame,
            "clock_by_frame": clock_by_frame,
            "ownership_by_frame": ownership_by_frame,
            "bundle_events": bundle_events,
            "puck_track": {
                "checkpoint": None,
                "model_version": puck_comp.get("tracker"),
                "n_segments": None,
                "frames": list(puck_by_frame.values()),
                "by_frame": puck_by_frame,
                "detector_by_frame": {},
            } if puck_by_frame else None,
            # counted on the displayed frame grid: frames without a tracked or coasted puck
            "prior_inferred": {"version": inf_version, "tau": self.inferred_min_prob,
                               "n_inferred": len(inferred_by_frame),
                               "n_silent_frames": sum(1 for fi in frame_indices if str(fi) not in puck_by_frame),
                               "by_frame": inferred_by_frame}
            if inferred_by_frame else None,
            "latent_inferred": None,
            "models": {"hrnet_solve": None},
            "rink": t_config.rink_geometry(),
            "video_path": self.video_path,
        }
