"""Rink-coordinate offline multi-object tracker (Stage B).

The identity label factory's tracker (``identity.tracker``) associates in
*image* space (IoU + centroid), which the broadcast pan constantly fights. Once
the camera is solved and smoothed (Stage A), every detection has a rink-plane
position that is stable regardless of where the camera points — so this tracker
associates in *rink inches* with a constant-velocity motion model, the frame
where "player 3 is skating at 20 ft/s toward the net" is literally true.

One tracker, two profiles:

* ``continuity`` — the analytics output: coast through longer gaps, keep a track
  alive through a scrum (flagged ``ambiguous``), stitch fragments aggressively.
  One-player-one-track is the goal.
* ``purity`` — the identity label factory's contract:
  split at sustained ambiguity, prefer clean fragments, conservative stitching.
  A contaminated tracklet poisons training crops, so three clean pieces beat one
  switching track. ``to_tracklets`` exports ``identity.tracker.Tracklet`` so the
  factory swaps this in at the labels_v003 mint.

Pipeline position: the input is a ``rink.batch_process`` / ``smooth_clips``
payload (per frame: a solved camera + detections with stored footpoints). This
module produces tracks; Stage C (``track_smooth``) then smooths each track's
rink trajectory. All of it is geometry over JSON — no video, no GPU.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field, replace

import numpy as np

from deephockeyvision.rink.coordinates import RINK_LENGTH_FEET, RINK_WIDTH_FEET, INCHES_PER_FOOT
from deephockeyvision.tracking.camera_geometry import CameraParams, apply_homography_points
from deephockeyvision.tracking.dedup import DedupConfig, dedup_frame
from deephockeyvision.tracking.noise_model import (
    DEFAULT_Q_IN2_S3,
    RAW_ROWS_PIXEL_STD,
    MeasurementNoiseConfig,
    _box_flags,
    measurement_sigma_in,
)

RINK_LENGTH_IN = RINK_LENGTH_FEET * INCHES_PER_FOOT  # 2400
RINK_WIDTH_IN = RINK_WIDTH_FEET * INCHES_PER_FOOT  # 1020
# Promoted default (2026-12-12, Tier A auto-promote).
# Set HOCKEYVISION_CROSS_TEAM_GUARD=0 to roll back to legacy association.
DEFAULT_CROSS_TEAM_GUARD = True
# Promoted default (2026-12-13, Tier A auto-promote; bkl-20261213-221837-03b6).
# Set HOCKEYVISION_FAR_BENCH_GUARD=0 to roll back bit-identically.
DEFAULT_FAR_BENCH_GUARD = True
# Promoted default (2026-12-14, Tier A auto-promote; bkl-20261214-120612-29a4).
# Set HOCKEYVISION_NESTED_BOX_GUARD=0 to roll back bit-identically.
DEFAULT_NESTED_BOX_GUARD = True
# Production defaults (2026-12-15, shared across production_game_run and
# production_goal_run):
# - ByteTrack Pass-2b bridge-only track-guided low-confidence [0.25, 0.50)
#   recovery from <seg>.low_conf.npz (lazy vectorized projection; never births
#   tracks; HOCKEYVISION_LOW_CONF_RECOVERY=0 rolls back).
# - Stage-3 crease-overlap foreground-screen guard (incl. consecutive dt<=0.08s
#   screens), moderate-conf soft cross-team disambiguation, same-jersey merged-box
#   chimera guard, and 1-2 frame ref-head/tail trimming
#   (HOCKEYVISION_MERGED_CREASE_GUARD=0 rolls back).
DEFAULT_LOW_CONF_RECOVERY = True
DEFAULT_MERGED_CREASE_GUARD = True
# Promoted default (2026-12-16, Tier A auto-promote; shared across both
# production_game_run and production_goal_run):
# - Tightened crease-anchored goalie tracking, motion-predicted IoU on moving/
#   coasting tracks, goalie height-mismatch & crease-retention separation guard,
#   and same-team Pass-2b low-conf crease rescue;
# - 3D pinhole giant goal-cage false-box filter (pre-dedup + untracked prune) &
#   downward goal-cage vertical bbox stretch clamp;
# - Same-team camera-gap / earliest-switch chimera boundary hardening.
# Set HOCKEYVISION_CREASE_CAGE_TRACK_GUARD=0 to roll back bit-identically.
DEFAULT_CREASE_CAGE_TRACK_GUARD = True
# Production default (shared across production_game_run and production_goal_run):
# - Suppress smooth unoccluded interior A->B->A team-classifier flicker splits in
#   _split_team_chimeras (eliminating wrong-team splits + hollow ghost rings);
# - Require image-space box overlap (IoU or IoA_min) in _remove_duplicate_tracks
#   so physically separate same-team skaters are never deleted as duplicates.
# Set HOCKEYVISION_SMOOTH_SPLIT_DUP_GUARD=0 to roll back bit-identically.
DEFAULT_SMOOTH_SPLIT_DUP_GUARD = True
# Stage-3 identity continuity, confirmed-skater high-evidence join gate & Pass-2b
# bridge-only integrity guard (promoted 2026-12-17, Tier A auto-promote,
# shared across production_game_run and production_goal_run):
# - Block Pass-2b low-conf recovery from grabbing boxes overlapping active ref tracks;
# - Drop untracked/orphaned low_conf_recovered detections & trim exposed split tails/heads;
# - Confirmed-skater high-evidence join-gate escape hatches (long shifts / pure anchors);
# - Closest-donor forward inheritance with strong same-team conflict veto (crease-goalie
#   exempt) + strict adjacent-boundary backward inheritance (zero-overlap exclusivity).
# Set HOCKEYVISION_STAGE3_ID_CONTINUITY_GUARD=0 to roll back bit-identically.
DEFAULT_STAGE3_ID_CONTINUITY_GUARD = True
# Retire active tracks whose time since last real observation already exceeds
# max_coast_sec at the start of RinkTracker.update() (e.g. across multi-second
# camera outages where track_payload skipped update()), preventing cross-outage
# track merges and unbounded RTS smoother overshoots.
# Set HOCKEYVISION_CAMERA_GAP_EXPIRE=0 to roll back bit-identically.
DEFAULT_CAMERA_GAP_EXPIRE = True


def cross_team_guard_enabled(explicit: bool | None = None) -> bool:
    """Resolve whether the self-gated cross-team collision guard is enabled."""
    if explicit is not None:
        return bool(explicit)
    raw = os.environ.get("HOCKEYVISION_CROSS_TEAM_GUARD")
    if raw is not None:
        return raw.strip().lower() not in ("0", "false", "no", "off", "")
    return DEFAULT_CROSS_TEAM_GUARD


def far_bench_guard_enabled(explicit: bool | None = None) -> bool:
    """Resolve whether the far-bench out-of-rink containment guard is enabled."""
    if explicit is not None:
        return bool(explicit)
    raw = os.environ.get("HOCKEYVISION_FAR_BENCH_GUARD")
    if raw is not None:
        return raw.strip().lower() not in ("0", "false", "no", "off", "")
    return DEFAULT_FAR_BENCH_GUARD


def nested_box_guard_enabled(explicit: bool | None = None) -> bool:
    """Resolve whether nested partial-body tracked-box suppression & coast-gap chimera guard is enabled."""
    if explicit is not None:
        return bool(explicit)
    raw = os.environ.get("HOCKEYVISION_NESTED_BOX_GUARD")
    if raw is not None and raw.strip() != "":
        return raw.strip().lower() not in ("0", "false", "no", "off")
    return bool(DEFAULT_NESTED_BOX_GUARD)


def low_conf_recovery_enabled(explicit: bool | None = None) -> bool:
    """Resolve whether Stage-3 ByteTrack track-guided low-confidence recovery is active."""
    if explicit is not None:
        return bool(explicit)
    raw = os.environ.get("HOCKEYVISION_LOW_CONF_RECOVERY")
    if raw is not None and raw.strip() != "":
        return raw.strip().lower() not in ("0", "false", "no", "off")
    return bool(DEFAULT_LOW_CONF_RECOVERY)


def merged_crease_guard_enabled(explicit: bool | None = None) -> bool:
    """Resolve whether Stage-3 merged-box & crease-overlap contamination guards are active."""
    if explicit is not None:
        return bool(explicit)
    raw = os.environ.get("HOCKEYVISION_MERGED_CREASE_GUARD")
    if raw is not None and raw.strip() != "":
        return raw.strip().lower() not in ("0", "false", "no", "off")
    return bool(DEFAULT_MERGED_CREASE_GUARD)


def crease_cage_track_guard_enabled(explicit: bool | None = None) -> bool:
    """Resolve whether Stage-3 crease-crossing, goal-cage stretch/giant-box, and continuity guards are active."""
    if explicit is not None:
        return bool(explicit)
    raw = os.environ.get("HOCKEYVISION_CREASE_CAGE_TRACK_GUARD")
    if raw is not None and raw.strip() != "":
        return raw.strip().lower() not in ("0", "false", "no", "off")
    return bool(DEFAULT_CREASE_CAGE_TRACK_GUARD)


def smooth_split_dup_guard_enabled(explicit: bool | None = None) -> bool:
    """Resolve whether smooth A->B->A team-flicker absorption and overlap-gated duplicate-track pruning are active."""
    if explicit is not None:
        return bool(explicit)
    raw = os.environ.get("HOCKEYVISION_SMOOTH_SPLIT_DUP_GUARD")
    if raw is not None and raw.strip() != "":
        return raw.strip().lower() not in ("0", "false", "no", "off")
    return bool(DEFAULT_SMOOTH_SPLIT_DUP_GUARD)


def stage3_id_continuity_guard_enabled(explicit: bool | None = None) -> bool:
    """Resolve whether Stage-3 identity continuity, Pass-2b orphan pruning & ref-overlap guards are active."""
    if explicit is not None:
        return bool(explicit)
    raw = os.environ.get("HOCKEYVISION_STAGE3_ID_CONTINUITY_GUARD")
    if raw is not None and raw.strip() != "":
        return raw.strip().lower() not in ("0", "false", "no", "off")
    return bool(DEFAULT_STAGE3_ID_CONTINUITY_GUARD)


def camera_gap_expire_enabled(explicit: bool | None = None) -> bool:
    """Resolve whether pre-association track expiry across long camera gaps is active."""
    if explicit is not None:
        return bool(explicit)
    raw = os.environ.get("HOCKEYVISION_CAMERA_GAP_EXPIRE")
    if raw is not None and raw.strip() != "":
        return raw.strip().lower() not in ("0", "false", "no", "off")
    return bool(DEFAULT_CAMERA_GAP_EXPIRE)


def payload_has_reliable_team_signal(
    payload: dict,
    *,
    min_det_conf: float = 0.75,
    min_total_dets: int = 20,
    min_minor_frac: float = 0.15,
) -> bool:
    """Return True when a payload carries a genuine two-team (home vs away) signal.

    Automatically disables on blind (color-vs-color) raw npclf segments where
    one class dominates (>85% of confident skater detections) and on team-less
    payloads, while enabling on normal, white-at-home (reversed), and
    post-``blind_jersey_color`` recovered segments.
    """
    n_home = 0
    n_away = 0
    for frame in payload.get("frames") or ():
        if not frame.get("passed_gate", True) or frame.get("camera_trust") == "non_broadcast":
            continue
        for p in frame.get("players") or ():
            team = p.get("team")
            if team not in ("home", "away"):
                continue
            if float(p.get("team_conf") or 0.0) < min_det_conf:
                continue
            if team == "home":
                n_home += 1
            else:
                n_away += 1
    total = n_home + n_away
    if total < min_total_dets:
        return False
    return (min(n_home, n_away) / float(total)) >= min_minor_frac


@dataclass(frozen=True)
class TrackerConfig:
    profile: str = "continuity"  # "continuity" | "purity"
    q_in2_s3: float = DEFAULT_Q_IN2_S3  # process-noise PSD (see noise_model)
    max_speed_in_s: float = 480.0  # 40 ft/s hard teleport gate
    # The teleport gate must allow for footpoint measurement noise: at 60 fps
    # dt=1/60 s, so max_speed*dt is only ~8 in, but footpoint noise alone is
    # ~15 in — a raw speed gate would reject legitimate frame-to-frame matches
    # and shatter tracks. Allow max_speed*dt PLUS this many sigmas of the two
    # endpoints' noise, so only gross basin jumps are rejected.
    speed_gate_noise_mult: float = 3.0
    # ... but CAP that noise allowance: sigma_in is unbounded (a bottom-clipped
    # box carries up to 400 in), and 3*(sigma_a+sigma_b) turned the "hard" 40 ft/s
    # gate into a ~950 in allowance — a 256 ft/s jump from an exiting player onto
    # a staffer behind the glass PASSED (the McDonagh-on-staffer merge). The
    # allowance exists to absorb footpoint JITTER, not to let uncertain
    # detections be grabbed from farther away. Applies to association + stitch.
    speed_gate_noise_cap_in: float = 90.0
    # A track coasting longer than this may not re-acquire onto a bottom-clipped
    # detection: its footpoint is biased by an unknown amount (the true feet are
    # below the frame — a fan/staffer behind the near glass projects ON-ice near
    # the boards), so it may bridge a 1-2 tick detector flicker on a locked
    # track, but must never terminate a blind multi-frame coast.
    clipped_reacquire_max_coast_sec: float = 0.1
    # After a long blind coast, a weak partial/fan box must not resurrect a
    # stale player path.  The Guhle specimen coasted for the full one-second
    # lifetime and then attached to a 0.311 fragment near Caufield, extending a
    # clean Guhle path into a 196-frame chimera.  Strong reappearances remain
    # eligible; weak ones can still seed a fresh track only if they satisfy the
    # ordinary spawn threshold.
    # Disabled by default: the 0.75 s / 0.50-confidence arm fixed this ghost
    # but regressed the frozen fast set (wrong names, duplicate names, missing,
    # theft, and fragmentation).  Retain the explicit lever for future richer
    # appearance-gated work; the production fix for this case is upstream
    # partial/full suppression.
    long_coast_reacquire_sec: float = 0.0
    long_coast_reacquire_min_conf: float = 0.50
    maha_gate: float = 13.8  # chi-square(2 dof) ~99.9%; R may be optimistic
    iou_cost_weight: float = 3.0  # image-IoU bonus subtracted from the gate cost
    min_hits: int = 3  # real detections before a track is emitted
    min_track_frames: int = 3
    # A track whose real detections cover less than this fraction of the ticks
    # it lived through (len(obs)) is mostly interpolation — a garbage chain
    # stitched across a region where the player was rarely (or never) actually
    # detected (replay / glass-cam stretches). Dropped at finish (tracks
    # flying across the ice while coasting). Real occlusion coasts stay above.
    min_real_fraction: float = 0.3
    max_coast_sec: float = 1.0  # coast a missed track this long before it dies
    ambiguous_margin: float = 2.0  # two tracks within this maha-cost of one det = ambiguous
    merged_box_area_ratio: float = 1.6  # a box this much bigger than typical may be a merge
    exit_margin_in: float = 180.0  # coast terminates when predicted rink pos leaves this
    # A detection whose rink footpoint lands this far outside the boards is a
    # garbage measurement (bad camera in a replay/glass-cam stretch projecting a
    # box to x=3000+ in) — never a real player, who cannot be 15 ft behind the
    # boards. Reject at the source so tracks cannot fly off the surface.
    on_surface_margin_in: float = 180.0
    # A *new* track may only be born from a detection clearly on the ice: a box in
    # the crowd / behind the boards (footpoint well past the surface) that survives
    # must not seed a tracklet that then drifts onto real players (a one-frame
    # crowd box at f552 spawned a phantom; the "goalie" track seeded at y=-140,
    # 140 in into the stands; a fan at y=1060 slipped a 48 in margin — round 3).
    # Players stand ON the ice and the XY model point lands at the ice
    # contact, so a legit spawn projects on-surface; glass-level fans project
    # past the boards. Existing tracks still coast/associate near boards under
    # the looser on_surface_margin_in.
    spawn_on_surface_margin_in: float = 12.0
    # Low-confidence detections may extend an existing track but never birth one
    # (the ByteTrack rule; identity.tracker does the same). The f474 fan seeded
    # at conf 0.26; real spawns run ~0.4+.
    spawn_min_conf: float = 0.35
    # A coasting track whose predicted footpoint leaves the image sideways/top
    # has skated out of view — terminate instead of coasting a
    # phantom that could grab a different player re-entering. The bottom edge is
    # excluded: a footpoint below it is a clipped-but-present player, not an exit.
    image_exit: bool = True
    image_exit_margin_frac: float = 0.04
    # duplicate-spawn suppression: a still-unmatched detection that looks like a
    # duplicate of one already matched this frame never starts a new track (the
    # dedup backstop for boxes it missed — far players whose 6 px offset maps to
    # a large rink gap). Mirrors identity.tracker.suppress_duplicate_spawns.
    suppress_duplicate_spawns: bool = True
    duplicate_spawn_iou: float = 0.5
    duplicate_spawn_iou_corroborate: float = 0.3
    duplicate_spawn_gap_in: float = 24.0
    # Guarded NMS-free YOLO partial/full collapse.  Exposed for paired A/B and
    # rollback; production keeps it on after the Val40 same-player + scorecard
    # gates.  This does not disable the historical IoU/rink-gap dedup rules.
    partial_player_dedup: bool = True
    # finish-time duplicate-track removal: a much-shorter track that shadows a
    # longer one (co-located across most shared frames) is a duplicate the
    # per-frame suppression missed. Two real players never fully shadow each
    # other for a whole track, so this is safe.
    remove_duplicate_tracks: bool = True
    dup_track_gap_in: float = 45.0
    dup_track_frac: float = 0.5  # fraction of shared frames that must be within the gap
    # A real duplicate co-exists with its twin for most of its life; a couple of
    # shared frames where two players pass each other must not delete a track
    # (round 3: a 38-obs track was eaten on 2 shared frames). Both minimums apply.
    dup_track_min_shared: int = 4
    dup_track_shared_frac: float = 0.5  # shared frames >= this fraction of the shorter track's obs
    dup_track_len_ratio: float = 0.6  # only drop B if len(B) < ratio * len(A)
    # A tracklet cannot be two teams: a sustained confident run of one team
    # followed by a sustained run of the other means the association crossed from
    # one player to another (chimeras — track 5 away->home, track 10
    # home->away). Split at the team-change boundary. Same-team crossings are not
    # caught here (no team signal); cross-team ones — the visible errors — are.
    split_team_chimeras: bool = True
    team_split_conf: float = 0.6  # only confident team votes count
    team_split_min_run: int = 8  # frames of each team needed to call it a real switch
    # (a real player-crossing chimera follows each player for many frames; short
    # confident runs are usually classifier noise on a hard angle, not a switch)
    # Team-aware association (A/B lever; DEFAULT OFF => bit-identical to
    # motion+IoU). team/team_conf ride every detection but until now fed only the
    # post-hoc chimera split + join veto — never association — so cross-team AND
    # same-team crossings resolve on motion/IoU alone. Cross-team switches
    # outnumber same-team ~3:1 in the val40 miner. When >0, a detection whose
    # confident team (home/away) disagrees with the track's established confident
    # team pays this Mahalanobis-scale penalty added to the gate cost — a soft
    # deprioritization to sweep, not a hard gate. ref/unknown on either side => no
    # penalty (non-player rejection is the veto's job, not association's).
    team_assoc_penalty: float = 0.0
    team_assoc_min_det_conf: float = 0.6  # detection team_conf floor to count as confident
    team_assoc_track_conf: float = 0.6  # per-obs team_conf floor for the track's vote
    team_assoc_track_min_votes: int = 5  # confident real obs before a track HAS a team
    # Non-player (ref / not_on_rink) class-mismatch association guard & interior
    # ref-burst scrubber. Unlike home/away team_assoc, player ("home"|"away") vs
    # non-player ("ref"|"not_on_rink") stays valid even in blind colour-vs-colour
    # games. Default True in production; set False to roll back.
    nonplayer_assoc_guard: bool = True
    nonplayer_assoc_min_det_conf: float = 0.85
    nonplayer_assoc_track_conf: float = 0.60
    nonplayer_assoc_track_min_votes: int = 4
    nonplayer_assoc_soft_penalty: float = 8.0
    nonplayer_assoc_hard_iou: float = 0.25
    nonplayer_assoc_hard_dist_in: float = 24.0
    nonplayer_assoc_hard_dt_sec: float = 0.08
    scrub_interior_ref_bursts: bool = True
    ref_burst_max_len: int = 5
    ref_burst_high_conf: float = 0.85
    ref_burst_jump_conf: float = 0.60
    ref_burst_jump_dev_in: float = 24.0
    # Self-gated cross-team (home <-> away) collision association guard & short
    # opposing-team hop scrubber. None resolves via HOCKEYVISION_CROSS_TEAM_GUARD
    # / DEFAULT_CROSS_TEAM_GUARD. Automatically disabled on blind color-vs-color
    # segments where payload_has_reliable_team_signal() is False.
    cross_team_assoc_guard: bool | None = None
    cross_team_assoc_min_det_conf: float = 0.85
    cross_team_assoc_track_conf: float = 0.60
    cross_team_assoc_track_min_votes: int = 4
    cross_team_assoc_soft_penalty: float = 8.0
    cross_team_assoc_hard_iou: float = 0.30
    cross_team_assoc_hard_dist_in: float = 24.0
    cross_team_assoc_hard_dt_sec: float = 0.08
    scrub_opp_team_bursts: bool | None = None
    opp_burst_max_len: int = 6
    opp_end_max_len: int = 7
    opp_burst_high_conf: float = 0.85
    opp_burst_jump_conf: float = 0.70
    opp_burst_jump_dev_in: float = 20.0
    opp_burst_strong_dev_in: float = 28.0
    opp_burst_hard_iou: float = 0.30
    opp_end_hard_iou: float = 0.35
    opp_burst_hard_dist_in: float = 24.0
    opp_burst_hard_dt_sec: float = 0.08
    team_signal_min_det_conf: float = 0.75
    team_signal_min_total_dets: int = 20
    team_signal_min_minor_frac: float = 0.15
    # Far-bench out-of-rink containment guard (bkl-20261213-221837-03b6).
    # None resolves via HOCKEYVISION_FAR_BENCH_GUARD / DEFAULT_FAR_BENCH_GUARD.
    # (1) Tightens the far-boards y_min surface/exit margin from 180 in to
    #     far_boards_margin_in (18 in) on model footpoints everywhere along y<0.
    # (2) Inside the NHL player-bench corridor (far_bench_x_min_in..far_bench_x_max_in),
    #     rejects dasher-occluded bench detections (y_raw < -far_boards_margin_in
    #     and y_model < far_bench_model_y_cap_in) where playerxy extrapolates feet
    #     onto the ice from an upper-body box behind the boards.
    # (3) Prevents spawning any new track from y_raw < -far_boards_margin_in
    #     (with y_model < far_bench_model_y_cap_in) anywhere along the far boards,
    #     and in finish() drops predominantly-behind-boards tracks or trims
    #     sustained (>=3-frame) behind-far-boards head/tail excursions.
    far_bench_guard: bool | None = None
    far_boards_margin_in: float = 18.0
    far_bench_x_min_in: float = 700.0
    far_bench_x_max_in: float = 1680.0
    far_bench_model_y_cap_in: float = 66.0
    far_bench_trim_min_run: int = 3
    # Nested partial-body tracked-box suppression (bkl-20261214-120612-29a4).
    # None resolves via HOCKEYVISION_NESTED_BOX_GUARD / DEFAULT_NESTED_BOX_GUARD.
    # Suppresses short shadow tracks whose boxes are predominantly partial-body
    # duplicates nested inside a longer same-team track (elevated bottom edge
    # projects far up-ice, bypassing rink-distance dup_track_gap_in), scrubs
    # brief interior nested-box excursions, and blocks high-IoA nested spawns
    # while preserving real front-to-back two-skater crossings.
    nested_box_guard: bool | None = None
    nested_track_max_reals: int = 20
    nested_track_min_shared: int = 2
    nested_track_total_frac: float = 0.60
    nested_track_shared_frac: float = 0.70
    nested_area_ratio_max: float = 0.75
    nested_ioa_min: float = 0.75
    nested_upper_xov_min: float = 0.70
    nested_upper_ioa_min: float = 0.45
    nested_upper_y2_gap_frac: float = 0.15
    nested_upper_y1_above_frac: float = 0.35
    nested_spawn_ioa_min: float = 0.85
    nested_spawn_area_ratio_max: float = 0.65
    nested_burst_max_len: int = 5
    nested_burst_dev_in: float = 36.0
    # ByteTrack Pass-2 track-guided low-confidence recovery (Cycle 9/10).
    # None resolves via HOCKEYVISION_LOW_CONF_RECOVERY / DEFAULT_LOW_CONF_RECOVERY.
    low_conf_recovery: bool | None = None
    low_conf_min_conf: float = 0.25
    low_conf_min_track_hits: int = 3
    low_conf_max_coast_sec: float = 0.45
    low_conf_max_consec: int = 8
    low_conf_sigma_mult: float = 1.5
    low_conf_maha_gate: float = 7.38  # chi-square(2 dof) 97.5%
    low_conf_min_iou: float = 0.20
    low_conf_max_dist_in: float = 36.0
    low_conf_max_step_dist_in: float = 42.0  # hard rink-distance cap even when IoU passes
    low_conf_max_foot_px: float = 65.0
    low_conf_size_ratio_min: float = 0.50
    low_conf_size_ratio_max: float = 2.00
    low_conf_primary_dup_iou: float = 0.35
    low_conf_merged_dup_iou: float = 0.65
    low_conf_primary_dup_dist_in: float = 30.0
    low_conf_near_boards_y_in: float = 960.0
    low_conf_surface_margin_in: float = 18.0
    # Merged-box & crease-overlap team/identity contamination guards (Cycle 9/10).
    # None resolves via HOCKEYVISION_MERGED_CREASE_GUARD / DEFAULT_MERGED_CREASE_GUARD.
    merged_crease_guard: bool | None = None
    crease_screen_min_iou: float = 0.10
    crease_self_min_iou: float = 0.40
    crease_self_max_dist_in: float = 30.0
    crease_self_max_dt_sec: float = 0.35
    soft_cross_team_min_conf: float = 0.60
    soft_cross_team_penalty: float = 4.0
    ref_end_max_len: int = 2
    # Stage-3 crease-crossing goalie/skater swap guard, goal-cage bbox vertical-
    # stretch clamp & giant cage-box guard, and same-team crossing continuity
    # hardening (Cycle 4/5). None resolves via HOCKEYVISION_CREASE_CAGE_TRACK_GUARD
    # / DEFAULT_CREASE_CAGE_TRACK_GUARD.
    crease_cage_track_guard: bool | None = None
    goal_cage_giant_min_h3d_in: float = 95.0
    goal_cage_giant_min_med_ratio: float = 1.38
    goal_cage_stretch_min_ratio: float = 1.45
    goal_cage_stretch_min_dy2_px: float = 24.0
    goal_cage_stretch_max_dy1_px: float = 18.0
    goal_cage_stretch_min_jump_in: float = 48.0
    goal_cage_stretch_max_dt_sec: float = 0.35
    crease_goalie_height_pen_ratio: float = 1.38
    crease_goalie_retain_bonus: float = 1.0
    # Smooth unoccluded A->B->A team-flicker guard & image-overlap duplicate-track
    # gate. None resolves via HOCKEYVISION_SMOOTH_SPLIT_DUP_GUARD /
    # DEFAULT_SMOOTH_SPLIT_DUP_GUARD.
    smooth_split_dup_guard: bool | None = None
    aba_flicker_max_dt_sec: float = 0.15
    aba_flicker_max_step_in: float = 30.0
    aba_flicker_min_iou: float = 0.30
    aba_flicker_rival_dist_in: float = 30.0
    aba_flicker_rival_iou: float = 0.15
    dup_track_min_iou: float = 0.15
    dup_track_min_ioa: float = 0.35
    # Stage-3 identity continuity & Pass-2b ref-overlap/orphan integrity guard.
    # None resolves via HOCKEYVISION_STAGE3_ID_CONTINUITY_GUARD /
    # DEFAULT_STAGE3_ID_CONTINUITY_GUARD.
    stage3_id_continuity_guard: bool | None = None
    low_conf_ref_block_iou: float = 0.30
    low_conf_ref_block_ioa: float = 0.50
    # Expire active tracks whose elapsed gap since last real observation exceeds
    # max_coast_sec before predicting/associating (e.g. after camera outages).
    camera_gap_expire: bool | None = None
    # stitching (offline pass over finished fragments)
    stitch: bool = True
    stitch_max_gap_sec: float = 2.0
    stitch_maha_gate: float = 16.0
    stitch_ambiguous_margin: float = 4.0
    # A stitch cannot join two positions farther apart than a skater could cover
    # in the gap (physical cap, on top of the Mahalanobis gate) — kills cross-ice
    # bridges between different players. Uses max_speed_in_s + speed_gate_noise.
    # profile-driven overrides applied in ``resolve`` (explicit caller fields win
    # only where the preset leaves them; keep presets minimal).
    split_on_ambiguity: bool = False
    ambiguity_split_sec: float = 0.5  # sustained ambiguity this long forces a purity split

    def resolve(self) -> "TrackerConfig":
        """Apply profile presets and resolve environment/default guards."""
        resolved = replace(
            self,
            cross_team_assoc_guard=cross_team_guard_enabled(self.cross_team_assoc_guard),
            scrub_opp_team_bursts=cross_team_guard_enabled(self.scrub_opp_team_bursts),
            far_bench_guard=far_bench_guard_enabled(self.far_bench_guard),
            nested_box_guard=nested_box_guard_enabled(self.nested_box_guard),
            low_conf_recovery=low_conf_recovery_enabled(self.low_conf_recovery),
            merged_crease_guard=merged_crease_guard_enabled(self.merged_crease_guard),
            crease_cage_track_guard=crease_cage_track_guard_enabled(self.crease_cage_track_guard),
            smooth_split_dup_guard=smooth_split_dup_guard_enabled(self.smooth_split_dup_guard),
            stage3_id_continuity_guard=stage3_id_continuity_guard_enabled(self.stage3_id_continuity_guard),
            camera_gap_expire=camera_gap_expire_enabled(self.camera_gap_expire),
        )
        if resolved.profile == "purity":
            return replace(
                resolved,
                min_track_frames=5,
                max_coast_sec=0.4,
                stitch=False,
                split_on_ambiguity=True,
            )
        return resolved


@dataclass
class TrackFrameObs:
    """One frame of a track: the raw rink measurement plus provenance/flags.

    ``x``/``y`` are ``NaN`` on coasted (interpolated) frames — Stage C smooths
    through them. On coasted frames ``bbox``/``u``/``v`` carry the last real
    detection's box (kept for image-space continuity and re-match IoU).
    """

    frame_index: int
    video_time_sec: float
    x: float  # rink inches; NaN if interpolated
    y: float
    sigma_in: float
    bbox: tuple[float, float, float, float]
    u: float
    v: float
    conf: float | None = None
    team: str | None = None
    team_conf: float | None = None
    interpolated: bool = False
    ambiguous: bool = False
    border: bool = False
    dup_count: int = 1
    y_raw: float | None = None  # raw bbox-bottom rink y (in) when available
    low_conf_recovered: bool = False  # matched via ByteTrack Pass-2 low-conf rescue
    screen_contaminated: bool = False  # crease goalie box overlapped by foreground screen
    cage_clamped: bool = False  # behind-net / goal-cage downward vertical bbox stretch clamped
    orig_bbox: tuple[float, float, float, float] | None = None  # original bbox before cage clamp
    detection: dict | None = field(default=None, repr=False)  # source payload det (passthrough)


@dataclass
class RinkTrack:
    track_id: int
    obs: list[TrackFrameObs] = field(default_factory=list)
    exited: bool = False  # ended by leaving the rink/frame (not a coast timeout)

    @property
    def start_index(self) -> int:
        return self.obs[0].frame_index

    @property
    def end_index(self) -> int:
        return self.obs[-1].frame_index

    @property
    def real_obs(self) -> list[TrackFrameObs]:
        return [o for o in self.obs if not o.interpolated]

    def team_vote(self) -> str | None:
        votes: dict[str, float] = {}
        for o in self.real_obs:
            if o.team:
                votes[o.team] = votes.get(o.team, 0.0) + (o.team_conf or 1.0)
        return max(votes, key=votes.get) if votes else None

    def confident_team(self, conf_thr: float, min_votes: int) -> str | None:
        """The track's established team (home/away): the majority of its confident
        real obs, or None if too few confident votes or no clear majority. Mirrors
        ``_team_runs``' confident-vote idiom; used by team-aware association."""
        votes: dict[str, int] = {}
        for o in self.real_obs:
            if o.team in ("home", "away") and (o.team_conf or 0.0) >= conf_thr:
                votes[o.team] = votes.get(o.team, 0) + 1
        total = sum(votes.values())
        if total < min_votes:
            return None
        team = max(votes, key=votes.get)
        return team if votes[team] >= 0.75 * total else None

    def confident_role(self, conf_thr: float, min_votes: int) -> str | None:
        """The track's established role (``player`` vs ``nonplayer``), valid even
        in blind colour-vs-colour games where home/away are indistinguishable."""
        n_player = 0
        n_nonplayer = 0
        for o in self.real_obs:
            if (o.team_conf or 0.0) < conf_thr:
                continue
            role = _det_role(o.team)
            if role == "player":
                n_player += 1
            elif role == "nonplayer":
                n_nonplayer += 1
        total = n_player + n_nonplayer
        if total < min_votes:
            return None
        if n_player >= 0.75 * total:
            return "player"
        if n_nonplayer >= 0.75 * total:
            return "nonplayer"
        return None


# --------------------------------------------------------------------------- #
# Constant-velocity Kalman in rink coordinates (association gating).
# State is [x, y, vx, vy]; the two axes are independent CV models sharing one
# 4x4 for convenience. This is a causal filter — it must run forward to build
# associations before the batch smoother (Stage C) can be applied.
# --------------------------------------------------------------------------- #
class _RinkKalman:
    def __init__(self, x: float, y: float, sigma0: float, q: float) -> None:
        self.m = np.array([x, y, 0.0, 0.0], dtype=float)
        self.P = np.diag([sigma0**2, sigma0**2, (10.0 * sigma0) ** 2, (10.0 * sigma0) ** 2])
        self.q = float(q)
        self.t: float | None = None  # time of last predict

    def predict(self, dt: float) -> None:
        if dt <= 0:
            return
        F = np.eye(4)
        F[0, 2] = F[1, 3] = dt
        self.m = F @ self.m
        q11, q12, q22 = self.q * dt**3 / 3.0, self.q * dt**2 / 2.0, self.q * dt
        Q = np.zeros((4, 4))
        for a in (0, 1):
            Q[a, a] = q11
            Q[a, a + 2] = Q[a + 2, a] = q12
            Q[a + 2, a + 2] = q22
        self.P = F @ self.P @ F.T + Q

    def innovation(self, z: np.ndarray, r_var: float) -> tuple[np.ndarray, np.ndarray]:
        H = np.zeros((2, 4))
        H[0, 0] = H[1, 1] = 1.0
        y = z - H @ self.m
        S = H @ self.P @ H.T + np.diag([r_var, r_var])
        return y, S

    @staticmethod
    def maha2(y: np.ndarray, S: np.ndarray) -> float:
        return float(y @ np.linalg.solve(S, y))

    def update(self, z: np.ndarray, r_var: float) -> None:
        H = np.zeros((2, 4))
        H[0, 0] = H[1, 1] = 1.0
        y, S = self.innovation(z, r_var)
        K = self.P @ H.T @ np.linalg.inv(S)
        self.m = self.m + K @ y
        self.P = (np.eye(4) - K @ H) @ self.P

    @property
    def pos(self) -> np.ndarray:
        return self.m[:2]


class _Active:
    def __init__(
        self,
        track: RinkTrack,
        kalman: _RinkKalman,
        role_conf_thr: float = 0.60,
        team_conf_thr: float = 0.60,
    ) -> None:
        self.track = track
        self.kf = kalman
        self.misses = 0
        self.hits = len(track.real_obs)
        self.consec_low_conf = 0
        self.pending: list[TrackFrameObs] = []  # coasted frames, confirmed on re-match
        self.ambiguous_since: float | None = None
        self._role_conf_thr = role_conf_thr
        self._role_player = 0
        self._role_nonplayer = 0
        self._team_conf_thr = team_conf_thr
        self._team_home = 0
        self._team_away = 0
        for o in track.real_obs:
            self.record_role_obs(o.team, o.team_conf)
            self.record_team_obs(o.team, o.team_conf)

    def record_role_obs(self, team: str | None, team_conf: float | None) -> None:
        if (team_conf or 0.0) < self._role_conf_thr:
            return
        role = _det_role(team)
        if role == "player":
            self._role_player += 1
        elif role == "nonplayer":
            self._role_nonplayer += 1

    def record_team_obs(self, team: str | None, team_conf: float | None) -> None:
        if (team_conf or 0.0) < self._team_conf_thr:
            return
        if team == "home":
            self._team_home += 1
        elif team == "away":
            self._team_away += 1

    def confident_role(self, min_votes: int) -> str | None:
        total = self._role_player + self._role_nonplayer
        if total < min_votes:
            return None
        if self._role_player >= 0.75 * total:
            return "player"
        if self._role_nonplayer >= 0.75 * total:
            return "nonplayer"
        return None

    def confident_team(self, min_votes: int) -> str | None:
        total = self._team_home + self._team_away
        if total < min_votes:
            return None
        if self._team_home >= 0.75 * total:
            return "home"
        if self._team_away >= 0.75 * total:
            return "away"
        return None

    @property
    def last_real(self) -> TrackFrameObs:
        return self.track.real_obs[-1]


def _iou(a, b) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1, ix2, iy2 = max(ax1, bx1), max(ay1, by1), min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)
    return inter / max(area_a + area_b - inter, 1e-9)


def _det_role(team: str | None) -> str | None:
    """Map a per-detection label to ``player`` (home/away) or ``nonplayer`` (ref/not_on_rink)."""
    if team in ("home", "away"):
        return "player"
    if team in ("ref", "not_on_rink", "not_on_ice"):
        return "nonplayer"
    return None


def _nonplayer_assoc_veto(
    track_role: str | None,
    det: dict,
    cfg: TrackerConfig,
    *,
    last_obs: TrackFrameObs | None = None,
    dt_real: float = 0.0,
    dist_in: float | None = None,
    iou: float | None = None,
) -> tuple[bool, float]:
    """Role-mismatch guard between established player (home/away) and non-player
    (ref/not_on_rink) tracks/detections. Returns ``(hard_veto, extra_cost)``.

    Hard-vetoes confident cross-role associations whenever the match involves an
    occlusion/gap, spatial jump, low box overlap, or sustained wrong-role obs
    (eliminating ref-box hijacking during occlusion without fracturing a real
    skater track on a single moderate-conf on-trajectory npclf flicker).
    """
    if not cfg.nonplayer_assoc_guard or track_role is None:
        return False, 0.0
    det_role = _det_role(det.get("team"))
    if det_role is None or det_role == track_role:
        return False, 0.0
    if float(det.get("team_conf") or 0.0) < cfg.nonplayer_assoc_min_det_conf:
        return False, 0.0
    if last_obs is None:
        return True, 0.0
    last_role = _det_role(last_obs.team)
    is_discontinuous = (
        dt_real > cfg.nonplayer_assoc_hard_dt_sec
        or (dist_in is not None and dist_in >= cfg.nonplayer_assoc_hard_dist_in)
        or (iou is not None and iou < cfg.nonplayer_assoc_hard_iou)
        or (last_role is not None and last_role != track_role)
    )
    if is_discontinuous:
        return True, 0.0
    return False, cfg.nonplayer_assoc_soft_penalty


def _cross_team_assoc_veto(
    track_team: str | None,
    det: dict,
    cfg: TrackerConfig,
    *,
    last_obs: TrackFrameObs | None = None,
    dt_real: float = 0.0,
    dist_in: float | None = None,
    iou: float | None = None,
    team_signal_reliable: bool = True,
) -> tuple[bool, float]:
    """Self-gated home<->away collision association guard.

    Returns ``(hard_veto, extra_cost)``. Inactive unless ``team_signal_reliable``
    is True (preventing any disruption on blind color-vs-color segments before
    jersey-color calibration).

    Hard-vetoes confident opposing-team associations when the transition is
    discontinuous (occlusion gap, spatial jump, or low box overlap). On
    continuous high-IoU frames, applies a strong soft penalty so Hungarian
    matching keeps colliding skaters on their own jerseys while never
    fracturing an isolated smooth skater or white-pad goalie experiencing a
    brief classifier flicker.
    """
    if not cfg.cross_team_assoc_guard or not team_signal_reliable:
        return False, 0.0
    if track_team not in ("home", "away"):
        return False, 0.0
    det_team = det.get("team")
    if det_team not in ("home", "away") or det_team == track_team:
        return False, 0.0
    if float(det.get("team_conf") or 0.0) < cfg.cross_team_assoc_min_det_conf:
        return False, 0.0
    if last_obs is None:
        return True, 0.0
    is_discontinuous = (
        dt_real > cfg.cross_team_assoc_hard_dt_sec
        or (dist_in is not None and dist_in >= cfg.cross_team_assoc_hard_dist_in)
        or (iou is not None and iou < cfg.cross_team_assoc_hard_iou)
    )
    if is_discontinuous:
        return True, 0.0
    return False, cfg.cross_team_assoc_soft_penalty


def _team_conflict_penalty(track_team: str | None, det: dict, cfg: TrackerConfig) -> float:
    """Penalty added to a (track, det) association cost when the track's confident
    team disagrees with the detection's confident team (both home/away). 0 unless
    the lever is armed and both sides are confident and opposed."""
    if cfg.team_assoc_penalty <= 0.0 or track_team is None:
        return 0.0
    det_team = det.get("team")
    if det_team not in ("home", "away") or det_team == track_team:
        return 0.0
    if (det.get("team_conf") or 0.0) < cfg.team_assoc_min_det_conf:
        return 0.0
    return cfg.team_assoc_penalty


def _inside_rink(pos: np.ndarray, margin: float, *, far_y_margin: float | None = None) -> bool:
    y_min = -margin if far_y_margin is None else -far_y_margin
    return (-margin <= pos[0] <= RINK_LENGTH_IN + margin) and (y_min <= pos[1] <= RINK_WIDTH_IN + margin)


def _left_image_sideways(pos: np.ndarray, h_rink_to_image: np.ndarray, frame_size: tuple[int, int], margin_frac: float) -> bool:
    """True if the predicted footpoint is off the frame left/right/top (not bottom)."""
    width, height = frame_size
    uv = apply_homography_points(h_rink_to_image, pos.reshape(1, 2))[0]
    mx, my = margin_frac * width, margin_frac * height
    return uv[0] < -mx or uv[0] > width + mx or uv[1] < -my  # bottom clip is not an exit


def _cam_3d_context(cam: CameraParams, width: int, height: int) -> tuple[np.ndarray, np.ndarray, float]:
    """Precompute pinhole projection context (KR, KRC, z_up) for fast scalar 3D height checks."""
    from deephockeyvision.rink.projection import intrinsics_from_fov, look_at_rotation

    K = intrinsics_from_fov(cam.fov_deg, width, height)
    R = look_at_rotation(cam.center, cam.target, roll_deg=cam.roll_deg)
    C = np.asarray(cam.center, dtype=float)
    KR = K @ R
    KRC = KR @ C
    z_up = -72.0 if C[2] < 0.0 else 72.0
    return KR, KRC, z_up


def is_giant_goal_cage_box(
    bbox: tuple[float, float, float, float] | list[float],
    x_in: float,
    y_in: float,
    cam: CameraParams | None,
    width: int,
    height: int,
    *,
    frame_median_h: float | None = None,
    min_h3d_in: float = 95.0,
    min_med_ratio: float = 1.38,
    min_w_med_ratio: float = 0.70,
    min_w3d_in: float = 48.0,
    cam_ctx: tuple[np.ndarray, np.ndarray, float] | None = None,
) -> bool:
    """True when a detection sitting on/behind a goal cage spans the wide cage at impossible 3D size.

    Eliminates giant RT-DETR boxes wrapping the goal cage frame/netting (which project
    to the goal-line foot and imply >=95 in / ~8+ ft tall AND >=48 in wide while exceeding
    1.38x height / 0.70x width relative to the frame's median skater height). Narrower
    single-player vertical stretches behind the net are intentionally preserved so the
    tracker's downward stretch clamp can keep the goalie/skater track continuous.
    """
    if not ((70.0 <= x_in <= 152.0 or 2248.0 <= x_in <= 2330.0) and 455.0 <= y_in <= 575.0):
        return False
    bw = float(bbox[2]) - float(bbox[0])
    bh = float(bbox[3]) - float(bbox[1])
    if bh <= 0.0 or bw <= 0.0:
        return False
    if frame_median_h is not None and frame_median_h > 0.0:
        if bh < min_med_ratio * frame_median_h or bw < min_w_med_ratio * frame_median_h:
            return False
    if cam_ctx is None:
        if cam is None:
            return False
        cam_ctx = _cam_3d_context(cam, width, height)
    KR, KRC, z_up = cam_ctx
    p0_y = KR[1, 0] * x_in + KR[1, 1] * y_in - KRC[1]
    p0_z = KR[2, 0] * x_in + KR[2, 1] * y_in - KRC[2]
    p1_y = p0_y + KR[1, 2] * z_up
    p1_z = p0_z + KR[2, 2] * z_up
    if abs(p0_z) < 1e-6 or abs(p1_z) < 1e-6:
        return False
    px_per_72 = abs((p0_y / p0_z) - (p1_y / p1_z))
    if px_per_72 < 5.0:
        return False
    h3d = 72.0 * bh / px_per_72
    w3d = 72.0 * bw / px_per_72
    return h3d >= min_h3d_in and w3d >= min_w3d_in


def _extract_frame_detections(
    frame: dict,
    h_image_to_rink: np.ndarray,
    width: int,
    height: int,
    dedup_cfg: DedupConfig,
    noise_cfg: MeasurementNoiseConfig,
    on_surface_margin_in: float = 180.0,
    *,
    far_y_margin_in: float | None = None,
    far_bench_x_bounds: tuple[float, float] | None = None,
    far_bench_model_y_cap_in: float = 66.0,
    cam: CameraParams | None = None,
    filter_giant_goal_cage: bool = False,
    goal_cage_giant_min_h3d_in: float = 95.0,
    goal_cage_giant_min_med_ratio: float = 1.38,
) -> list[dict]:
    """Payload players -> deduped detections with a rink point, sigma, and flags."""
    players = frame.get("players", [])
    if not players:
        return []
    if filter_giant_goal_cage and cam is not None:
        hs = sorted(float(p["bbox"][3]) - float(p["bbox"][1]) for p in players if p.get("bbox") and len(p["bbox"]) == 4)
        n_hs = len(hs)
        med_h = (0.5 * (hs[n_hs // 2 - 1] + hs[n_hs // 2]) if n_hs % 2 == 0 else hs[n_hs // 2]) if n_hs >= 3 else None
        h_thr = (goal_cage_giant_min_med_ratio * med_h) if med_h is not None else 0.0
        if hs and hs[-1] >= h_thr:
            h00, h01, h02 = float(h_image_to_rink[0, 0]), float(h_image_to_rink[0, 1]), float(h_image_to_rink[0, 2])
            h10, h11, h12 = float(h_image_to_rink[1, 0]), float(h_image_to_rink[1, 1]), float(h_image_to_rink[1, 2])
            h20, h21, h22 = float(h_image_to_rink[2, 0]), float(h_image_to_rink[2, 1]), float(h_image_to_rink[2, 2])
            cam_ctx = None
            rejected_idxs: set[int] | None = None
            for idx_p, p in enumerate(players):
                b = p.get("bbox")
                if b is not None and len(b) == 4:
                    bh = float(b[3]) - float(b[1])
                    if bh >= h_thr:
                        u_pt = float(p.get("u_model", p["u"]))
                        v_pt = float(p.get("v_model", p["v"]))
                        w_h = h20 * u_pt + h21 * v_pt + h22
                        if abs(w_h) < 1e-12:
                            w_h = 1e-12
                        rx = (h00 * u_pt + h01 * v_pt + h02) / w_h
                        ry = (h10 * u_pt + h11 * v_pt + h12) / w_h
                        if (70.0 <= rx <= 152.0 or 2248.0 <= rx <= 2330.0) and 455.0 <= ry <= 575.0:
                            if cam_ctx is None:
                                cam_ctx = _cam_3d_context(cam, width, height)
                            if is_giant_goal_cage_box(
                                b,
                                rx,
                                ry,
                                cam,
                                width,
                                height,
                                frame_median_h=med_h,
                                min_h3d_in=goal_cage_giant_min_h3d_in,
                                min_med_ratio=goal_cage_giant_min_med_ratio,
                                cam_ctx=cam_ctx,
                            ):
                                if rejected_idxs is None:
                                    rejected_idxs = set()
                                rejected_idxs.add(idx_p)
            if rejected_idxs is not None:
                players = [p for idx_p, p in enumerate(players) if idx_p not in rejected_idxs]
                if not players:
                    return []
    deduped = dedup_frame(players, dedup_cfg)
    boxes = [d["bbox"] for d in deduped]
    y_min = -on_surface_margin_in if far_y_margin_in is None else -far_y_margin_in
    out: list[dict] = []
    for i, d in enumerate(deduped):
        overlap = any(j != i and _iou(d["bbox"], boxes[j]) > 0.1 for j in range(len(boxes)))
        x1, y1, x2, y2 = d["bbox"]
        border, bottom_clipped = _box_flags(d, width, height, noise_cfg)
        sigma = measurement_sigma_in(d, h_image_to_rink, width, height, overlap=overlap, config=noise_cfg)
        # Reproject the best pixel footpoint through THIS (smoothed) camera so
        # the rink measurement is consistent with the camera being tracked: the
        # XY-model point when present (fixes the ~shoulder-pad footpoint
        # bias, p50 13.7 vs 15.5 in), else the raw bbox-bottom footpoint.
        u_raw = float(d["u"])
        v_raw = float(d["v"])
        u_pt = float(d.get("u_model", u_raw))
        v_pt = float(d.get("v_model", v_raw))
        xy = apply_homography_points(h_image_to_rink, np.array([[u_pt, v_pt]]))[0]
        m = on_surface_margin_in
        if not (-m <= xy[0] <= RINK_LENGTH_IN + m and y_min <= xy[1] <= RINK_WIDTH_IN + m):
            continue  # off-surface: garbage camera/detection or behind far boards
        y_raw_val: float | None = None
        if far_y_margin_in is not None and xy[1] < far_bench_model_y_cap_in:
            if u_pt != u_raw or v_pt != v_raw:
                xy_raw = apply_homography_points(h_image_to_rink, np.array([[u_raw, v_raw]]))[0]
            else:
                xy_raw = xy
            y_raw_val = float(xy_raw[1])
            if (
                far_bench_x_bounds is not None
                and y_raw_val < -far_y_margin_in
                and far_bench_x_bounds[0] <= xy_raw[0] <= far_bench_x_bounds[1]
            ):
                continue  # dasher-occluded bench player inside far-bench corridor
        out.append(
            {
                "x": float(xy[0]),
                "y": float(xy[1]),
                "y_raw": y_raw_val,
                "sigma_in": sigma,
                "bbox": tuple(float(v) for v in d["bbox"]),
                "u": float(d["u"]),
                "v": float(d["v"]),
                "conf": d.get("conf"),
                "team": d.get("team"),
                "team_conf": d.get("team_conf"),
                "border": border,
                "bottom_clipped": bottom_clipped,
                "overlap": overlap,
                "dup_count": int(d.get("dup_count", 1)),
                "area": (x2 - x1) * (y2 - y1),
                "source": d,
            }
        )
    return out


def _is_crease_anchored(track: RinkTrack, last: TrackFrameObs) -> bool:
    """True when ``track`` is a stationary crease-bound goalie track."""
    in_left = 80.0 <= last.x <= 280.0
    in_right = 2120.0 <= last.x <= 2320.0
    if not ((in_left or in_right) and 360.0 <= last.y <= 660.0):
        return False
    reals = track.real_obs
    if len(reals) < 3:
        return False
    recent = reals[-10:]
    xs = np.asarray([o.x for o in recent], dtype=float)
    ys = np.asarray([o.y for o in recent], dtype=float)
    mx, my = float(np.median(xs)), float(np.median(ys))
    if not (360.0 <= my <= 660.0):
        return False
    if in_left and not (80.0 <= mx <= 280.0):
        return False
    if in_right and not (2120.0 <= mx <= 2320.0):
        return False
    return float(np.hypot(xs.std(), ys.std())) <= 45.0


def _last_n_real_obs(track: RinkTrack, n: int) -> list[TrackFrameObs]:
    """Return up to the last ``n`` non-interpolated observations without copying all of ``track.obs``."""
    out: list[TrackFrameObs] = []
    for o in reversed(track.obs):
        if not o.interpolated:
            out.append(o)
            if len(out) >= n:
                break
    out.reverse()
    return out


def _median_small(vals: list[float]) -> float:
    s = sorted(vals)
    n = len(s)
    mid = n // 2
    return 0.5 * (s[mid - 1] + s[mid]) if n % 2 == 0 else s[mid]


def _is_strict_crease_anchored(
    track: RinkTrack,
    last: TrackFrameObs,
    kf_vel: np.ndarray,
) -> tuple[bool, float, float, float]:
    """Strict crease-anchored goalie predicate: ``(is_strict, med_x, med_y, med_h)``.

    Rejects fast-moving defensemen/forwards transiently skating through the crease
    by requiring sustained crease residency over the last ~2 s and low net/Kalman
    speed. Fast O(1) early-out for non-crease tracks (zero full-track list copy).
    """
    in_left = 80.0 <= last.x <= 280.0
    in_right = 2120.0 <= last.x <= 2320.0
    if not ((in_left or in_right) and 360.0 <= last.y <= 660.0):
        return False, 0.0, 0.0, 0.0
    vx = float(kf_vel[0])
    vy = float(kf_vel[1])
    if vx * vx + vy * vy > 9025.0:  # 95.0**2
        return False, 0.0, 0.0, 0.0
    hist = _last_n_real_obs(track, 30)
    if len(hist) < 4:
        return False, 0.0, 0.0, 0.0
    if in_left:
        in_ext = sum(1 for o in hist if o.x <= 320.0 and 330.0 <= o.y <= 690.0)
    else:
        in_ext = sum(1 for o in hist if o.x >= 2080.0 and 330.0 <= o.y <= 690.0)
    if in_ext < 0.75 * len(hist):
        return False, 0.0, 0.0, 0.0
    recent = hist[-20:]
    xs = [o.x for o in recent]
    ys = [o.y for o in recent]
    mx = _median_small(xs)
    my = _median_small(ys)
    if not (360.0 <= my <= 660.0):
        return False, 0.0, 0.0, 0.0
    if in_left and not (80.0 <= mx <= 280.0):
        return False, 0.0, 0.0, 0.0
    if in_right and not (2120.0 <= mx <= 2320.0):
        return False, 0.0, 0.0, 0.0
    nr = float(len(xs))
    mean_x = sum(xs) / nr
    mean_y = sum(ys) / nr
    var_xy = (sum((x - mean_x) ** 2 for x in xs) + sum((y - mean_y) ** 2 for y in ys)) / nr
    if var_xy > 1444.0:  # 38.0**2
        return False, 0.0, 0.0, 0.0
    dt_span = max(recent[-1].video_time_sec - recent[0].video_time_sec, 0.20)
    dx_net = xs[-1] - xs[0]
    dy_net = ys[-1] - ys[0]
    if (dx_net * dx_net + dy_net * dy_net) > (85.0 * dt_span) ** 2:
        return False, 0.0, 0.0, 0.0
    med_h = _median_small([max(o.bbox[3] - o.bbox[1], 1.0) for o in recent[-5:]])
    return True, mx, my, med_h


def _motion_shifted_bbox(
    last: TrackFrameObs,
    pred_xy: np.ndarray,
    h_rink_to_image: np.ndarray,
    max_shift_px: float = 120.0,
) -> tuple[float, float, float, float]:
    """Translate ``last.bbox`` by the predicted image-plane motion ``last -> pred_xy`` (scalar fast path)."""
    h00, h01, h02 = float(h_rink_to_image[0, 0]), float(h_rink_to_image[0, 1]), float(h_rink_to_image[0, 2])
    h10, h11, h12 = float(h_rink_to_image[1, 0]), float(h_rink_to_image[1, 1]), float(h_rink_to_image[1, 2])
    h20, h21, h22 = float(h_rink_to_image[2, 0]), float(h_rink_to_image[2, 1]), float(h_rink_to_image[2, 2])
    lx, ly = last.x, last.y
    w0 = h20 * lx + h21 * ly + h22
    if abs(w0) < 1e-12:
        w0 = 1e-12
    u0 = (h00 * lx + h01 * ly + h02) / w0
    v0 = (h10 * lx + h11 * ly + h12) / w0
    px, py = float(pred_xy[0]), float(pred_xy[1])
    w1 = h20 * px + h21 * py + h22
    if abs(w1) < 1e-12:
        w1 = 1e-12
    u1 = (h00 * px + h01 * py + h02) / w1
    v1 = (h10 * px + h11 * py + h12) / w1
    du = u1 - u0
    dv = v1 - v0
    norm2 = du * du + dv * dv
    if norm2 > max_shift_px * max_shift_px:
        scale = max_shift_px / (norm2**0.5)
        du *= scale
        dv *= scale
    x1, y1, x2, y2 = last.bbox
    return (x1 + du, y1 + dv, x2 + du, y2 + dv)


def _det_has_opposing_screen(
    det_idx: int,
    detections: list[dict],
    det_team: str | None,
    min_iou: float,
) -> bool:
    """True when another confident primary detection of ``det_team`` overlaps ``detections[det_idx]``."""
    if det_team not in ("home", "away"):
        return False
    box = detections[det_idx]["bbox"]
    for j, other in enumerate(detections):
        if j == det_idx:
            continue
        if other.get("team") == det_team and float(other.get("team_conf") or 0.0) >= 0.75:
            if _iou(box, other["bbox"]) >= min_iou:
                return True
    return False


def _box_ioa(inner: tuple[float, float, float, float], outer: tuple[float, float, float, float]) -> float:
    ix1, iy1 = max(inner[0], outer[0]), max(inner[1], outer[1])
    ix2, iy2 = min(inner[2], outer[2]), min(inner[3], outer[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    area = max((inner[2] - inner[0]) * (inner[3] - inner[1]), 1e-9)
    return inter / area


def _extract_low_conf_detections(
    low_conf_raw: list,
    primary_dets: list[dict],
    h_image_to_rink: np.ndarray,
    width: int,
    height: int,
    cfg: TrackerConfig,
) -> list[dict]:
    """Project raw ``[low_conf_min_conf, 0.50)`` boxes into rink space for Pass-2b rescue.

    Accepts both compact 5-element ``[x1, y1, x2, y2, conf]`` arrays and legacy
    ``{"bbox": [...], "conf": ...}`` dicts. Uses a single batched homography
    projection per frame and computes measurement sigma only for on-rink survivors.
    """
    if not low_conf_raw:
        return []
    min_conf = float(cfg.low_conf_min_conf)
    dup_iou = float(cfg.low_conf_primary_dup_iou)
    primary_boxes = [d["bbox"] for d in primary_dets]
    cands: list[tuple[float, float, float, float, float, float, float]] = []
    for raw in low_conf_raw:
        if isinstance(raw, dict):
            conf_val = raw.get("conf")
            if conf_val is None:
                continue
            conf = float(conf_val)
            if conf < min_conf:
                continue
            bbox_raw = raw.get("bbox")
            if not bbox_raw or len(bbox_raw) != 4:
                continue
            x1, y1, x2, y2 = float(bbox_raw[0]), float(bbox_raw[1]), float(bbox_raw[2]), float(bbox_raw[3])
        else:
            if len(raw) < 5:
                continue
            conf = float(raw[4])
            if conf < min_conf:
                continue
            x1, y1, x2, y2 = float(raw[0]), float(raw[1]), float(raw[2]), float(raw[3])
        if x2 <= x1 or y2 <= y1:
            continue
        box = (x1, y1, x2, y2)
        if primary_boxes and any(_iou(box, pb) >= dup_iou for pb in primary_boxes):
            continue
        cands.append((x1, y1, x2, y2, conf, 0.5 * (x1 + x2), y2))
    if not cands:
        return []

    uv_arr = np.array([(c[5], c[6]) for c in cands], dtype=np.float64)
    xy_arr = apply_homography_points(h_image_to_rink, uv_arr)

    m = float(cfg.low_conf_surface_margin_in)
    y_min = -float(cfg.far_boards_margin_in) if cfg.far_bench_guard else -m
    x_max = RINK_LENGTH_IN + m
    y_max = RINK_WIDTH_IN + m
    noise_cfg = MeasurementNoiseConfig(base_pixel_std=RAW_ROWS_PIXEL_STD)
    out: list[dict] = []
    for idx, (x1, y1, x2, y2, conf, u, v) in enumerate(cands):
        rx = float(xy_arr[idx, 0])
        ry = float(xy_arr[idx, 1])
        if not (-m <= rx <= x_max and y_min <= ry <= y_max):
            continue
        box = (x1, y1, x2, y2)
        det_stub = {"bbox": [x1, y1, x2, y2], "u": u, "v": v, "conf": conf}
        border, bottom_clipped = _box_flags(det_stub, width, height, noise_cfg)
        overlap = any(_iou(box, pb) > 0.1 for pb in primary_boxes)
        sigma = measurement_sigma_in(det_stub, h_image_to_rink, width, height, overlap=overlap, config=noise_cfg)
        out.append(
            {
                "x": rx,
                "y": ry,
                "y_raw": ry,
                "sigma_in": sigma,
                "bbox": box,
                "u": u,
                "v": v,
                "conf": conf,
                "team": None,
                "team_conf": None,
                "border": border,
                "bottom_clipped": bottom_clipped,
                "overlap": overlap,
                "dup_count": 1,
                "area": (x2 - x1) * (y2 - y1),
                "source": det_stub,
            }
        )
    return out


class RinkTracker:
    """Online (causal) rink-coordinate tracker; :meth:`finish` returns tracks."""

    def __init__(self, config: TrackerConfig | None = None, *, team_signal_reliable: bool = True) -> None:
        self.cfg = (config or TrackerConfig()).resolve()
        self._team_signal_reliable = bool(team_signal_reliable)
        self._active: list[_Active] = []
        self._done: list[RinkTrack] = []
        self._next_id = 0

    def _spawn(self, det: dict, frame_index: int, t: float) -> _Active:
        obs = TrackFrameObs(
            frame_index=frame_index,
            video_time_sec=t,
            x=det["x"],
            y=det["y"],
            sigma_in=det["sigma_in"],
            bbox=det["bbox"],
            u=det["u"],
            v=det["v"],
            conf=det.get("conf"),
            team=det.get("team"),
            team_conf=det.get("team_conf"),
            border=det["border"],
            dup_count=det["dup_count"],
            y_raw=det.get("y_raw"),
            detection=det.get("source"),
        )
        track = RinkTrack(self._next_id, [obs])
        self._next_id += 1
        kf = _RinkKalman(det["x"], det["y"], max(det["sigma_in"], self.cfg.exit_margin_in / 4), self.cfg.q_in2_s3)
        kf.t = t
        return _Active(
            track,
            kf,
            role_conf_thr=self.cfg.nonplayer_assoc_track_conf,
            team_conf_thr=self.cfg.cross_team_assoc_track_conf,
        )

    def update(
        self,
        frame_index: int,
        t: float,
        detections: list[dict],
        h_rink_to_image: np.ndarray | None = None,
        frame_size: tuple[int, int] | None = None,
        *,
        low_conf_dets: list[dict] | None = None,
        low_conf_raw: list | None = None,
        h_image_to_rink: np.ndarray | None = None,
    ) -> None:
        cfg = self.cfg
        if cfg.camera_gap_expire:
            still_active: list[_Active] = []
            for a in self._active:
                if t - a.last_real.video_time_sec > cfg.max_coast_sec:
                    self._retire(a)
                else:
                    still_active.append(a)
            self._active = still_active
        for a in self._active:
            a.kf.predict(t - (a.kf.t if a.kf.t is not None else t))
            a.kf.t = t

        # Two-pass association: de-merged sibling points
        # are NOT ordinary measurements — at ~19 px head noise they contest
        # primary assignments in traffic and manufacture rival tracks
        # (fragments 2.25→3.05, dup_named 2× in the A/Bs). Pass 1 runs the
        # baseline association on primary detections ONLY (bit-identical
        # without --demerge); pass 2 offers siblings solely to tracks pass 1
        # left unmatched — coast rescue through a merge — and unclaimed
        # siblings are discarded.
        sibling_dets = [d for d in detections if (d.get("source") or {}).get("demerge_group") is not None]
        detections = [d for d in detections if (d.get("source") or {}).get("demerge_group") is None]

        median_area = float(np.median([d["area"] for d in detections])) if detections else 0.0

        # Gated (track, det) costs in rink Mahalanobis, IoU as a soft bonus.
        pairs: list[tuple[float, int, int]] = []
        per_det_costs: dict[int, list[tuple[float, int]]] = {j: [] for j in range(len(detections))}
        screen_contam_pairs: set[tuple[int, int]] = set()
        use_ct_guard = bool(cfg.cross_team_assoc_guard and self._team_signal_reliable)
        use_cc_guard = bool(cfg.crease_cage_track_guard)
        strict_crease_info: list[tuple[bool, float, float, float]] = []
        active_last_real: list[TrackFrameObs] = [a.last_real for a in self._active]
        if use_cc_guard:
            for ti_sc, a in enumerate(self._active):
                strict_crease_info.append(_is_strict_crease_anchored(a.track, active_last_real[ti_sc], a.kf.m[2:4]))
        for ti, a in enumerate(self._active):
            last = active_last_real[ti]
            track_team = (
                a.track.confident_team(cfg.team_assoc_track_conf, cfg.team_assoc_track_min_votes)
                if cfg.team_assoc_penalty > 0.0
                else None
            )
            ct_track_team = (
                a.confident_team(cfg.cross_team_assoc_track_min_votes)
                if use_ct_guard
                else None
            )
            track_role = (
                a.confident_role(cfg.nonplayer_assoc_track_min_votes)
                if cfg.nonplayer_assoc_guard
                else None
            )
            crease_anchored = (
                _is_crease_anchored(a.track, last)
                if (cfg.merged_crease_guard and ct_track_team in ("home", "away"))
                else False
            )
            is_sc, sc_mx, sc_my, sc_mh = strict_crease_info[ti] if use_cc_guard else (False, 0.0, 0.0, 0.0)
            shifted_box: tuple[float, float, float, float] | None = None
            if (
                use_cc_guard
                and not is_sc
                and track_role != "nonplayer"
                and h_rink_to_image is not None
                and a.hits >= 4
                and (last.x <= 420.0 or last.x >= 1980.0)
                and 240.0 <= last.y <= 780.0
                and (a.misses >= 1 or (float(a.kf.m[2]) ** 2 + float(a.kf.m[3]) ** 2) >= 3600.0)
            ):
                shifted_box = _motion_shifted_bbox(last, a.kf.pos, h_rink_to_image)
            for dj, det in enumerate(detections):
                z = np.array([det["x"], det["y"]])
                dt_real = t - last.video_time_sec
                dist = float(np.hypot(det["x"] - last.x, det["y"] - last.y)) if dt_real > 0 else 0.0
                if dt_real > 0:
                    # A blind coast may not end on a bottom-clipped detection
                    # (biased footpoint — see clipped_reacquire_max_coast_sec).
                    if det.get("bottom_clipped") and dt_real > cfg.clipped_reacquire_max_coast_sec:
                        continue
                    if cfg.long_coast_reacquire_sec > 0.0 and dt_real >= cfg.long_coast_reacquire_sec and float(det.get("conf") or 0.0) < cfg.long_coast_reacquire_min_conf:
                        continue
                    noise_allow = min(
                        cfg.speed_gate_noise_mult * (last.sigma_in + det["sigma_in"]),
                        cfg.speed_gate_noise_cap_in,
                    )
                    if dist > cfg.max_speed_in_s * dt_real + noise_allow:
                        continue
                box_iou = _iou(last.bbox, det["bbox"])
                np_veto, np_pen = _nonplayer_assoc_veto(
                    track_role, det, cfg, last_obs=last, dt_real=dt_real, dist_in=dist, iou=box_iou
                )
                if np_veto:
                    continue
                ct_veto, ct_pen = _cross_team_assoc_veto(
                    ct_track_team,
                    det,
                    cfg,
                    last_obs=last,
                    dt_real=dt_real,
                    dist_in=dist,
                    iou=box_iou,
                    team_signal_reliable=self._team_signal_reliable,
                )
                is_crease_screen = (
                    crease_anchored
                    and det.get("team") in ("home", "away")
                    and det.get("team") != ct_track_team
                    and box_iou >= cfg.crease_self_min_iou
                    and dist <= cfg.crease_self_max_dist_in
                    and dt_real <= cfg.crease_self_max_dt_sec
                    and _det_has_opposing_screen(dj, detections, det.get("team"), cfg.crease_screen_min_iou)
                )
                if ct_veto:
                    if is_crease_screen:
                        ct_veto = False
                        ct_pen = 2.0
                        screen_contam_pairs.add((ti, dj))
                    else:
                        continue
                elif is_crease_screen:
                    ct_pen = min(ct_pen, 2.0)
                    screen_contam_pairs.add((ti, dj))
                elif (
                    cfg.merged_crease_guard
                    and use_ct_guard
                    and ct_track_team in ("home", "away")
                    and det.get("team") in ("home", "away")
                    and det.get("team") != ct_track_team
                    and cfg.soft_cross_team_min_conf <= float(det.get("team_conf") or 0.0) < cfg.cross_team_assoc_min_det_conf
                ):
                    ct_pen += cfg.soft_cross_team_penalty
                y, S = a.kf.innovation(z, det["sigma_in"] ** 2)
                d2 = _RinkKalman.maha2(y, S)
                if d2 > cfg.maha_gate:
                    continue
                iou_for_cost = box_iou
                cc_cost = 0.0
                if use_cc_guard:
                    in_crease_zone = (
                        (det["x"] <= 360.0 or det["x"] >= 2040.0) and 300.0 <= det["y"] <= 720.0
                    )
                    if shifted_box is not None and in_crease_zone:
                        iou_for_cost = _iou(shifted_box, det["bbox"])
                    if is_sc and sc_mh > 0.0:
                        det_h = max(det["bbox"][3] - det["bbox"][1], 1.0)
                        h_ratio = det_h / sc_mh
                        if h_ratio >= cfg.crease_goalie_height_pen_ratio and dist >= 15.0:
                            cc_cost += 2.0 * min(h_ratio - 1.25, 1.5)
                        elif (
                            a.misses >= 1
                            and float(np.hypot(det["x"] - sc_mx, det["y"] - sc_my)) <= 35.0
                            and 0.70 <= h_ratio <= 1.35
                        ):
                            cc_cost -= cfg.crease_goalie_retain_bonus
                cost = d2 - cfg.iou_cost_weight * iou_for_cost
                cost += _team_conflict_penalty(track_team, det, cfg) + np_pen + ct_pen + cc_cost
                pairs.append((cost, ti, dj))
                per_det_costs[dj].append((cost, ti))

        selected = _hungarian(pairs, len(self._active), len(detections))

        # Ambiguity: a detection contested by two tracks within a small cost
        # margin, or a box much larger than typical straddling >=2 predictions.
        ambiguous_tracks: set[int] = set()
        for dj, costs in per_det_costs.items():
            if len(costs) >= 2:
                costs.sort()
                if costs[1][0] - costs[0][0] <= cfg.ambiguous_margin:
                    ambiguous_tracks.update(ti for _, ti in costs[:2])
            det = detections[dj]
            if median_area > 0 and det["area"] >= cfg.merged_box_area_ratio * median_area:
                straddlers = [ti for c, ti in costs if c <= cfg.maha_gate]
                if len(straddlers) >= 2:
                    ambiguous_tracks.update(straddlers)

        matched_tracks: set[int] = set()
        matched_dets: set[int] = set()
        for ti, dj in selected:
            matched_tracks.add(ti)
            matched_dets.add(dj)
            a = self._active[ti]
            det = detections[dj]
            is_screen = (ti, dj) in screen_contam_pairs
            prev_last = active_last_real[ti]
            obs_x = float(det["x"])
            obs_y = float(det["y"])
            obs_sigma = float(det["sigma_in"])
            obs_bbox = det["bbox"]
            obs_u = float(det["u"])
            obs_v = float(det["v"])
            cage_clamped = False
            orig_bbox: tuple[float, float, float, float] | None = None
            if use_cc_guard and h_image_to_rink is not None:
                dt_m = t - prev_last.video_time_sec
                near_cage_prev = (
                    (prev_last.x <= 260.0 or prev_last.x >= 2140.0)
                    and 340.0 <= prev_last.y <= 680.0
                )
                if near_cage_prev and 0.0 < dt_m <= cfg.goal_cage_stretch_max_dt_sec:
                    det_x1, det_y1, det_x2, det_y2 = det["bbox"]
                    det_h = max(det_y2 - det_y1, 1.0)
                    ref_obs = _last_n_real_obs(a.track, 3)
                    h_ref = _median_small([max(o.bbox[3] - o.bbox[1], 1.0) for o in ref_obs])
                    raw_dist = float(np.hypot(obs_x - prev_last.x, obs_y - prev_last.y))
                    crossed_gl = (
                        (prev_last.x > 2268.0 and obs_x <= 2280.0)
                        or (prev_last.x < 132.0 and obs_x >= 120.0)
                    )
                    in_cage_foot = (
                        (70.0 <= obs_x <= 210.0 or 2190.0 <= obs_x <= 2330.0)
                        and 420.0 <= obs_y <= 600.0
                    )
                    if (
                        h_ref > 0.0
                        and (det_h / h_ref) >= cfg.goal_cage_stretch_min_ratio
                        and (det_y2 - prev_last.bbox[3]) >= cfg.goal_cage_stretch_min_dy2_px
                        and abs(det_y1 - prev_last.bbox[1]) <= cfg.goal_cage_stretch_max_dy1_px
                        and det_y1 >= prev_last.bbox[1] - 12.0
                        and raw_dist >= cfg.goal_cage_stretch_min_jump_in
                        and (crossed_gl or in_cage_foot)
                    ):
                        u_cl = 0.5 * (det_x1 + det_x2)
                        v_cl = det_y1 + h_ref
                        xy_cl = apply_homography_points(h_image_to_rink, np.array([[u_cl, v_cl]], dtype=float))[0]
                        cl_dist = float(np.hypot(float(xy_cl[0]) - prev_last.x, float(xy_cl[1]) - prev_last.y))
                        if cl_dist < 0.70 * raw_dist:
                            obs_x = float(xy_cl[0])
                            obs_y = float(xy_cl[1])
                            obs_sigma = obs_sigma * 2.0
                            orig_bbox = det["bbox"]
                            obs_bbox = (det_x1, det_y1, det_x2, v_cl)
                            obs_u = u_cl
                            obs_v = v_cl
                            cage_clamped = True
            a.track.obs.extend(a.pending)  # re-match confirms coasted frames
            a.pending.clear()
            a.misses = 0
            a.hits += 1
            a.consec_low_conf = 0
            a.kf.update(np.array([obs_x, obs_y]), obs_sigma**2)
            obs = TrackFrameObs(
                frame_index=frame_index,
                video_time_sec=t,
                x=obs_x,
                y=obs_y,
                sigma_in=obs_sigma,
                bbox=obs_bbox,
                u=obs_u,
                v=obs_v,
                conf=det.get("conf"),
                team=None if is_screen else det.get("team"),
                team_conf=0.0 if is_screen else det.get("team_conf"),
                border=det["border"],
                ambiguous=ti in ambiguous_tracks,
                dup_count=det["dup_count"],
                y_raw=det.get("y_raw"),
                screen_contaminated=is_screen,
                cage_clamped=cage_clamped,
                orig_bbox=orig_bbox,
                detection=det.get("source"),
            )
            a.track.obs.append(obs)
            if not is_screen:
                a.record_role_obs(obs.team, obs.team_conf)
                a.record_team_obs(obs.team, obs.team_conf)
            self._maybe_split(a, ti in ambiguous_tracks, t, det, frame_index)

        # Pass 2: siblings rescue unmatched tracks only (same gates as pass 1).
        if sibling_dets:
            pairs2: list[tuple[float, int, int]] = []
            for ti, a in enumerate(self._active):
                if ti in matched_tracks:
                    continue
                last = a.last_real
                ct_track_team = (
                    a.confident_team(cfg.cross_team_assoc_track_min_votes)
                    if use_ct_guard
                    else None
                )
                track_role = (
                    a.confident_role(cfg.nonplayer_assoc_track_min_votes)
                    if cfg.nonplayer_assoc_guard
                    else None
                )
                for sj, det in enumerate(sibling_dets):
                    z = np.array([det["x"], det["y"]])
                    dt_real = t - last.video_time_sec
                    dist = float(np.hypot(det["x"] - last.x, det["y"] - last.y)) if dt_real > 0 else 0.0
                    if dt_real > 0:
                        if det.get("bottom_clipped") and dt_real > cfg.clipped_reacquire_max_coast_sec:
                            continue
                        if cfg.long_coast_reacquire_sec > 0.0 and dt_real >= cfg.long_coast_reacquire_sec and float(det.get("conf") or 0.0) < cfg.long_coast_reacquire_min_conf:
                            continue
                        noise_allow = min(
                            cfg.speed_gate_noise_mult * (last.sigma_in + det["sigma_in"]),
                            cfg.speed_gate_noise_cap_in,
                        )
                        if dist > cfg.max_speed_in_s * dt_real + noise_allow:
                            continue
                    box_iou = _iou(last.bbox, det["bbox"])
                    np_veto, np_pen = _nonplayer_assoc_veto(
                        track_role, det, cfg, last_obs=last, dt_real=dt_real, dist_in=dist, iou=box_iou
                    )
                    if np_veto:
                        continue
                    ct_veto, ct_pen = _cross_team_assoc_veto(
                        ct_track_team,
                        det,
                        cfg,
                        last_obs=last,
                        dt_real=dt_real,
                        dist_in=dist,
                        iou=box_iou,
                        team_signal_reliable=self._team_signal_reliable,
                    )
                    if ct_veto:
                        continue
                    y, S = a.kf.innovation(z, det["sigma_in"] ** 2)
                    d2 = _RinkKalman.maha2(y, S)
                    if d2 > cfg.maha_gate:
                        continue
                    pairs2.append((d2 - cfg.iou_cost_weight * box_iou + np_pen + ct_pen, ti, sj))
            for ti, sj in _hungarian(pairs2, len(self._active), len(sibling_dets)):
                a = self._active[ti]
                det = sibling_dets[sj]
                matched_tracks.add(ti)
                a.track.obs.extend(a.pending)
                a.pending.clear()
                a.misses = 0
                a.hits += 1
                a.consec_low_conf = 0
                a.kf.update(np.array([det["x"], det["y"]]), det["sigma_in"] ** 2)
                a.track.obs.append(
                    TrackFrameObs(
                        frame_index=frame_index,
                        video_time_sec=t,
                        x=det["x"],
                        y=det["y"],
                        sigma_in=det["sigma_in"],
                        bbox=det["bbox"],
                        u=det["u"],
                        v=det["v"],
                        conf=det.get("conf"),
                        team=det.get("team"),
                        team_conf=det.get("team_conf"),
                        border=det["border"],
                        ambiguous=False,
                        dup_count=det["dup_count"],
                        y_raw=det.get("y_raw"),
                        detection=det.get("source"),
                    )
                )
                a.record_role_obs(det.get("team"), det.get("team_conf"))
                a.record_team_obs(det.get("team"), det.get("team_conf"))

        # Pass 2b (ByteTrack low-confidence recovery): offer [0.25, 0.50) boxes
        # strictly to already-established unmatched skater tracks; unclaimed
        # low-conf boxes are discarded and never spawn new tracks.
        if cfg.low_conf_recovery and (low_conf_dets or (low_conf_raw and h_image_to_rink is not None and frame_size is not None)):
            eligible_lc: list[tuple[int, _Active, TrackFrameObs, float, float, float, str | None, float]] = []
            for ti, a in enumerate(self._active):
                if ti in matched_tracks:
                    continue
                if a.hits < cfg.low_conf_min_track_hits:
                    continue
                if a.consec_low_conf >= cfg.low_conf_max_consec:
                    continue
                if a.confident_role(cfg.nonplayer_assoc_track_min_votes) == "nonplayer":
                    continue
                t_vote = a.track.team_vote()
                if t_vote in ("ref", "not_on_rink", "not_on_ice"):
                    continue
                last = a.last_real
                dt_real = t - last.video_time_sec
                if dt_real <= 0.0 or dt_real > cfg.low_conf_max_coast_sec:
                    continue
                last_w = max(last.bbox[2] - last.bbox[0], 1.0)
                last_h = max(last.bbox[3] - last.bbox[1], 1.0)
                track_team = a.confident_team(cfg.cross_team_assoc_track_min_votes) or t_vote
                hard_step_cap = min(cfg.low_conf_max_step_dist_in, cfg.max_speed_in_s * dt_real + 24.0)
                eligible_lc.append((ti, a, last, dt_real, last_w, last_h, track_team, hard_step_cap))

            if eligible_lc and low_conf_dets is None and low_conf_raw and h_image_to_rink is not None and frame_size is not None:
                low_conf_dets = _extract_low_conf_detections(
                    low_conf_raw,
                    detections,
                    h_image_to_rink,
                    int(frame_size[0]),
                    int(frame_size[1]),
                    cfg,
                )

            if eligible_lc and low_conf_dets:
                matched_primary_info = [
                    (
                        detections[dj]["bbox"],
                        float(detections[dj]["area"]),
                        detections[dj].get("team"),
                        float(detections[dj]["x"]),
                        float(detections[dj]["y"]),
                    )
                    for dj in matched_dets
                ]
                use_s3_id_guard = bool(cfg.stage3_id_continuity_guard)
                active_ref_boxes: list[tuple[float, float, float, float]] = []
                if use_s3_id_guard:
                    for ra in self._active:
                        r_last = ra.last_real
                        if r_last is None or (t - r_last.video_time_sec) > 0.5:
                            continue
                        if ra.track.team_vote() == "ref" or r_last.team == "ref":
                            active_ref_boxes.append(r_last.bbox)
                pairs_lc: list[tuple[float, int, int]] = []
                for ti, a, last, dt_real, last_w, last_h, track_team, hard_step_cap in eligible_lc:
                    for lj, det in enumerate(low_conf_dets):
                        if det.get("bottom_clipped") and dt_real > cfg.clipped_reacquire_max_coast_sec:
                            continue
                        dist = float(np.hypot(det["x"] - last.x, det["y"] - last.y))
                        if dist > hard_step_cap:
                            continue
                        noise_allow = min(
                            cfg.speed_gate_noise_mult * (last.sigma_in + det["sigma_in"]),
                            cfg.speed_gate_noise_cap_in,
                        )
                        if dist > cfg.max_speed_in_s * dt_real + noise_allow:
                            continue
                        det_box = det["bbox"]
                        if active_ref_boxes and track_team != "ref":
                            if any(
                                _iou(det_box, rbox) >= cfg.low_conf_ref_block_iou
                                or _box_ioa(det_box, rbox) >= cfg.low_conf_ref_block_ioa
                                for rbox in active_ref_boxes
                            ):
                                continue
                        dw = max(det_box[2] - det_box[0], 1.0)
                        dh = max(det_box[3] - det_box[1], 1.0)
                        rw = dw / last_w
                        rh = dh / last_h
                        if not (cfg.low_conf_size_ratio_min <= rw <= cfg.low_conf_size_ratio_max):
                            continue
                        if not (cfg.low_conf_size_ratio_min <= rh <= cfg.low_conf_size_ratio_max):
                            continue
                        box_iou = _iou(last.bbox, det_box)
                        foot_px = float(np.hypot(det["u"] - last.u, det["v"] - last.v))
                        if box_iou < cfg.low_conf_min_iou and not (
                            dist <= cfg.low_conf_max_dist_in and foot_px <= cfg.low_conf_max_foot_px
                        ):
                            continue
                        if det["y"] >= cfg.low_conf_near_boards_y_in:
                            if not (last.y >= 880.0 and box_iou >= 0.25 and dist <= 24.0):
                                continue
                        # Reject near-duplicate of any matched primary box, or partial fragment
                        # near/inside a same-team single-skater matched box (allow sub-box
                        # inside a cross-team or oversized merged two-player primary box).
                        blocked_by_primary = False
                        is_sc_lc, sc_mx_lc, sc_my_lc, _sc_mh_lc = (
                            strict_crease_info[ti] if (use_cc_guard and ti < len(strict_crease_info)) else (False, 0.0, 0.0, 0.0)
                        )
                        for m_box, m_area, m_team, m_x, m_y in matched_primary_info:
                            is_merged_or_cross = (
                                (m_team in ("home", "away") and track_team in ("home", "away") and m_team != track_team)
                                or (median_area > 0.0 and m_area >= 1.35 * median_area)
                            )
                            p_iou = _iou(det_box, m_box)
                            if is_merged_or_cross:
                                if p_iou >= cfg.low_conf_merged_dup_iou:
                                    blocked_by_primary = True
                                    break
                                continue
                            if (
                                is_sc_lc
                                and float(np.hypot(det["x"] - sc_mx_lc, det["y"] - sc_my_lc)) <= 35.0
                                and float(np.hypot(det["x"] - m_x, det["y"] - m_y)) >= 15.0
                                and _box_ioa(det_box, m_box) < 0.70
                            ):
                                if p_iou >= cfg.low_conf_merged_dup_iou:
                                    blocked_by_primary = True
                                    break
                                continue
                            if p_iou >= cfg.low_conf_primary_dup_iou:
                                blocked_by_primary = True
                                break
                            p_ioa = _box_ioa(det_box, m_box)
                            if p_ioa >= 0.75:
                                blocked_by_primary = True
                                break
                            if p_ioa >= 0.25 and float(np.hypot(det["x"] - m_x, det["y"] - m_y)) <= cfg.low_conf_primary_dup_dist_in:
                                blocked_by_primary = True
                                break
                        if blocked_by_primary:
                            continue
                        sigma_eff = float(det["sigma_in"]) * cfg.low_conf_sigma_mult
                        z = np.array([det["x"], det["y"]])
                        y_inn, S = a.kf.innovation(z, sigma_eff**2)
                        d2 = _RinkKalman.maha2(y_inn, S)
                        if d2 > cfg.low_conf_maha_gate:
                            continue
                        cost = d2 - cfg.iou_cost_weight * box_iou - 1.5 * float(det.get("conf") or 0.0)
                        pairs_lc.append((cost, ti, lj))
                for ti, lj in _hungarian(pairs_lc, len(self._active), len(low_conf_dets)):
                    a = self._active[ti]
                    det = low_conf_dets[lj]
                    sigma_eff = float(det["sigma_in"]) * cfg.low_conf_sigma_mult
                    matched_tracks.add(ti)
                    a.track.obs.extend(a.pending)
                    a.pending.clear()
                    a.misses = 0
                    a.hits += 1
                    a.consec_low_conf += 1
                    a.kf.update(np.array([det["x"], det["y"]]), sigma_eff**2)
                    a.track.obs.append(
                        TrackFrameObs(
                            frame_index=frame_index,
                            video_time_sec=t,
                            x=det["x"],
                            y=det["y"],
                            sigma_in=sigma_eff,
                            bbox=det["bbox"],
                            u=det["u"],
                            v=det["v"],
                            conf=det.get("conf"),
                            team=None,
                            team_conf=None,
                            border=det["border"],
                            ambiguous=False,
                            dup_count=1,
                            y_raw=det.get("y_raw"),
                            low_conf_recovered=True,
                            detection=det.get("source"),
                        )
                    )

        # Unmatched tracks coast or die (exit / timeout).
        survivors: list[_Active] = []
        for ti, a in enumerate(self._active):
            if ti in matched_tracks:
                survivors.append(a)
                continue
            a.misses += 1
            gap = t - a.last_real.video_time_sec
            left_rink = not _inside_rink(
                a.kf.pos,
                cfg.exit_margin_in,
                far_y_margin=cfg.far_boards_margin_in if cfg.far_bench_guard else None,
            )
            left_image = cfg.image_exit and h_rink_to_image is not None and frame_size is not None and _left_image_sideways(
                a.kf.pos, h_rink_to_image, frame_size, cfg.image_exit_margin_frac
            )
            if left_rink or left_image:
                a.track.exited = True
                self._retire(a)
                continue
            if gap > cfg.max_coast_sec:
                self._retire(a)  # timed out; pending tail discarded
                continue
            a.pending.append(
                TrackFrameObs(
                    frame_index=frame_index,
                    video_time_sec=t,
                    x=float("nan"),
                    y=float("nan"),
                    sigma_in=a.last_real.sigma_in,
                    bbox=a.last_real.bbox,
                    u=a.last_real.u,
                    v=a.last_real.v,
                    interpolated=True,
                )
            )
            survivors.append(a)
        self._active = survivors

        matched_det_list = [detections[dj] for dj in matched_dets]
        sm = cfg.spawn_on_surface_margin_in
        for dj, det in enumerate(detections):
            if dj in matched_dets:
                continue
            if not (-sm <= det["x"] <= RINK_LENGTH_IN + sm and -sm <= det["y"] <= RINK_WIDTH_IN + sm):
                continue  # off-ice (crowd/behind boards): may not seed a new track
            if (
                cfg.far_bench_guard
                and det.get("y_raw") is not None
                and float(det["y_raw"]) < -cfg.far_boards_margin_in
                and float(det["y"]) < cfg.far_bench_model_y_cap_in
            ):
                continue  # dasher-occluded far-boards/bench box may not seed a new track
            if det.get("conf") is not None and det["conf"] < cfg.spawn_min_conf:
                continue  # low-conf boxes extend tracks, never birth them
            if (det.get("source") or {}).get("demerge_group") is not None:
                continue  # unreachable post-partition (siblings never reach the spawn loop); belt-and-suspenders
            if cfg.suppress_duplicate_spawns and self._is_duplicate_spawn(det, matched_det_list):
                continue
            self._active.append(self._spawn(det, frame_index, t))

    def _is_duplicate_spawn(self, det: dict, matched: list[dict]) -> bool:
        cfg = self.cfg
        det_box = det["bbox"]
        det_area = float(det.get("area") or 0.0)
        det_team = det.get("team")
        det_conf = det.get("conf")
        for m in matched:
            iou = _iou(det_box, m["bbox"])
            if iou >= cfg.duplicate_spawn_iou:
                return True
            if iou >= cfg.duplicate_spawn_iou_corroborate:
                if float(np.hypot(det["x"] - m["x"], det["y"] - m["y"])) <= cfg.duplicate_spawn_gap_in:
                    return True
            if cfg.nested_box_guard and det_area > 0.0:
                m_box = m["bbox"]
                m_area = float(m.get("area") or 0.0)
                if (
                    m_area > 0.0
                    and det_area <= cfg.nested_spawn_area_ratio_max * m_area
                    and _teams_compatible_for_nested(det_team, m.get("team"))
                    and det_box[3] <= m_box[3] + 4.0
                ):
                    ix1 = max(det_box[0], m_box[0])
                    iy1 = max(det_box[1], m_box[1])
                    ix2 = min(det_box[2], m_box[2])
                    iy2 = min(det_box[3], m_box[3])
                    if ix2 > ix1 and iy2 > iy1:
                        ioa = ((ix2 - ix1) * (iy2 - iy1)) / det_area
                        w_s = max(det_box[2] - det_box[0], 1e-6)
                        x_ov = (ix2 - ix1) / w_s
                        m_conf = m.get("conf")
                        conf_ok = det_conf is None or m_conf is None or float(det_conf) <= float(m_conf) + 0.05
                        if ioa >= cfg.nested_spawn_ioa_min and x_ov >= 0.80 and conf_ok:
                            return True
        return False

    def _maybe_split(self, a: _Active, is_ambiguous: bool, t: float, det: dict, frame_index: int) -> None:
        """Purity profile: sustained ambiguity ends the tracklet and starts fresh."""
        if not self.cfg.split_on_ambiguity:
            return
        if not is_ambiguous:
            a.ambiguous_since = None
            return
        if a.ambiguous_since is None:
            a.ambiguous_since = t
        elif t - a.ambiguous_since >= self.cfg.ambiguity_split_sec:
            a.track.obs.pop()  # move the current frame to a new fragment
            self._retire(a)
            fresh = self._spawn(det, frame_index, t)
            a.track = fresh.track
            a.kf = fresh.kf
            a.misses = 0
            a.hits = 1
            a.consec_low_conf = 0
            a.pending = []
            a.ambiguous_since = None
            a._role_player = fresh._role_player
            a._role_nonplayer = fresh._role_nonplayer
            a._team_home = fresh._team_home
            a._team_away = fresh._team_away

    def _retire(self, a: _Active) -> None:
        # ByteTrack bridge discipline: trim trailing low-conf-recovered (or
        # interpolated) observations after the last primary (>=0.50) observation
        # so low-conf recovery only bridges interior dropouts and never creates
        # zombie tails that overlap or exclusivity-block rival tracks.
        if self.cfg.low_conf_recovery and a.track.obs:
            while a.track.obs and (a.track.obs[-1].interpolated or a.track.obs[-1].low_conf_recovered):
                a.track.obs.pop()
        real = a.track.real_obs
        if len(real) >= self.cfg.min_hits and len(a.track.obs) >= self.cfg.min_track_frames:
            self._done.append(a.track)

    def _next_track_id(self) -> int:
        tid = self._next_id
        self._next_id += 1
        return tid

    def finish(self) -> list[RinkTrack]:
        for a in self._active:
            self._retire(a)
        self._active = []
        tracks = sorted(self._done, key=lambda tr: (tr.start_index, tr.track_id))
        self._done = []
        if self.cfg.split_team_chimeras:
            tracks = _split_team_chimeras(tracks, self.cfg, lambda: self._next_track_id())
        if self._team_signal_reliable and self.cfg.scrub_opp_team_bursts:
            tracks = _split_or_trim_opp_team_ends(tracks, self.cfg, lambda: self._next_track_id())
        if self.cfg.remove_duplicate_tracks:
            tracks = _remove_duplicate_tracks(tracks, self.cfg)
        if self.cfg.nested_box_guard:
            tracks = _remove_nested_partial_tracks(tracks, self.cfg)
        if self.cfg.stitch:
            tracks = stitch_tracks(tracks, self.cfg)
        if self.cfg.scrub_interior_ref_bursts:
            tracks = _scrub_interior_ref_bursts(tracks, self.cfg)
        if self._team_signal_reliable and self.cfg.scrub_opp_team_bursts:
            tracks = _scrub_interior_opp_team_bursts(tracks, self.cfg)
        if self.cfg.nested_box_guard:
            tracks = _scrub_interior_nested_bursts(tracks, self.cfg)
        if self.cfg.far_bench_guard:
            tracks = _contain_far_bench_tracks(tracks, self.cfg)
        # Drop mostly-interpolated garbage chains (real coverage < min fraction
        # of the span) — after stitch, which can widen a span with sparse obs.
        # The index-span is normalized by the track's median frame step: the
        # detection rows sample every Nth source frame (N=2 at 60 fps), and an
        # unnormalized span wrongly scored a perfect stride-2 track at 0.5
        # real-fraction (the run_engine A/B collapse). At stride 1 this is
        # exactly the original behavior.
        frac = self.cfg.min_real_fraction

        def _dense(t: RinkTrack) -> bool:
            fis = [o.frame_index for o in t.obs]
            step = float(np.median(np.diff(fis))) if len(fis) > 1 else 1.0
            span_ticks = (t.end_index - t.start_index) / max(step, 1.0) + 1.0
            return len(t.real_obs) >= frac * span_ticks

        return [t for t in tracks if _dense(t)]


def _hungarian(pairs: list[tuple[float, int, int]], n_tracks: int, n_dets: int) -> list[tuple[int, int]]:
    if not pairs:
        return []
    from scipy.optimize import linear_sum_assignment

    track_ids = sorted({t for _, t, _ in pairs})
    det_ids = sorted({d for _, _, d in pairs})
    t_map = {t: i for i, t in enumerate(track_ids)}
    d_map = {d: i for i, d in enumerate(det_ids)}
    large = 1e6
    cost = np.full((len(track_ids), len(det_ids)), large)
    for c, ti, dj in pairs:
        cost[t_map[ti], d_map[dj]] = min(cost[t_map[ti], d_map[dj]], c)
    rows, cols = linear_sum_assignment(cost)
    return [(track_ids[r], det_ids[c]) for r, c in zip(rows, cols) if cost[r, c] < large / 2]


def _team_runs(track: RinkTrack, conf_thr: float, min_run: int) -> list[tuple[str, int, int]]:
    """Confident-team runs as ``(team, start_fi, end_fi)``, keeping only runs >= min_run."""
    seq = [
        (o.frame_index, o.team)
        for o in track.real_obs
        if o.team in ("home", "away") and (o.team_conf or 0.0) >= conf_thr
    ]
    runs: list[list] = []
    for fi, team in seq:
        if runs and runs[-1][0] == team:
            runs[-1][2] = fi
            runs[-1][3] += 1
        else:
            runs.append([team, fi, fi, 1])
    return [(t, s, e) for t, s, e, n in runs if n >= min_run]


def _box_ioa_min(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
) -> float | None:
    """Intersection over min(area_a, area_b); None if either box has zero area."""
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    aa = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    ba = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    denom = min(aa, ba)
    if denom <= 0.0:
        return None
    iw = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    ih = max(0.0, min(ay2, by2) - max(ay1, by1))
    return (iw * ih) / denom


def _is_smooth_unoccluded_aba_flicker(
    track: RinkTrack,
    run_prev: tuple[str, int, int],
    run_mid: tuple[str, int, int],
    run_next: tuple[str, int, int],
    obs_by_frame_all: dict[int, list[tuple[int, TrackFrameObs]]],
    cfg: TrackerConfig,
) -> bool:
    """True when an interior A->B->A opposite-team run is a continuous unoccluded
    classifier flicker on one skater (no gap, jump, low-IoU transition, or
    crossing rival at either boundary)."""
    lo_fi = run_prev[2]
    hi_fi = run_next[1]
    sub = [o for o in track.real_obs if lo_fi <= o.frame_index <= hi_fi]
    if len(sub) < 3:
        return False
    for a, b in zip(sub, sub[1:]):
        dt = b.video_time_sec - a.video_time_sec
        if dt <= 0.0 or dt > cfg.aba_flicker_max_dt_sec:
            return False
        if float(np.hypot(b.x - a.x, b.y - a.y)) > cfg.aba_flicker_max_step_in:
            return False
        if _iou(a.bbox, b.bbox) < cfg.aba_flicker_min_iou:
            return False
    # Check entry [run_prev[2]..run_mid[1]] and exit [run_mid[2]..run_next[1]]
    # transition windows for any competing track overlapping or within rival dist.
    e0_lo, e0_hi = run_prev[2], run_mid[1]
    e1_lo, e1_hi = run_mid[2], run_next[1]
    for o in sub:
        fi = o.frame_index
        if not ((e0_lo <= fi <= e0_hi) or (e1_lo <= fi <= e1_hi)):
            continue
        for other_tid, oo in obs_by_frame_all.get(fi, ()):
            if other_tid == track.track_id:
                continue
            if float(np.hypot(oo.x - o.x, oo.y - o.y)) < cfg.aba_flicker_rival_dist_in:
                return False
            if _iou(oo.bbox, o.bbox) >= cfg.aba_flicker_rival_iou:
                return False
    return True


def _split_team_chimeras(tracks: list[RinkTrack], cfg: TrackerConfig, next_id) -> list[RinkTrack]:
    """Split tracks at a confident home<->away transition (association crossed players)."""
    use_guard = smooth_split_dup_guard_enabled(cfg.smooth_split_dup_guard)
    obs_by_frame_all: dict[int, list[tuple[int, TrackFrameObs]]] | None = None
    out: list[RinkTrack] = []
    for track in tracks:
        runs = _team_runs(track, cfg.team_split_conf, cfg.team_split_min_run)
        if use_guard and len(runs) >= 3:
            # Lazily build per-frame rival lookup only when an A->B->A pattern exists.
            has_aba = any(
                runs[k - 1][0] == runs[k + 1][0] and runs[k][0] != runs[k - 1][0]
                for k in range(1, len(runs) - 1)
            )
            if has_aba:
                if obs_by_frame_all is None:
                    obs_by_frame_all = {}
                    for tr in tracks:
                        tid = tr.track_id
                        for o in tr.real_obs:
                            obs_by_frame_all.setdefault(o.frame_index, []).append((tid, o))
                k = 1
                while k < len(runs) - 1:
                    if (
                        runs[k - 1][0] == runs[k + 1][0]
                        and runs[k][0] != runs[k - 1][0]
                        and _is_smooth_unoccluded_aba_flicker(
                            track, runs[k - 1], runs[k], runs[k + 1], obs_by_frame_all, cfg
                        )
                    ):
                        merged = (runs[k - 1][0], runs[k - 1][1], runs[k + 1][2])
                        runs = runs[: k - 1] + [merged] + runs[k + 2 :]
                        continue
                    k += 1
        boundaries = [
            (a[2] + b[1]) // 2 for a, b in zip(runs, runs[1:]) if a[0] != b[0]
        ]
        if not boundaries:
            out.append(track)
            continue
        pieces: list[list[TrackFrameObs]] = [[]]
        bset = sorted(boundaries)
        bi = 0
        for o in track.obs:
            while bi < len(bset) and o.frame_index > bset[bi]:
                pieces.append([])
                bi += 1
            pieces[-1].append(o)
        made = []
        for piece in pieces:
            if sum(1 for o in piece if not o.interpolated) >= cfg.min_hits:
                made.append(RinkTrack(next_id(), [o for o in piece], exited=track.exited))
        out.extend(made or [track])
    return out


def _scrub_interior_ref_bursts(tracks: list[RinkTrack], cfg: TrackerConfig) -> list[RinkTrack]:
    """Convert short interior non-player (ref/not_on_rink) bursts inside an
    established skater track into interpolated frames so Stage C RTS smooths
    cleanly across the brief occlusion without attaching ``track_id`` to a
    referee box."""
    min_player_obs = max(cfg.min_hits, 6)
    for track in tracks:
        real_idxs = [i for i, o in enumerate(track.obs) if not o.interpolated]
        if len(real_idxs) < min_player_obs + 1:
            continue
        n_player = 0
        n_known = 0
        for idx in real_idxs:
            role = _det_role(track.obs[idx].team)
            if role is not None:
                n_known += 1
                if role == "player":
                    n_player += 1
        if n_player < min_player_obs or n_known == 0 or n_player < 0.70 * n_known:
            continue
        to_interp: dict[int, TrackFrameObs] = {}
        pos = 1
        n_real = len(real_idxs)
        while pos < n_real - 1:
            o = track.obs[real_idxs[pos]]
            if _det_role(o.team) != "nonplayer":
                pos += 1
                continue
            end_pos = pos
            while end_pos + 1 < n_real - 1 and _det_role(track.obs[real_idxs[end_pos + 1]].team) == "nonplayer":
                end_pos += 1
            prev_o = track.obs[real_idxs[pos - 1]]
            next_o = track.obs[real_idxs[end_pos + 1]]
            burst_len = end_pos - pos + 1
            if (
                1 <= burst_len <= cfg.ref_burst_max_len
                and _det_role(prev_o.team) == "player"
                and _det_role(next_o.team) == "player"
            ):
                burst = [track.obs[real_idxs[k]] for k in range(pos, end_pos + 1)]
                high_conf = all(float(bo.team_conf or 0.0) >= cfg.ref_burst_high_conf for bo in burst)
                jump_exc = False
                if not high_conf and any(float(bo.team_conf or 0.0) >= cfg.ref_burst_jump_conf for bo in burst):
                    dt_span = next_o.video_time_sec - prev_o.video_time_sec
                    max_dev = 0.0
                    for bo in burst:
                        alpha = (bo.video_time_sec - prev_o.video_time_sec) / dt_span if dt_span > 1e-6 else 0.5
                        alpha = float(np.clip(alpha, 0.0, 1.0))
                        ix = prev_o.x + alpha * (next_o.x - prev_o.x)
                        iy = prev_o.y + alpha * (next_o.y - prev_o.y)
                        dev = float(np.hypot(bo.x - ix, bo.y - iy))
                        if dev > max_dev:
                            max_dev = dev
                    jump_exc = max_dev >= cfg.ref_burst_jump_dev_in
                if high_conf or jump_exc:
                    for k in range(pos, end_pos + 1):
                        obs_idx = real_idxs[k]
                        bo = track.obs[obs_idx]
                        to_interp[obs_idx] = TrackFrameObs(
                            frame_index=bo.frame_index,
                            video_time_sec=bo.video_time_sec,
                            x=float("nan"),
                            y=float("nan"),
                            sigma_in=prev_o.sigma_in,
                            bbox=prev_o.bbox,
                            u=prev_o.u,
                            v=prev_o.v,
                            interpolated=True,
                        )
            pos = end_pos + 1
        if to_interp and (n_real - len(to_interp)) >= cfg.min_hits:
            for obs_idx, repl in to_interp.items():
                track.obs[obs_idx] = repl

        if cfg.merged_crease_guard and cfg.ref_end_max_len >= 1:
            real_idxs = [i for i, o in enumerate(track.obs) if not o.interpolated]
            n_real = len(real_idxs)
            if n_real >= min_player_obs + 1:
                head_r = 0
                while (
                    head_r < min(cfg.ref_end_max_len, n_real - min_player_obs)
                    and _det_role(track.obs[real_idxs[head_r]].team) == "nonplayer"
                    and float(track.obs[real_idxs[head_r]].team_conf or 0.0) >= cfg.ref_burst_high_conf
                ):
                    head_r += 1
                cut_head = False
                if head_r >= 1 and _det_role(track.obs[real_idxs[head_r]].team) == "player":
                    o_prev = track.obs[real_idxs[head_r - 1]]
                    o_next = track.obs[real_idxs[head_r]]
                    dt_h = o_next.video_time_sec - o_prev.video_time_sec
                    dist_h = float(np.hypot(o_next.x - o_prev.x, o_next.y - o_prev.y))
                    if (
                        dt_h > cfg.nonplayer_assoc_hard_dt_sec
                        or dist_h >= cfg.nonplayer_assoc_hard_dist_in
                        or _iou(o_prev.bbox, o_next.bbox) < cfg.nonplayer_assoc_hard_iou
                    ):
                        cut_head = True
                tail_r = 0
                rem_real = n_real - (head_r if cut_head else 0)
                while (
                    tail_r < min(cfg.ref_end_max_len, rem_real - min_player_obs)
                    and _det_role(track.obs[real_idxs[n_real - 1 - tail_r]].team) == "nonplayer"
                    and float(track.obs[real_idxs[n_real - 1 - tail_r]].team_conf or 0.0) >= cfg.ref_burst_high_conf
                ):
                    tail_r += 1
                cut_tail = False
                if tail_r >= 1 and _det_role(track.obs[real_idxs[n_real - 1 - tail_r]].team) == "player":
                    o_prev = track.obs[real_idxs[n_real - 1 - tail_r]]
                    o_next = track.obs[real_idxs[n_real - tail_r]]
                    dt_t = o_next.video_time_sec - o_prev.video_time_sec
                    dist_t = float(np.hypot(o_next.x - o_prev.x, o_next.y - o_prev.y))
                    if (
                        dt_t > cfg.nonplayer_assoc_hard_dt_sec
                        or dist_t >= cfg.nonplayer_assoc_hard_dist_in
                        or _iou(o_prev.bbox, o_next.bbox) < cfg.nonplayer_assoc_hard_iou
                    ):
                        cut_tail = True
                if cut_head or cut_tail:
                    start_i = real_idxs[head_r] if cut_head else 0
                    end_i = real_idxs[n_real - 1 - tail_r] + 1 if cut_tail else len(track.obs)
                    kept = list(track.obs[start_i:end_i])
                    while kept and kept[0].interpolated:
                        kept.pop(0)
                    while kept and kept[-1].interpolated:
                        kept.pop()
                    if sum(1 for o in kept if not o.interpolated) >= cfg.min_hits:
                        track.obs = kept
    return tracks


def _track_dominant_team(track: RinkTrack, real_idxs: list[int], min_player_obs: int) -> tuple[str | None, str | None]:
    n_home = 0
    n_away = 0
    for idx in real_idxs:
        t = track.obs[idx].team
        if t == "home":
            n_home += 1
        elif t == "away":
            n_away += 1
    total = n_home + n_away
    if total < min_player_obs:
        return None, None
    if n_home >= 0.70 * total:
        return "home", "away"
    if n_away >= 0.70 * total:
        return "away", "home"
    return None, None


def _opp_boundary_discontinuous(
    prev_o: TrackFrameObs,
    next_o: TrackFrameObs,
    cfg: TrackerConfig,
    *,
    hard_iou: float,
) -> bool:
    dt = next_o.video_time_sec - prev_o.video_time_sec
    if dt > cfg.opp_burst_hard_dt_sec:
        return True
    dist = float(np.hypot(next_o.x - prev_o.x, next_o.y - prev_o.y))
    if dist >= cfg.opp_burst_hard_dist_in:
        return True
    if _iou(prev_o.bbox, next_o.bbox) < hard_iou:
        return True
    return False


def _split_or_trim_opp_team_ends(tracks: list[RinkTrack], cfg: TrackerConfig, next_id) -> list[RinkTrack]:
    """Detach short high-confidence opposing-team head/tail hops separated by a
    box/kinematic discontinuity from an established skater track.

    When the detached opposing run has >= ``min_hits`` real observations it is
    split into its own ``RinkTrack`` so neither skater is lost; 1-2 frame bad
    boundary grabs are trimmed cleanly. Smooth isolated classifier flickers
    (high IoU, small step, no gap) are untouched.
    """
    min_player_obs = max(cfg.min_hits, 6)
    out: list[RinkTrack] = []
    for track in tracks:
        real_idxs = [i for i, o in enumerate(track.obs) if not o.interpolated]
        dom, opp = _track_dominant_team(track, real_idxs, min_player_obs)
        if dom is None or opp is None:
            out.append(track)
            continue

        n_real = len(real_idxs)
        head_r = 0
        while (
            head_r < min(cfg.opp_end_max_len, n_real - min_player_obs)
            and track.obs[real_idxs[head_r]].team == opp
            and float(track.obs[real_idxs[head_r]].team_conf or 0.0) >= cfg.opp_burst_high_conf
        ):
            head_r += 1
        cut_head = False
        if head_r >= 1 and track.obs[real_idxs[head_r]].team == dom:
            if _opp_boundary_discontinuous(
                track.obs[real_idxs[head_r - 1]],
                track.obs[real_idxs[head_r]],
                cfg,
                hard_iou=cfg.opp_end_hard_iou,
            ):
                cut_head = True

        body_real_start = head_r if cut_head else 0
        rem_real = n_real - body_real_start
        tail_r = 0
        while (
            tail_r < min(cfg.opp_end_max_len, rem_real - min_player_obs)
            and track.obs[real_idxs[n_real - 1 - tail_r]].team == opp
            and float(track.obs[real_idxs[n_real - 1 - tail_r]].team_conf or 0.0) >= cfg.opp_burst_high_conf
        ):
            tail_r += 1
        cut_tail = False
        if tail_r >= 1 and track.obs[real_idxs[n_real - 1 - tail_r]].team == dom:
            if _opp_boundary_discontinuous(
                track.obs[real_idxs[n_real - 1 - tail_r]],
                track.obs[real_idxs[n_real - tail_r]],
                cfg,
                hard_iou=cfg.opp_end_hard_iou,
            ):
                cut_tail = True

        if not cut_head and not cut_tail:
            out.append(track)
            continue

        orig_obs = track.obs
        orig_exited = track.exited

        if cut_head and head_r >= cfg.min_hits:
            head_obs = list(orig_obs[: real_idxs[head_r - 1] + 1])
            out.append(RinkTrack(next_id(), head_obs, exited=False))

        body_start = real_idxs[head_r] if cut_head else 0
        body_end = real_idxs[n_real - 1 - tail_r] + 1 if cut_tail else len(orig_obs)
        body_obs = list(orig_obs[body_start:body_end])
        if sum(1 for o in body_obs if not o.interpolated) >= cfg.min_hits:
            track.obs = body_obs
            if cut_tail:
                track.exited = False
            out.append(track)

        if cut_tail and tail_r >= cfg.min_hits:
            tail_obs = list(orig_obs[real_idxs[n_real - tail_r] :])
            out.append(RinkTrack(next_id(), tail_obs, exited=orig_exited))
    return out


def _scrub_interior_opp_team_bursts(tracks: list[RinkTrack], cfg: TrackerConfig) -> list[RinkTrack]:
    """Convert short interior opposing-team collision hops inside an established
    skater track into interpolated frames so Stage C RTS smooths across the
    crossing without attaching ``track_id`` to an opposing skater's box.

    Requires kinematic/box discontinuity (excursion, low IoU, spatial jump, or
    frame gap) so isolated smooth classifier flickers (e.g. white-pad goalies
    or glare on yellow jerseys) are preserved untouched.
    """
    min_player_obs = max(cfg.min_hits, 6)
    for track in tracks:
        real_idxs = [i for i, o in enumerate(track.obs) if not o.interpolated]
        if len(real_idxs) < min_player_obs + 1:
            continue
        dom, opp = _track_dominant_team(track, real_idxs, min_player_obs)
        if dom is None or opp is None:
            continue
        to_interp: dict[int, TrackFrameObs] = {}
        pos = 1
        n_real = len(real_idxs)
        while pos < n_real - 1:
            o = track.obs[real_idxs[pos]]
            if o.team != opp:
                pos += 1
                continue
            end_pos = pos
            while end_pos + 1 < n_real - 1 and track.obs[real_idxs[end_pos + 1]].team == opp:
                end_pos += 1
            prev_o = track.obs[real_idxs[pos - 1]]
            next_o = track.obs[real_idxs[end_pos + 1]]
            burst_len = end_pos - pos + 1
            if 1 <= burst_len <= cfg.opp_burst_max_len and prev_o.team == dom and next_o.team == dom:
                burst = [track.obs[real_idxs[k]] for k in range(pos, end_pos + 1)]
                all_high = all(float(bo.team_conf or 0.0) >= cfg.opp_burst_high_conf for bo in burst)
                any_jump = any(float(bo.team_conf or 0.0) >= cfg.opp_burst_jump_conf for bo in burst)
                if all_high or any_jump:
                    dt_span = next_o.video_time_sec - prev_o.video_time_sec
                    max_dev = 0.0
                    for bo in burst:
                        alpha = (bo.video_time_sec - prev_o.video_time_sec) / dt_span if dt_span > 1e-6 else 0.5
                        alpha = float(np.clip(alpha, 0.0, 1.0))
                        ix = prev_o.x + alpha * (next_o.x - prev_o.x)
                        iy = prev_o.y + alpha * (next_o.y - prev_o.y)
                        dev = float(np.hypot(bo.x - ix, bo.y - iy))
                        if dev > max_dev:
                            max_dev = dev
                    in_discont = _opp_boundary_discontinuous(prev_o, burst[0], cfg, hard_iou=cfg.opp_burst_hard_iou)
                    out_discont = _opp_boundary_discontinuous(burst[-1], next_o, cfg, hard_iou=cfg.opp_burst_hard_iou)
                    should_scrub = (
                        (all_high and (max_dev >= cfg.opp_burst_jump_dev_in or in_discont or out_discont))
                        or (any_jump and max_dev >= cfg.opp_burst_strong_dev_in)
                    )
                    if should_scrub:
                        for k in range(pos, end_pos + 1):
                            obs_idx = real_idxs[k]
                            bo = track.obs[obs_idx]
                            to_interp[obs_idx] = TrackFrameObs(
                                frame_index=bo.frame_index,
                                video_time_sec=bo.video_time_sec,
                                x=float("nan"),
                                y=float("nan"),
                                sigma_in=prev_o.sigma_in,
                                bbox=prev_o.bbox,
                                u=prev_o.u,
                                v=prev_o.v,
                                interpolated=True,
                            )
            pos = end_pos + 1
        if to_interp and (n_real - len(to_interp)) >= cfg.min_hits:
            for obs_idx, repl in to_interp.items():
                track.obs[obs_idx] = repl
    return tracks


def _contain_far_bench_tracks(tracks: list[RinkTrack], cfg: TrackerConfig) -> list[RinkTrack]:
    """Drop tracks predominantly behind the far dasher boards and trim sustained
    (>= ``far_bench_trim_min_run``) behind-far-boards head/tail attachments.

    Brief 1-2 frame raw-y dips on active on-ice skaters (e.g. leg occlusion
    outside the bench corridor) are preserved untouched.
    """
    y_thr = -float(cfg.far_boards_margin_in)
    y_cap = float(cfg.far_bench_model_y_cap_in)
    min_run = max(int(cfg.far_bench_trim_min_run), 1)
    out: list[RinkTrack] = []

    def _is_far_oob(o: TrackFrameObs) -> bool:
        if o.y < y_thr:
            return True
        return o.y_raw is not None and o.y_raw < y_thr and o.y < y_cap

    for track in tracks:
        real_idxs = [i for i, o in enumerate(track.obs) if not o.interpolated]
        if not real_idxs:
            continue
        oob_flags = [_is_far_oob(track.obs[i]) for i in real_idxs]
        n_oob = sum(oob_flags)
        if n_oob == 0:
            out.append(track)
            continue
        if n_oob >= 0.5 * len(real_idxs):
            continue  # predominantly behind far boards (bench/glass spectator track)

        head_r = 0
        while head_r < len(real_idxs) and oob_flags[head_r]:
            head_r += 1
        tail_r = 0
        while tail_r < len(real_idxs) - head_r and oob_flags[len(real_idxs) - 1 - tail_r]:
            tail_r += 1
        cut_head = head_r >= min_run
        cut_tail = tail_r >= min_run
        if not cut_head and not cut_tail:
            out.append(track)
            continue
        start_idx = real_idxs[head_r] if cut_head else 0
        end_idx = real_idxs[len(real_idxs) - 1 - tail_r] + 1 if cut_tail else len(track.obs)
        kept = list(track.obs[start_idx:end_idx])
        while kept and kept[0].interpolated:
            kept.pop(0)
        while kept and kept[-1].interpolated:
            kept.pop()
        if sum(1 for o in kept if not o.interpolated) >= cfg.min_hits:
            track.obs = kept
            if cut_tail:
                track.exited = True
            out.append(track)
    return out


def _remove_duplicate_tracks(tracks: list[RinkTrack], cfg: TrackerConfig) -> list[RinkTrack]:
    """Drop short tracks that shadow a longer one over most of their shared span.

    A duplicate track comes from duplicate boxes of ONE player, so the two must
    agree on team — a confident home track is never a duplicate of an away track
    (round 3: the split-off #59 home piece was eaten by a nearby away track) —
    and, when ``smooth_split_dup_guard`` is active, must also exhibit image-space
    bounding-box overlap (IoU or IoA_min) so physically separate skaters skating
    within ``dup_track_gap_in`` are not deleted.
    """
    use_overlap = smooth_split_dup_guard_enabled(cfg.smooth_split_dup_guard)
    order = sorted(range(len(tracks)), key=lambda i: -len(tracks[i].real_obs))
    obs_by_frame = [{o.frame_index: o for o in t.real_obs} for t in tracks]
    teams = [t.team_vote() for t in tracks]
    kept: list[int] = []
    for i in order:
        bi = obs_by_frame[i]
        is_dup = False
        for a in kept:
            if len(tracks[i].real_obs) >= cfg.dup_track_len_ratio * len(tracks[a].real_obs):
                continue  # only remove a clearly-shorter track
            if teams[i] and teams[a] and teams[i] != teams[a]:
                continue  # different teams: same-player duplicates are impossible
            ba = obs_by_frame[a]
            shared = [f for f in bi if f in ba]
            if len(shared) < max(cfg.dup_track_min_shared, cfg.dup_track_shared_frac * len(bi)):
                continue  # brief proximity while passing is not duplication
            near = 0
            for f in shared:
                oi, oa = bi[f], ba[f]
                if np.hypot(oi.x - oa.x, oi.y - oa.y) > cfg.dup_track_gap_in:
                    continue
                if use_overlap:
                    ioa = _box_ioa_min(oi.bbox, oa.bbox)
                    if ioa is not None and _iou(oi.bbox, oa.bbox) < cfg.dup_track_min_iou and ioa < cfg.dup_track_min_ioa:
                        continue
                near += 1
            if near >= cfg.dup_track_frac * len(shared):
                is_dup = True
                break
        if not is_dup:
            kept.append(i)
    keep_set = set(kept)
    return [t for k, t in enumerate(tracks) if k in keep_set]


def _teams_compatible_for_nested(ta: str | None, tb: str | None) -> bool:
    """True when two detections/tracks could belong to the same physical skater."""
    if ta in (None, "unknown") or tb in (None, "unknown"):
        return True
    if ta in ("ref", "not_on_rink", "not_on_ice") or tb in ("ref", "not_on_rink", "not_on_ice"):
        return ta == tb
    return ta == tb


def is_nested_partial_box(
    small_box: tuple[float, float, float, float],
    big_box: tuple[float, float, float, float],
    *,
    area_ratio_max: float = 0.75,
    ioa_min: float = 0.75,
    upper_xov_min: float = 0.70,
    upper_ioa_min: float = 0.45,
    upper_y2_gap_frac: float = 0.15,
    upper_y1_above_frac: float = 0.35,
) -> bool:
    """True if ``small_box`` looks like a nested or upper-body partial duplicate of ``big_box``."""
    sx1, sy1, sx2, sy2 = small_box
    bx1, by1, bx2, by2 = big_box
    sw, sh = sx2 - sx1, sy2 - sy1
    bw, bh = bx2 - bx1, by2 - by1
    if sw <= 0.0 or sh <= 0.0 or bw <= 0.0 or bh <= 0.0:
        return False
    sa = sw * sh
    ba = bw * bh
    if sa > area_ratio_max * ba:
        return False
    ix1, iy1 = max(sx1, bx1), max(sy1, by1)
    ix2, iy2 = min(sx2, bx2), min(sy2, by2)
    if ix2 <= ix1 or iy2 <= iy1:
        return False
    inter = (ix2 - ix1) * (iy2 - iy1)
    ioa = inter / sa
    if ioa >= ioa_min and sy2 <= by2 + 6.0:
        return True
    x_ov = (ix2 - ix1) / sw
    if (
        x_ov >= upper_xov_min
        and ioa >= upper_ioa_min
        and sy2 <= by2
        and (by2 - sy2) >= upper_y2_gap_frac * bh
        and sy1 >= by1 - upper_y1_above_frac * bh
    ):
        return True
    return False


def _remove_nested_partial_tracks(tracks: list[RinkTrack], cfg: TrackerConfig) -> list[RinkTrack]:
    """Drop short shadow tracks whose detections are predominantly nested/upper-body
    partial duplicates inside a longer same-team track.

    Unlike ``_remove_duplicate_tracks`` (which requires rink separation <= 45 in),
    an upper-body partial box has an elevated bottom edge ``y2`` that projects
    60-180 in further up-ice; matching in image space removes these phantom
    shadow tracks while preserving real front-to-back two-skater crossings
    whose tracks have independent non-nested trajectories.
    """
    if len(tracks) < 2:
        return tracks
    order = sorted(range(len(tracks)), key=lambda i: -len(tracks[i].real_obs))
    box_by_frame = [{o.frame_index: o.bbox for o in t.real_obs} for t in tracks]
    teams = [t.team_vote() for t in tracks]
    kept: list[int] = []
    max_reals = max(int(cfg.nested_track_max_reals), 1)
    for i in order:
        bi = box_by_frame[i]
        n_i = len(bi)
        if n_i == 0:
            continue
        is_nested_dup = False
        if n_i <= max_reals:
            for a in kept:
                ba = box_by_frame[a]
                if n_i >= cfg.dup_track_len_ratio * len(ba):
                    continue
                if not _teams_compatible_for_nested(teams[i], teams[a]):
                    continue
                shared = [f for f in bi if f in ba]
                if len(shared) < max(cfg.nested_track_min_shared, cfg.dup_track_shared_frac * n_i):
                    continue
                n_nest = sum(
                    1
                    for f in shared
                    if is_nested_partial_box(
                        bi[f],
                        ba[f],
                        area_ratio_max=cfg.nested_area_ratio_max,
                        ioa_min=cfg.nested_ioa_min,
                        upper_xov_min=cfg.nested_upper_xov_min,
                        upper_ioa_min=cfg.nested_upper_ioa_min,
                        upper_y2_gap_frac=cfg.nested_upper_y2_gap_frac,
                        upper_y1_above_frac=cfg.nested_upper_y1_above_frac,
                    )
                )
                if n_nest >= cfg.nested_track_total_frac * n_i and n_nest >= cfg.nested_track_shared_frac * len(shared):
                    is_nested_dup = True
                    break
        if not is_nested_dup:
            kept.append(i)
    keep_set = set(kept)
    return [t for k, t in enumerate(tracks) if k in keep_set]


def _scrub_interior_nested_bursts(tracks: list[RinkTrack], cfg: TrackerConfig) -> list[RinkTrack]:
    """Convert short interior excursions (1..nested_burst_max_len real frames) where an
    active track jumps >= nested_burst_dev_in onto a nested partial-body box strictly
    inside another concurrent same-team track into interpolated frames so RTS smooths
    across cleanly without distorting the track or drawing a phantom duplicate box."""
    if len(tracks) < 2:
        return tracks
    frame_boxes: dict[int, list[tuple[int, str | None, tuple[float, float, float, float]]]] = {}
    teams = [t.team_vote() for t in tracks]
    for idx_t, tr in enumerate(tracks):
        tm = teams[idx_t]
        for o in tr.real_obs:
            frame_boxes.setdefault(o.frame_index, []).append((idx_t, tm, o.bbox))

    max_len = max(int(cfg.nested_burst_max_len), 1)
    dev_thr = float(cfg.nested_burst_dev_in)
    for idx_t, tr in enumerate(tracks):
        real_idxs = [i for i, o in enumerate(tr.obs) if not o.interpolated]
        n_real = len(real_idxs)
        if n_real < max(cfg.min_hits, 4) + 2:
            continue
        tm = teams[idx_t]
        nested_flag = [False] * n_real
        for pos, obs_i in enumerate(real_idxs):
            o = tr.obs[obs_i]
            for other_i, other_tm, other_box in frame_boxes.get(o.frame_index, ()):
                if other_i == idx_t:
                    continue
                if not _teams_compatible_for_nested(tm, other_tm):
                    continue
                if is_nested_partial_box(
                    o.bbox,
                    other_box,
                    area_ratio_max=cfg.nested_area_ratio_max,
                    ioa_min=cfg.nested_ioa_min,
                    upper_xov_min=cfg.nested_upper_xov_min,
                    upper_ioa_min=cfg.nested_upper_ioa_min,
                    upper_y2_gap_frac=cfg.nested_upper_y2_gap_frac,
                    upper_y1_above_frac=cfg.nested_upper_y1_above_frac,
                ):
                    nested_flag[pos] = True
                    break
        if not any(nested_flag):
            continue
        to_interp: dict[int, TrackFrameObs] = {}
        pos = 1
        while pos < n_real - 1:
            if not nested_flag[pos]:
                pos += 1
                continue
            end_pos = pos
            while end_pos + 1 < n_real - 1 and nested_flag[end_pos + 1]:
                end_pos += 1
            burst_len = end_pos - pos + 1
            if 1 <= burst_len <= max_len and (not nested_flag[pos - 1]) and (not nested_flag[end_pos + 1]):
                prev_o = tr.obs[real_idxs[pos - 1]]
                next_o = tr.obs[real_idxs[end_pos + 1]]
                dt_span = next_o.video_time_sec - prev_o.video_time_sec
                max_dev = 0.0
                for k in range(pos, end_pos + 1):
                    bo = tr.obs[real_idxs[k]]
                    alpha = (bo.video_time_sec - prev_o.video_time_sec) / dt_span if dt_span > 1e-6 else 0.5
                    alpha = float(np.clip(alpha, 0.0, 1.0))
                    ix = prev_o.x + alpha * (next_o.x - prev_o.x)
                    iy = prev_o.y + alpha * (next_o.y - prev_o.y)
                    dev = float(np.hypot(bo.x - ix, bo.y - iy))
                    if dev > max_dev:
                        max_dev = dev
                if max_dev >= dev_thr:
                    for k in range(pos, end_pos + 1):
                        obs_idx = real_idxs[k]
                        bo = tr.obs[obs_idx]
                        to_interp[obs_idx] = TrackFrameObs(
                            frame_index=bo.frame_index,
                            video_time_sec=bo.video_time_sec,
                            x=float("nan"),
                            y=float("nan"),
                            sigma_in=prev_o.sigma_in,
                            bbox=prev_o.bbox,
                            u=prev_o.u,
                            v=prev_o.v,
                            interpolated=True,
                        )
            pos = end_pos + 1
        if to_interp and (n_real - len(to_interp)) >= cfg.min_hits:
            for obs_idx, repl in to_interp.items():
                tr.obs[obs_idx] = repl
    return tracks


def _tail_velocity(track: RinkTrack, window_sec: float = 0.4) -> np.ndarray:
    """Rink velocity (in/s) from the track's last real observations."""
    real = track.real_obs
    if len(real) < 2:
        return np.zeros(2)
    last_t = real[-1].video_time_sec
    window = [o for o in real if last_t - o.video_time_sec <= window_sec]
    if len(window) < 2:
        window = real[-2:]
    a, b = window[0], window[-1]
    dt = b.video_time_sec - a.video_time_sec
    if dt <= 0:
        return np.zeros(2)
    return np.array([(b.x - a.x) / dt, (b.y - a.y) / dt])


def _stitch_cost(a: RinkTrack, b: RinkTrack, cfg: TrackerConfig) -> float | None:
    """Rink-space link cost A->B, or None if gated out."""
    gap = b.obs[0].video_time_sec - a.obs[-1].video_time_sec
    if not 0 < gap <= cfg.stitch_max_gap_sec:
        return None
    ta, tb = a.team_vote(), b.team_vote()
    if ta and tb and ta != tb:
        return None
    a_end, b_start = a.real_obs[-1], b.real_obs[0]
    # Physical speed cap: a skater cannot cross the ice faster than max_speed, so
    # a bridge whose straight-line distance needs more than that (plus a noise
    # allowance) is joining two different players — reject (corner->goalie
    # and 900 in/s coasts were bad stitches across the ice).
    straight = float(np.hypot(b_start.x - a_end.x, b_start.y - a_end.y))
    stitch_noise_allow = min(
        cfg.speed_gate_noise_mult * (a_end.sigma_in + b_start.sigma_in), cfg.speed_gate_noise_cap_in
    )
    if straight > cfg.max_speed_in_s * gap + stitch_noise_allow:
        return None
    pred = np.array([a_end.x, a_end.y]) + _tail_velocity(a) * gap
    dist2 = float(np.sum((pred - np.array([b_start.x, b_start.y])) ** 2))
    # Position uncertainty growth over the gap (CV integral of the accel PSD)
    # plus the endpoints' own measurement noise.
    var = a_end.sigma_in**2 + b_start.sigma_in**2 + cfg.q_in2_s3 * gap**3 / 3.0
    maha2 = dist2 / max(var, 1e-6)
    return maha2 if maha2 <= cfg.stitch_maha_gate else None


def stitch_tracks(tracks: list[RinkTrack], cfg: TrackerConfig, *, max_passes: int = 3) -> list[RinkTrack]:
    """Merge fragments across short gaps (offline, mutually-unambiguous only).

    A link applies only when it is the unambiguous best for *both* endpoints
    (next-best at least ``stitch_ambiguous_margin`` worse), so two players
    crossing in the gap stay split. Merged obs are concatenated; Stage C fills
    the gap (the smoother interpolates through it, flagged).
    """
    tracks = sorted(tracks, key=lambda t: (t.start_index, t.track_id))
    for _ in range(max_passes):
        cands: list[tuple[float, int, int]] = []
        for i, a in enumerate(tracks):
            for j, b in enumerate(tracks):
                if i == j or a.exited:  # a track that skated off never resumes
                    continue
                cost = _stitch_cost(a, b, cfg)
                if cost is not None:
                    cands.append((cost, i, j))
        if not cands:
            break
        out_ranked: dict[int, list[float]] = {}
        in_ranked: dict[int, list[float]] = {}
        for cost, i, j in cands:
            out_ranked.setdefault(i, []).append(cost)
            in_ranked.setdefault(j, []).append(cost)
        for d in (out_ranked, in_ranked):
            for k in d:
                d[k].sort()

        def _unambiguous(cost: float, ranked: list[float]) -> bool:
            return len(ranked) == 1 or (cost == ranked[0] and ranked[1] - ranked[0] >= cfg.stitch_ambiguous_margin)

        taken_out: set[int] = set()
        taken_in: set[int] = set()
        merges: list[tuple[int, int]] = []
        for cost, i, j in sorted(cands):
            if i in taken_out or j in taken_in:
                continue
            if not (_unambiguous(cost, out_ranked[i]) and _unambiguous(cost, in_ranked[j])):
                continue
            taken_out.add(i)
            taken_in.add(j)
            merges.append((i, j))
        if not merges:
            break

        root: dict[int, int] = {}
        consumed: set[int] = set()
        for i, j in sorted(merges, key=lambda m: tracks[m[1]].start_index):
            target = tracks[root.get(i, i)]
            source = tracks[j]
            target.obs.extend(source.obs)
            target.obs.sort(key=lambda o: o.frame_index)
            target.exited = source.exited
            consumed.add(j)
            root[j] = root.get(i, i)
        tracks = [t for k, t in enumerate(tracks) if k not in consumed]
        tracks.sort(key=lambda t: (t.start_index, t.track_id))
    return tracks


def track_payload(
    payload: dict,
    config: TrackerConfig | None = None,
    *,
    team_signal_reliable: bool | None = None,
    low_conf_by_frame: dict[int, list[dict]] | None = None,
) -> list[RinkTrack]:
    """Track a ``batch_process``/``smooth_clips`` payload in rink coordinates.

    Frames without a usable camera (untrusted ``passed_gate``) contribute no
    detections — a player has no rink position there — so tracks naturally
    break at camera gaps and Stage A's output gate is respected.
    """
    cfg = (config or TrackerConfig()).resolve()
    if "frame_size" not in payload or payload["frame_size"] is None:
        raise KeyError("payload lacks frame_size (needed to reconstruct homographies)")
    width, height = (int(v) for v in payload["frame_size"])
    dedup_cfg = DedupConfig(partial_area_ratio=2.5 if cfg.partial_player_dedup else float("inf"))
    noise_cfg = MeasurementNoiseConfig()
    if team_signal_reliable is None:
        if cfg.cross_team_assoc_guard or cfg.scrub_opp_team_bursts:
            reliable = payload_has_reliable_team_signal(
                payload,
                min_det_conf=cfg.team_signal_min_det_conf,
                min_total_dets=cfg.team_signal_min_total_dets,
                min_minor_frac=cfg.team_signal_min_minor_frac,
            )
        else:
            reliable = False
    else:
        reliable = bool(team_signal_reliable)
    tracker = RinkTracker(cfg, team_signal_reliable=reliable)
    for frame in payload["frames"]:
        t = float(frame["video_time_sec"])
        if not frame.get("passed_gate", True) or frame.get("camera_trust") == "non_broadcast":
            continue  # no trusted camera -> no rink positions this frame
        fi = int(frame["frame_index"])
        cam = CameraParams.from_record(frame["camera"])
        h_i2r = cam.image_to_rink(width, height)
        dets = _extract_frame_detections(
            frame,
            h_i2r,
            width,
            height,
            dedup_cfg,
            noise_cfg,
            cfg.on_surface_margin_in,
            far_y_margin_in=cfg.far_boards_margin_in if cfg.far_bench_guard else None,
            far_bench_x_bounds=(cfg.far_bench_x_min_in, cfg.far_bench_x_max_in) if cfg.far_bench_guard else None,
            far_bench_model_y_cap_in=cfg.far_bench_model_y_cap_in,
            cam=cam if cfg.crease_cage_track_guard else None,
            filter_giant_goal_cage=bool(cfg.crease_cage_track_guard),
            goal_cage_giant_min_h3d_in=cfg.goal_cage_giant_min_h3d_in,
            goal_cage_giant_min_med_ratio=cfg.goal_cage_giant_min_med_ratio,
        )
        lc_raw = None
        if cfg.low_conf_recovery:
            lc_raw = (low_conf_by_frame.get(fi) if low_conf_by_frame is not None else None) or frame.get("low_conf_players")
        tracker.update(
            fi,
            t,
            dets,
            cam.rink_to_image(width, height),
            (width, height),
            low_conf_raw=lc_raw,
            h_image_to_rink=h_i2r if (lc_raw or cfg.crease_cage_track_guard) else None,
        )
    return tracker.finish()


def rink_track_rows(
    rows: list[dict],
    camera_payload: dict,
    config: TrackerConfig | None = None,
    *,
    dedup: bool = True,
):
    """Track detection ROWS (the identity engine's input) in rink coordinates.

    The engine's detection rows (``{"frame_index", "video_time_sec",
    "detections": [{"bbox", "conf"}]}``, from the corpus detections cache) carry
    no rink positions — this borrows the camera from a ``batch_process`` /
    ``smooth_clips`` payload, projects each footpoint, runs the rink tracker,
    and exports ``identity.tracker.Tracklet`` (the seam, so
    ``run_engine`` can swap trackers behind a flag).

    Rows without a trusted camera frame contribute nothing (the batch dirs are
    windowed to the live span; the engine's own window filter drops the rest).
    No team signal exists at this stage, so the team-dependent behaviors
    (chimera split, dup team guard, stitch team gate) are inert here — jersey
    evidence downstream (``evidence_split``) is the designed disambiguator.
    ``dedup=False`` was A/B'd (duplicates are absorbed downstream and dedup
    costs ~4% tracklet coverage in scrums) but measured WORSE end-to-end:
    misidentified 1.38→2.62% — duplicate tracklets steal claims. Keep dedup on.
    """
    cfg = (config or TrackerConfig()).resolve()
    if camera_payload.get("frame_size") is None:
        raise KeyError("camera payload lacks frame_size")
    width, height = (int(v) for v in camera_payload["frame_size"])
    cams: dict[int, CameraParams] = {
        int(f["frame_index"]): CameraParams.from_record(f["camera"])
        for f in camera_payload["frames"]
        if f.get("passed_gate", True)
    }
    cam_fis = np.asarray(sorted(cams), dtype=int)
    dedup_cfg = DedupConfig(partial_area_ratio=2.5 if cfg.partial_player_dedup else float("inf"))
    noise_cfg = MeasurementNoiseConfig(base_pixel_std=RAW_ROWS_PIXEL_STD)
    tracker = RinkTracker(cfg, team_signal_reliable=False)
    for row in rows:
        fi = int(row["frame_index"])
        cam = cams.get(fi)
        if cam is None and len(cam_fis):
            # stride mismatch between the detections cache and the batch run:
            # take the nearest solved frame if it is within 2 frames (~33 ms).
            pos = int(np.searchsorted(cam_fis, fi))
            for k in (pos - 1, pos):
                if 0 <= k < len(cam_fis) and abs(int(cam_fis[k]) - fi) <= 2:
                    cam = cams[int(cam_fis[k])]
                    break
        if cam is None:
            continue
        h_i2r = cam.image_to_rink(width, height)
        players = []
        for d in row["detections"]:
            x1, y1, x2, y2 = d["bbox"]
            u, v = (x1 + x2) / 2.0, y2
            xy = apply_homography_points(h_i2r, np.array([[u, v]]))[0]
            players.append(
                {"bbox": list(d["bbox"]), "u": u, "v": v, "x_in": float(xy[0]), "y_in": float(xy[1]), "conf": d.get("conf")}
            )
        dets = _extract_frame_detections(
            {"players": players},
            h_i2r,
            width,
            height,
            dedup_cfg if dedup else _NO_DEDUP,
            noise_cfg,
            cfg.on_surface_margin_in,
            far_y_margin_in=cfg.far_boards_margin_in if cfg.far_bench_guard else None,
            far_bench_x_bounds=(cfg.far_bench_x_min_in, cfg.far_bench_x_max_in) if cfg.far_bench_guard else None,
            far_bench_model_y_cap_in=cfg.far_bench_model_y_cap_in,
        )
        tracker.update(fi, float(row["video_time_sec"]), dets, cam.rink_to_image(width, height), (width, height))
    return to_tracklets(tracker.finish())


# Dedup thresholds no box pair can meet: dedup_frame becomes a passthrough.
_NO_DEDUP = DedupConfig(iou_merge=1.1, iou_corroborate=1.1)


def rink_enrich_rows(rows: list[dict], camera_payload: dict) -> list[dict]:
    """Copy of detection rows with per-detection ``rink_xy`` where a trusted
    camera exists — the input the image tracker's flag-gated rink vetoes read
    (the A/B verdict: image IoU stays the PRIMARY association signal; rink
    physics act as gates). Detections on untrusted/missing camera frames get
    ``rink_xy=None`` and the vetoes stand down there.
    """
    if camera_payload.get("frame_size") is None:
        raise KeyError("camera payload lacks frame_size")
    width, height = (int(v) for v in camera_payload["frame_size"])
    cams: dict[int, CameraParams] = {
        int(f["frame_index"]): CameraParams.from_record(f["camera"])
        for f in camera_payload["frames"]
        if f.get("passed_gate", True)
    }
    cam_fis = np.asarray(sorted(cams), dtype=int)
    out_rows: list[dict] = []
    for row in rows:
        fi = int(row["frame_index"])
        cam = cams.get(fi)
        if cam is None and len(cam_fis):
            pos = int(np.searchsorted(cam_fis, fi))
            for k in (pos - 1, pos):
                if 0 <= k < len(cam_fis) and abs(int(cam_fis[k]) - fi) <= 2:
                    cam = cams[int(cam_fis[k])]
                    break
        if cam is None:
            out_rows.append(dict(row, detections=[dict(d, rink_xy=None) for d in row["detections"]]))
            continue
        h_i2r = cam.image_to_rink(width, height)
        dets = []
        for d in row["detections"]:
            x1, y1, x2, y2 = d["bbox"]
            xy = apply_homography_points(h_i2r, np.array([[(x1 + x2) / 2.0, y2]]))[0]
            dets.append(dict(d, rink_xy=(float(xy[0]), float(xy[1]))))
        out_rows.append(dict(row, detections=dets))
    return out_rows


def to_tracklets(tracks: list[RinkTrack]):
    """Export ``identity.tracker.Tracklet`` objects (the purity-profile contract).

    The identity label factory consumes ``Tracklet``/``TrackFrame``. Real observations become real frames; the tracker's coasted frames
    map to ``interpolated`` frames so they never become crops.
    """
    from deephockeyvision.identity.tracker import TrackFrame, Tracklet

    out = []
    for tr in tracks:
        tracklet = Tracklet(tr.track_id)
        for o in tr.obs:
            tracklet.frames.append(
                TrackFrame(
                    frame_index=o.frame_index,
                    video_time_sec=o.video_time_sec,
                    bbox=tuple(float(v) for v in o.bbox),
                    confidence=o.conf,
                    interpolated=o.interpolated,
                )
            )
        out.append(tracklet)
    return out
