import math

from deephockeyvision.alignment.temporal.config import rink_geometry
from deephockeyvision.visualization.game_track_viewer import (
    _HrnetFrameCache,
    _PAGE,
    _next_segmentation_frame,
    _proxy_spec,
    _segment_data_from_payload,
)


def test_proxy_spec_preserves_sampled_frame_timeline() -> None:
    spec = _proxy_spec(
        {
            "fps": 60.0,
            "stride": 2,
            "frame_indices": list(range(36120, 37501, 2)),
        }
    )

    assert spec["first_frame"] == 36120
    assert spec["last_frame"] == 37500
    assert spec["output_fps"] == 30.0
    assert spec["output_frames"] == 691
    assert spec["source_start_sec"] == 602.0
    # Frames are selected by decoder frame NUMBER. The previous timestamp seek
    # (-ss (first+1)/fps + the fps filter) put every proxy frame 3 source frames
    # late, so the whole overlay read ~50ms behind the picture. Never reintroduce
    # a timestamp-based seek here, and never "correct" it with a constant.
    assert "input_seek_sec" not in spec
    assert spec["select_expr"] == r"between(n\,36120\,37500)*not(mod(n-36120\,2))"


def test_proxy_selects_the_exact_sampled_frames_not_a_timestamp_window() -> None:
    spec = _proxy_spec({"fps": 60.0, "stride": 4, "frame_indices": [0, 4, 8, 12]})

    # frame 0 must be selectable: the old build could not emit it at all, because
    # seeking to (0+1)/fps lands past it
    assert spec["select_expr"] == r"between(n\,0\,12)*not(mod(n-0\,4))"
    assert spec["output_frames"] == 4


def test_viewer_uses_presented_native_video_frames_for_overlay_sync() -> None:
    assert '<video id="video"' in _PAGE
    assert "requestVideoFrameCallback(videoFrameLoop)" in _PAGE
    assert "metadata.mediaTime" in _PAGE
    assert "setInterval" not in _PAGE
    assert "'/frame?" not in _PAGE


def test_viewer_has_mobile_viewport_and_touch_layout() -> None:
    assert 'name="viewport"' in _PAGE
    assert "@media (max-width: 800px)" in _PAGE
    assert "safe-area-inset-left" in _PAGE
    assert "touch-action:manipulation" in _PAGE
    assert "grid-template-columns:1fr" in _PAGE


def test_viewer_shows_unfiltered_production_and_places_playback_above_video() -> None:
    for removed_id in ("thr_cov", "thr_purity", "thr_conf"):
        assert f'id="{removed_id}"' not in _PAGE
    assert "production artifact — no UI identity filtering" in _PAGE
    broadcast = _PAGE.index("<h3>Broadcast</h3>")
    play = _PAGE.index('id="play"')
    scrub = _PAGE.index('id="scrub"')
    video = _PAGE.index('id="video_stack"')
    assert broadcast < play < scrub < video


def test_viewer_exposes_cached_pipeline_layers_and_on_demand_hrnets() -> None:
    for element_id in (
        "tracks_view",
        "dets_view",
        "xy_view",
        "camera_view",
        "puck_view",
        "puck_dets_view",
        "puck_conf_filter",
        "puck_trail",
        "seg_view",
        "run_puck_model",
        "copy_location",
        "hrnet_solve",
        "hrnet_v2",
        "run_crop_model",
        "inspector",
    ):
        assert f'id="{element_id}"' in _PAGE
    assert "runHrnet('solve')" in _PAGE
    assert "runHrnet('v2')" in _PAGE
    assert "runCropModel" in _PAGE
    assert "runPuckModel" in _PAGE
    assert "/puck-model?" in _PAGE
    assert "copyLocation" in _PAGE
    assert "camera_by_frame" in _PAGE
    assert "requestVideoFrameCallback(videoFrameLoop)" in _PAGE
    assert "puckByFi" in _PAGE
    assert "scheduleHrnet" in _PAGE


def test_viewer_exposes_background_segmentation_cache_progress() -> None:
    assert 'id="seg_cache_bar"' in _PAGE
    assert 'id="seg_cache_status"' in _PAGE
    assert "/segmentation-control?" in _PAGE
    assert "/segmentation-playhead?" in _PAGE
    assert "/segmentation-status?" in _PAGE
    assert "/hrnet-cached?" in _PAGE
    assert "/hrnet-cached-image?" in _PAGE
    assert "renderSegPlaybackFrame(actualFi)" in _PAGE
    assert "SEG_PLAYBACK_AHEAD" in _PAGE
    assert "current frame is always prioritized" in _PAGE


def test_segmentation_prefetch_prefers_forward_then_nearest_backward() -> None:
    frames = [10, 20, 30, 40]

    assert _next_segmentation_frame(frames, 25, {30}, set()) == 40
    assert _next_segmentation_frame(frames, 25, {30, 40}, set()) == 20
    assert _next_segmentation_frame(frames, 25, {10, 30, 40}, {20}) is None


def test_hrnet_cache_keys_same_frame_by_segment(tmp_path) -> None:
    checkpoint = tmp_path / "hrnet" / "best.pt"
    checkpoint.parent.mkdir()
    checkpoint.write_bytes(b"checkpoint")

    class FakeTracks:
        root = tmp_path

        def segment_data(self, segment):
            return {
                "frame_indices": [90],
                "frame_size": [1280, 720],
                "models": {"hrnet_solve": str(checkpoint)},
            }

        def video_path_for(self, segment):
            return str(tmp_path / f"segment_{segment}.mp4")

    cache = _HrnetFrameCache(FakeTracks(), checkpoint)

    assert cache.job(0, 90, "solve")["png"] != cache.job(1, 90, "solve")["png"]


def test_canonical_viewer_draws_rounded_rink_and_raw_plus_tracked_puck() -> None:
    assert "roundedRinkWorld" in _PAGE
    assert "rinkBoardPath" in _PAGE
    assert "quadraticCurveTo" in _PAGE
    assert "raw puck __PUCK_VERSION__ peaks" in _PAGE
    assert "puck tracker" in _PAGE
    assert "p.state==='coasted'" in _PAGE
    assert "drawVideoPuckDetections" in _PAGE
    assert "drawPuckScoreBadge" in _PAGE
    assert "toFixed(3)" in _PAGE
    assert "all ${peaks.length} peaks" in _PAGE


def test_production_viewer_defaults_and_puck_confidence_filter() -> None:
    assert 'id="camera_view" checked' in _PAGE
    assert 'id="puck_conf_filter" checked' in _PAGE
    assert "puckOverlayMinScore" in _PAGE
    assert "0.1:-Infinity" in _PAGE


def test_goal_payload_maps_source_tracks_into_unified_contract() -> None:
    identity = {
        "player_id": "9",
        "name": "Example Player",
        "sweater": 14,
        "team_side": "home",
        "join_purity": 0.9,
        "assign_confidence": 0.8,
    }
    payload = {
        "clip_id": "2024020001_100",
        "video_path": "clip.mp4",
        "frame_size": [1280, 720],
        "source_fps": 60.0,
        "stride": 1,
        "model": "solve.pt",
        "frames": [
            {
                "frame_index": 10,
                "video_time_sec": 1 / 6,
                "players": [
                    {
                        "track_id": 7,
                        "bbox": [10, 20, 30, 60],
                        "team": "home",
                        "team_conf": 0.9,
                        "conf": 0.8,
                        "x_in": 100,
                        "y_in": 200,
                    }
                ],
            }
        ],
        "tracks": [
            {
                "track_id": 20,
                "team": "home",
                "identity": identity,
                "frames": [
                    {
                        "frame_index": 10,
                        "x_in": 101,
                        "y_in": 201,
                        "vx_in_s": 1,
                        "vy_in_s": 2,
                        "interpolated": False,
                        "ambiguous": False,
                    }
                ],
            }
        ],
    }
    baseline = {
        "tracks": [
            {
                "track_id": 7,
                "team": "home",
                "identity": {**identity, "name": "Old Name"},
                "frames": [{"frame_index": 10, "x_in": 101, "y_in": 201}],
            }
        ]
    }
    puck_track = {
        "checkpoint": "puck.pt",
        "n_segments": 1,
        "detector_frames": [
            {
                "fi": 10,
                "t": 1 / 6,
                "peaks": [{"u": 22, "v": 52, "score": 0.65}],
                "rink_candidates": [
                    {"u": 22, "v": 52, "x": 112, "y": 212, "score": 0.65}
                ],
            }
        ],
        "frames": [
            {
                "fi": 10,
                "t": 1 / 6,
                "x": 111,
                "y": 211,
                "vx": 3,
                "vy": 4,
                "sigma": 8,
                "state": "tracked",
                "score": 0.7,
            }
        ],
    }

    data = _segment_data_from_payload(
        payload,
        0,
        mode="goal_clip",
        puck_track_payload=puck_track,
        compare_payload=baseline,
    )

    assert data["mode"] == "goal_clip"
    assert data["clip_id"] == "2024020001_100"
    assert data["by_frame"]["10"][0]["t"] == 20
    assert data["by_frame"]["10"][0]["source_t"] == 7
    assert data["by_frame"]["10"][0]["compare_name"] == "Old Name #14"
    assert not any(key.startswith("edge") for key in data)  # extensions add their own keys
    assert data["puck_track"]["checkpoint"] == "puck.pt"
    assert data["puck_track"]["by_frame"]["10"]["state"] == "tracked"
    assert data["puck_track"]["detector_by_frame"]["10"]["peaks"][0]["score"] == 0.65


def test_identity_label_surfaces_roster_position_when_present() -> None:
    from deephockeyvision.visualization.game_track_viewer import _identity_text

    assert _identity_text({"name": "A Goalie", "sweater": 30, "position": "G"}) == "A Goalie #30 (G)"
    assert _identity_text({"name": "A Skater", "sweater": 8}) == "A Skater #8"
    assert _identity_text({"sweater": 8, "position": "D"}) == "#8 (D)"
    assert _identity_text({}) is None


def test_puck_overlay_survives_a_camera_puck_sample_lattice_mismatch() -> None:
    """The puck is tracked on its own lattice (stride 2 from the window's
    first frame); the camera payload carries the camera lattice (stride 4
    in production). When the window starts on an odd frame the two never
    coincide, and an exact-fi join silently dropped the ENTIRE tracked-puck
    overlay while raw peaks kept rendering. Snap to the nearest sample."""
    payload = {
        "clip_id": "c",
        "video_path": "clip.mp4",
        "frame_size": [1280, 720],
        "source_fps": 60.0,
        "stride": 4,
        "frames": [{"frame_index": 12, "video_time_sec": 0.2, "players": []}],
        "tracks": [],
    }
    puck_track = {
        "checkpoint": "puck.pt",
        "n_segments": 1,
        "detector_frames": [{"fi": 11, "t": 0.183, "peaks": [], "rink_candidates": []}],
        "frames": [{"fi": 11, "t": 0.183, "x": 100, "y": 50, "vx": 0, "vy": 0,
                    "sigma": 9, "state": "tracked", "score": 0.4}],
    }
    data = _segment_data_from_payload(payload, 0, mode="goal_clip",
                                      puck_track_payload=puck_track)
    row = data["puck_track"]["by_frame"]["12"]
    assert row["state"] == "tracked"
    assert row["puck_fi"] == 11          # provenance: which sample was used
    assert row["x"] == 100

    # the RAW PEAKS need the same snap. They were looked up by exact fi, so on
    # every clip whose detector lattice is phase-offset the cyan layer rendered
    # nothing at all -- silently, because "no peaks" and "never looked up" look
    # identical on screen.
    det = data["puck_track"]["detector_by_frame"]["12"]
    assert det["det_fi"] == 11               # provenance: which sample was used
    assert det["peaks"] == []

    # a sample further away than one camera step must NOT be borrowed
    puck_track["frames"][0]["fi"] = 40
    puck_track["detector_frames"][0]["fi"] = 40
    far = _segment_data_from_payload(payload, 0, mode="goal_clip",
                                     puck_track_payload=puck_track)
    assert "12" not in (far["puck_track"] or {}).get("by_frame", {})
    assert "12" not in (far["puck_track"] or {}).get("detector_by_frame", {})


def test_prior_inferred_picker_rides_its_own_lane_on_the_camera_lattice() -> None:
    """The picker lane. The picker emits on the stride-2 funnel lattice, so it
    needs the same nearest-fi snap the tracked puck does, and it must stay in
    a lane of its own — a 72-in report surface must never be mistaken for, or
    merged into, the 24-in product trajectory."""
    payload = {
        "clip_id": "c",
        "video_path": "clip.mp4",
        "frame_size": [1280, 720],
        "source_fps": 60.0,
        "stride": 4,
        "frames": [
            {
                "frame_index": 12,
                "video_time_sec": 0.2,
                "players": [],
                # a realistic broadcast pose (centre-ice gantry, z up = -ve)
                "camera": {
                    "center_inches": [1200.0, 2100.0, -400.0],
                    "target_xy_inches": [1200.0, 510.0],
                    "fov_deg": 30.0,
                    "roll_deg": 0.0,
                },
            }
        ],
        "tracks": [],
    }
    prior = {
        "clip_id": "c",
        "version": "prior_inferred_v001",
        "tau": 0.26,
        "n_lattice_frames": 100,
        "n_silent_frames": 40,
        "n_scored": 38,
        "n_inferred": 1,
        "frames": [{"fi": 11, "t": 0.183, "x": 100.0, "y": 50.0,
                    "prob": 0.93, "source": "mode"}],
    }
    data = _segment_data_from_payload(payload, 0, mode="goal_clip",
                                      prior_inferred_payload=prior)
    lane = data["prior_inferred"]
    assert lane["n_inferred"] == 1 and lane["n_silent_frames"] == 40
    row = lane["by_frame"]["12"]
    assert row["prior_fi"] == 11          # provenance: which sample was used
    assert row["source"] == "mode" and row["prob"] == 0.93
    assert math.isfinite(row["u"]) and math.isfinite(row["v"])  # projected for video
    # the product lane is untouched by construction
    assert data["puck_track"] is None

    # a sample further away than one camera step must NOT be borrowed
    prior["frames"][0]["fi"] = 40
    far = _segment_data_from_payload(payload, 0, mode="goal_clip",
                                     prior_inferred_payload=prior)
    assert far["prior_inferred"] is None


def test_viewer_renders_the_picker_as_a_distinct_toggleable_lane() -> None:
    from deephockeyvision.visualization.game_track_viewer import _PAGE

    assert 'id="prior_view" checked' in _PAGE
    assert "priorByFi" in _PAGE
    assert "drawVideoPrior" in _PAGE
    # source-coded marker: candidate / mode / coast must be tellable apart
    assert "p.source==='coast'" in _PAGE and "p.source==='mode'" in _PAGE
    # and it must not reuse the tracker's orange
    assert "const PRIOR_COLOR='#c084fc'" in _PAGE


def test_latent_consensus_rides_a_second_silent_frame_lane() -> None:
    """The latent consensus answers the same tracker-silent frames
    as the picker but is a different model family, so it gets a lane of its
    own — same nearest-fi snap, never merged into the picker's or the
    tracker's rows."""
    payload = {
        "clip_id": "c",
        "video_path": "clip.mp4",
        "frame_size": [1280, 720],
        "source_fps": 60.0,
        "stride": 4,
        "frames": [
            {
                "frame_index": 12,
                "video_time_sec": 0.2,
                "players": [],
                "camera": {
                    "center_inches": [1200.0, 2100.0, -400.0],
                    "target_xy_inches": [1200.0, 510.0],
                    "fov_deg": 30.0,
                    "roll_deg": 0.0,
                },
            }
        ],
        "tracks": [],
    }
    prior = {
        "version": "prior_inferred_v001", "tau": 0.26,
        "n_silent_frames": 40, "n_inferred": 1,
        "frames": [{"fi": 11, "t": 0.183, "x": 100.0, "y": 50.0,
                    "prob": 0.93, "source": "mode"}],
    }
    latent = {
        "clip_id": "c",
        "version": "latent_inferred_v001",
        "tau": None,
        "n_lattice_frames": 100,
        "n_silent_frames": 40,
        "n_scored": 40,
        "n_inferred": 1,
        "n_scoreable": 0,
        "train_game": True,
        "frames": [{"fi": 13, "t": 0.217, "x": 220.0, "y": 80.0,
                    "prob": 0.61, "spread_in": 18.5, "source": "latent",
                    "scoreable": False}],
    }
    data = _segment_data_from_payload(payload, 0, mode="goal_clip",
                                      prior_inferred_payload=prior,
                                      latent_inferred_payload=latent)
    lane = data["latent_inferred"]
    assert lane["version"] == "latent_inferred_v001"
    assert lane["n_inferred"] == 1 and lane["n_silent_frames"] == 40
    row = lane["by_frame"]["12"]
    assert row["latent_fi"] == 13         # provenance: which sample was used
    assert row["spread_in"] == 18.5 and row["prob"] == 0.61
    # a live frame the lane answered but no reference data can grade must stay legible
    # as such, and a train-game clip must announce itself
    assert row["scoreable"] is False
    assert lane["n_scoreable"] == 0 and lane["train_game"] is True
    assert math.isfinite(row["u"]) and math.isfinite(row["v"])
    # the two report lanes and the product lane stay separate
    prior_row = data["prior_inferred"]["by_frame"]["12"]
    assert (prior_row["x"], prior_row["y"]) != (row["x"], row["y"])
    assert data["puck_track"] is None

    # a sample further away than one camera step must NOT be borrowed
    latent["frames"][0]["fi"] = 40
    far = _segment_data_from_payload(payload, 0, mode="goal_clip",
                                     latent_inferred_payload=latent)
    assert far["latent_inferred"] is None


def test_viewer_renders_the_latent_lane_as_a_distinct_toggleable_lane() -> None:
    from deephockeyvision.visualization.game_track_viewer import _PAGE

    assert 'id="latent_view" checked' in _PAGE
    assert "latentByFi" in _PAGE
    assert "drawVideoLatent" in _PAGE
    # agreement-coded marker: the family spread must be tellable at a glance
    assert "p.spread_in" in _PAGE
    # ungradable frames and train games must be stated, never implied
    assert "gradable)" in _PAGE and "TRAIN GAME" in _PAGE
    # and it must not reuse the picker's violet or the tracker's orange
    assert "const LATENT_COLOR='#f472b6'" in _PAGE


def test_legacy_graph_payload_does_not_guess_detection_lineage_from_colliding_id() -> None:
    payload = {
        "frame_size": [1280, 720],
        "source_fps": 60.0,
        "stride": 1,
        "model": "solve.pt",
        "identity_graph_product": {"status": "accepted"},
        "frames": [
            {
                "frame_index": 10,
                "video_time_sec": 1 / 6,
                "players": [{"track_id": 7, "bbox": [10, 20, 30, 60], "x_in": 900, "y_in": 700}],
            }
        ],
        "tracks": [
            {
                "track_id": 7,
                "team": "home",
                "identity": {"player_id": "9", "name": "Wrong Collision", "team_side": "home"},
                "frames": [
                    {
                        "frame_index": 10,
                        "x_in": 100,
                        "y_in": 200,
                        "vx_in_s": 0,
                        "vy_in_s": 0,
                        "interpolated": False,
                        "ambiguous": False,
                    }
                ],
            }
        ],
    }

    legacy = _segment_data_from_payload(payload, 0)
    assert legacy["by_frame"]["10"][0]["t"] is None

    payload["track_lineage_version"] = "stable_track_ids_v1"
    repaired = _segment_data_from_payload(payload, 0)
    assert repaired["by_frame"]["10"][0]["t"] == 7


def test_camera_fit_uses_canonical_end_zone_faceoff_centres() -> None:
    circles = rink_geometry()["faceoff"]["end_circles"]
    assert [(c["x"], c["y"]) for c in circles] == [
        (372.0, 246.0),
        (372.0, 774.0),
        (2028.0, 246.0),
        (2028.0, 774.0),
    ]
    assert "faceoff.end_circles" in _PAGE
    assert "[[510,255]" not in _PAGE


def test_camera_fit_clips_rink_lines_at_the_horizon() -> None:
    # A rink point behind the camera still divides to a finite (mirrored) pixel,
    # so the old draw joined it to a visible vertex and painted a line straight
    # across the frame (2024021008_820 frame 721: 276 of 930 frames affected).
    assert "function fitFrontSign(" in _PAGE
    assert "function drawFitLine(" in _PAGE
    assert "function hprojectH(" in _PAGE
    # the front/behind test must be signed off the aim point, since H's overall
    # sign is arbitrary and w>0 is only "in front" by convention
    assert "c.target||[g.length/2,g.width/2]" in _PAGE
    # drawCameraFit must go through the clipping helper, never project raw
    # vertices straight into a polyline again
    fit = _PAGE[_PAGE.index("function drawCameraFit("):]
    fit = fit[: fit.index("\nfunction ")]
    assert "drawFitLine(c.h,line,sgn)" in fit
    assert "hproject(" not in fit
    assert "lineTo" not in fit


def test_viewer_offers_slow_motion_playback_speeds() -> None:
    assert 'id="speed"' in _PAGE
    for rate in ("0.1", "0.25", "0.5", "1", "2", "4"):
        assert f'<option value="{rate}"' in _PAGE
    assert 'value="1" selected' in _PAGE
    assert "video.playbackRate=Number(speedSel.value)||1" in _PAGE
    # loadSeg rebuilds the media element, so the speed has to be re-applied on
    # every clip load or it silently snaps back to 1x
    meta = _PAGE[_PAGE.index("video.addEventListener('loadedmetadata'"):]
    assert "applySpeed();" in meta[: meta.index("});")]


def test_rink_view_names_each_player_once_per_frame() -> None:
    # attach_identities tolerates ~2 s of overlap between two tracks holding one
    # identity, so a fragmented player legitimately carries his name on two
    # concurrent tracks. Drawing both put "two Kirby Dachs" on the ice
    # (2024020591_125 frame 930), so the viewer renders one per player per frame.
    assert "function rankIdentityTracks(" in _PAGE
    assert "function identityShownAt(" in _PAGE
    assert "rankIdentityTracks(d.tracks);" in _PAGE
    # both panes must go through the per-frame check, not the bare identity test
    assert "ok=identityShownAt(t,fi)" in _PAGE
    assert "const ok=identityShownAt(t,fi);" in _PAGE
    assert "ok=identOk(t.identity)" not in _PAGE
    # the ranking is computed once per clip; a per-frame contest would flicker
    # the label between the two dots
    rank = _PAGE[_PAGE.index("function rankIdentityTracks("):]
    rank = rank[: rank.index("\nfunction identityShownAt")]
    assert "id.inherited" in rank
    assert "join_frames" in rank


def test_inferred_sidecar_cut_uses_the_sidecars_own_default() -> None:
    """Occupancy sidecars answer every silent frame with a confidence
    and carry their default cut; the picker's rows are already cut at
    its tau and must pass through untouched."""
    from deephockeyvision.visualization.game_track_viewer import cut_inferred_sidecar

    occupancy = {
        "version": "occupancy_inferred_v001", "default_min_prob": 0.8,
        "n_silent_frames": 3, "n_inferred": 3,
        "frames": [{"fi": 10, "x": 1.0, "y": 2.0, "prob": 0.95},
                   {"fi": 12, "x": 1.0, "y": 2.0, "prob": 0.79},
                   {"fi": 14, "x": 1.0, "y": 2.0, "prob": 0.80}],
    }
    shown = cut_inferred_sidecar(occupancy)
    assert [row["fi"] for row in shown["frames"]] == [10, 14]
    assert shown["n_inferred"] == 2 and shown["tau"] == 0.8 and shown["n_silent_frames"] == 3
    assert len(occupancy["frames"]) == 3                      # the input is not modified
    assert [row["fi"] for row in cut_inferred_sidecar(occupancy, 0.0)["frames"]] == [10, 12, 14]
    assert [row["fi"] for row in cut_inferred_sidecar(occupancy, 0.9)["frames"]] == [10]

    picker = {"version": "prior_inferred_v001", "tau": 0.26, "n_inferred": 1,
              "frames": [{"fi": 11, "x": 1.0, "y": 2.0, "prob": 0.3}]}
    assert cut_inferred_sidecar(picker) is picker


def test_public_page_carries_no_extension_layers() -> None:
    from deephockeyvision.visualization.game_track_viewer import _render_page

    page = _render_page("2026020001", extensions=())
    assert "__EXT_" not in page and "__GAME__" not in page
    assert "const HV_EXT=[];" in page
    for hook in ("e.drawVideo(fi)", "e.drawRink(fi)", "e.stats?e.stats()", "ext.puckReference(fi)"):
        assert hook in page


def test_viewer_never_names_an_extension() -> None:
    import ast
    from pathlib import Path

    from deephockeyvision.visualization import game_track_viewer, viewer_extensions

    names = {m.__name__.rsplit(".", 1)[1] for m in viewer_extensions.load()}
    source = Path(game_track_viewer.__file__).read_text(encoding="utf-8")
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            imported = [a.name for a in node.names] + [getattr(node, "module", "") or ""]
            assert not any(name in names for part in imported for name in part.split("."))


def test_merge_puck_track_prefers_retracked_and_preserves_detector_peaks() -> None:
    from deephockeyvision.visualization.game_track_viewer import merge_puck_track_payload

    base = {
        "checkpoint": "puck_net_v012.pt",
        "n_segments": 3,
        "frames": [{"fi": 100, "t": 1.67, "x": 1900.0, "y": 700.0, "state": "coasted"}],
        "detector_frames": [{"fi": 100, "t": 1.67, "peaks": [{"u": 500, "v": 300, "score": 0.42}]}],
    }
    retracked = {
        "entity_puck_model_version": "entity_puck_p6_v001",
        "n_segments": 1,
        "frames": [{"fi": 104, "t": 1.73, "x": 1200.0, "y": 510.0, "state": "tracked", "score": 0.61}],
    }
    merged = merge_puck_track_payload(retracked, base)
    assert merged is not None
    assert merged["puck_source"] == "entity_retrack"
    assert merged["entity_puck_model_version"] == "entity_puck_p6_v001"
    assert [f["fi"] for f in merged["frames"]] == [104]
    assert len(merged["detector_frames"]) == 1
    assert merged["checkpoint"] == "puck_net_v012.pt"
    assert merge_puck_track_payload(None, base) is base


def test_entity_puck_to_inferred_sidecar_and_silent_filtering() -> None:
    from deephockeyvision.visualization.game_track_viewer import (
        entity_puck_to_inferred_sidecar,
        filter_inferred_for_silent_puck,
    )

    retracked = {
        "entity_puck_model_version": "entity_puck_p6_v001",
        "frames": [{"fi": 60, "t": 1.0, "x": 1000.0, "y": 500.0, "state": "tracked"}],
    }
    ep_clip = {
        "provenance": {"model_version": "entity_puck_p6_v001"},
        "frames": [
            {"t": 1.0, "x_in": 1000.0, "y_in": 500.0, "puck_conf": 0.99, "retracked_puck_state": 1, "non_broadcast": False},
            {"t": 1.1, "x_in": 1050.0, "y_in": 520.0, "puck_conf": 0.84, "retracked_puck_state": 0, "non_broadcast": False},
            {"t": 1.2, "x_in": 1060.0, "y_in": 525.0, "puck_conf": 0.90, "retracked_puck_state": 0, "non_broadcast": True},
        ],
    }
    sidecar = entity_puck_to_inferred_sidecar(ep_clip, fps=60.0, puck_track_payload=retracked)
    assert sidecar is not None
    assert sidecar["version"] == "entity_puck:entity_puck_p6_v001"
    assert sidecar["snap_tol_frames"] == 3
    assert [r["fi"] for r in sidecar["frames"]] == [66]
    assert sidecar["frames"][0]["source"] == "entity_puck"

    occ = {
        "version": "occupancy_inferred_v002",
        "n_silent_frames": 2,
        "frames": [
            {"fi": 60, "t": 1.0, "x": 990.0, "y": 500.0, "prob": 0.9, "source": "occupancy"},
            {"fi": 72, "t": 1.2, "x": 1080.0, "y": 530.0, "prob": 0.9, "source": "occupancy"},
        ],
    }
    filtered = filter_inferred_for_silent_puck(occ, retracked)
    assert filtered is not None
    assert [r["fi"] for r in filtered["frames"]] == [72]


def test_game_tracks_prefers_retracked_puck_and_entity_puck_inferred(tmp_path) -> None:
    import json
    from deephockeyvision.visualization.game_track_viewer import GameTracks

    game_id = "2026029999"
    gdir = tmp_path / "2026-2027" / "fullseason" / "intermediate" / "identity" / "games" / game_id
    for sub in ("tracks", "puck", "puck_retracked", "entity_puck", "occupancy_inferred"):
        (gdir / sub).mkdir(parents=True)

    tracks_doc = {
        "clip_id": f"{game_id}_seg0000",
        "frame_size": [1280, 720],
        "source_fps": 60.0,
        "stride": 4,
        "frames": [
            {"frame_index": 60, "video_time_sec": 1.0, "players": []},
            {"frame_index": 64, "video_time_sec": 1.0667, "players": []},
            {"frame_index": 68, "video_time_sec": 1.1333, "players": []},
        ],
        "tracks": [],
    }
    (gdir / "tracks" / f"{game_id}_seg0000.tracks.json").write_text(json.dumps(tracks_doc), encoding="utf-8")
    (gdir / "puck" / f"{game_id}_seg0000.puck.json").write_text(json.dumps({
        "checkpoint": "puck_net_v012.pt",
        "n_segments": 1,
        "frames": [{"fi": 64, "t": 1.0667, "x": 2000.0, "y": 800.0, "state": "coasted"}],
        "detector_frames": [{"fi": 60, "t": 1.0, "peaks": [{"u": 100, "v": 100, "score": 0.5}]}],
    }), encoding="utf-8")
    (gdir / "puck_retracked" / f"{game_id}_seg0000.puck.json").write_text(json.dumps({
        "entity_puck_model_version": "entity_puck_p6_v001",
        "n_segments": 1,
        "frames": [{"fi": 60, "t": 1.0, "x": 1200.0, "y": 510.0, "state": "tracked", "score": 0.7}],
    }), encoding="utf-8")
    (gdir / "entity_puck" / f"{game_id}_seg0000.json").write_text(json.dumps({
        "provenance": {"model_version": "entity_puck_p6_v001"},
        "frames": [
            {"fi": 60, "t": 1.0, "x": 1200.0, "y": 510.0, "prob": 0.99, "source": "entity_puck", "retracked_puck_state": 1, "non_broadcast": False},
            {"fi": 66, "t": 1.1, "x": 1250.0, "y": 520.0, "prob": 0.88, "source": "entity_puck", "retracked_puck_state": 0, "non_broadcast": False},
        ],
    }), encoding="utf-8")

    gt = GameTracks(game_id, 2026, tmp_path)
    seg = gt.segment_data(0)
    assert seg is not None
    assert seg["puck_track"]["model_version"] == "entity_puck_p6_v001"
    assert list(seg["puck_track"]["by_frame"].keys()) == ["60"]
    assert "60" in seg["puck_track"]["detector_by_frame"]
    assert seg["prior_inferred"] is not None
    assert seg["prior_inferred"]["version"] == "entity_puck:entity_puck_p6_v001"
    assert "64" in seg["prior_inferred"]["by_frame"]
    assert "68" in seg["prior_inferred"]["by_frame"]
    assert "60" not in seg["prior_inferred"]["by_frame"]


def test_hrnet_variants_fall_back_for_cross_machine_solve_path(tmp_path) -> None:
    local_v2 = tmp_path / "best.pt"
    local_v2.write_bytes(b"stub")

    class _FakeGT:
        root = tmp_path

        def segment_data(self, _seg):
            return {"models": {"hrnet_solve": "/nonexistent/worker/models/hrnet_missing.pt"}}

    cache = _HrnetFrameCache(_FakeGT(), local_v2)
    assert cache.variants(0)["solve"] == local_v2
