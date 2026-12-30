"""Unit tests for self-supervised per-game jersey-color team recovery and blind-mode hardening."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from deephockeyvision.tracking.blind_jersey_color import (
    DESCRIPTOR_DIM,
    TRANSIENT_DESC_KEY,
    BlindJerseyColorConfig,
    JerseyDescriptorStore,
    calibrate_blind_jersey_color_from_store,
    extract_jersey_descriptor,
    extract_jersey_descriptors_batch,
    fit_blind_jersey_color_model,
    resize_torso_patch,
    score_payloads_from_store,
    strip_transient_jersey_keys,
)
from deephockeyvision.tracking.game_tracks import (
    label_teams_from_names,
    split_identity_chimeras,
)
from deephockeyvision.video.trimmed_recording import (
    extract_game_relative_video_suffix,
    is_direct_video_file,
    resolve_local_video_in_roots,
)


def _make_jersey_patch(bgr: tuple[int, int, int], rng: np.random.Generator, size: int = 32) -> np.ndarray:
    patch = np.full((size, size, 3), bgr, dtype=np.float32)
    # Add realistic white number stripe in the middle and slight lighting/noise variation
    patch[8:22, 11:21] = (238, 238, 238)
    patch += rng.normal(0.0, 10.0, size=patch.shape)
    return np.clip(patch, 0, 255).astype(np.uint8)


def test_lab_hsv_descriptor_and_player_disjoint_cv_separates_two_colored_teams():
    rng = np.random.default_rng(42)
    # Synthetic color-vs-color game: home = crimson red (BGR 35, 30, 195), away = gold (BGR 35, 195, 230)
    patches = []
    labels = []
    pids = []
    for p_idx in range(8):
        for _ in range(20):
            patches.append(resize_torso_patch(_make_jersey_patch((35, 30, 195), rng)))
            labels.append(1)
            pids.append(f"H{p_idx}")
        for _ in range(20):
            patches.append(resize_torso_patch(_make_jersey_patch((35, 195, 230), rng)))
            labels.append(0)
            pids.append(f"A{p_idx}")

    X = extract_jersey_descriptors_batch(patches)
    assert X.shape == (320, DESCRIPTOR_DIM)
    assert np.all(np.isfinite(X))
    # Single-crop wrapper matches batch path
    single = extract_jersey_descriptor(patches[0])
    assert single is not None
    assert np.allclose(single, X[0], atol=1e-5)

    fit = fit_blind_jersey_color_model(
        X,
        np.asarray(labels, dtype=np.int32),
        np.asarray(pids, dtype=object),
        cfg=BlindJerseyColorConfig(min_cv_balanced_acc=0.85),
    )
    assert fit.activated is True
    assert fit.model is not None
    assert fit.cv_balanced_acc is not None and fit.cv_balanced_acc >= 0.98
    assert fit.cv_player_balanced_acc is not None and fit.cv_player_balanced_acc >= 0.99
    assert fit.n_home_players == 8 and fit.n_away_players == 8
    assert fit.n_home_crops == 160 and fit.n_away_crops == 160

    probs = fit.model.predict_home_proba(X)
    y_arr = np.asarray(labels, dtype=np.int32)
    assert float(np.mean(probs[y_arr == 1] > 0.85)) >= 0.98
    assert float(np.mean(probs[y_arr == 0] < 0.15)) >= 0.98


def test_blind_jersey_color_fails_closed_when_colors_indistinguishable_or_sparse():
    rng = np.random.default_rng(7)
    # Indistinguishable dark jerseys with realistic arena lighting variation -> CV ~0.50 -> must fail closed (<0.85)
    patches = []
    labels = []
    pids = []
    for p_idx in range(6):
        for _ in range(20):
            shift = float(rng.normal(0.0, 12.0))
            base = tuple(int(np.clip(c + shift, 5, 240)) for c in (30, 28, 26))
            patches.append(resize_torso_patch(_make_jersey_patch(base, rng)))
            labels.append(1)
            pids.append(f"H{p_idx}")
        for _ in range(20):
            shift = float(rng.normal(0.0, 12.0))
            base = tuple(int(np.clip(c + shift, 5, 240)) for c in (30, 28, 26))
            patches.append(resize_torso_patch(_make_jersey_patch(base, rng)))
            labels.append(0)
            pids.append(f"A{p_idx}")

    X = extract_jersey_descriptors_batch(patches)
    fit = fit_blind_jersey_color_model(
        X,
        np.asarray(labels, dtype=np.int32),
        np.asarray(pids, dtype=object),
        cfg=BlindJerseyColorConfig(min_cv_balanced_acc=0.85),
    )
    assert fit.activated is False
    assert fit.model is None
    assert "cv_below_threshold" in fit.reason

    # Too few players -> must fail closed
    fit_sparse = fit_blind_jersey_color_model(
        X[:80],
        np.asarray(labels[:80], dtype=np.int32),
        np.asarray(pids[:80], dtype=object),
    )
    assert fit_sparse.activated is False
    assert fit_sparse.reason == "insufficient_calibration_data"


def test_label_teams_from_names_neutralizes_untracked_and_unnamed_preserves_ref_and_camera():
    payload = {
        "tracks": [
            {
                "track_id": 1,
                "team": "home",
                "clf": {"pred": "home", "probs": [0.95, 0.05, 0.0, 0.0]},
                "identity": {"player_id": 8481481, "name": "AwaySkater", "team_side": "away"},
            },
            {
                "track_id": 2,
                "team": "home",
                "clf": {"pred": "home", "probs": [0.92, 0.08, 0.0, 0.0]},
                "identity": None,
            },
            {
                "track_id": 3,
                "team": "ref",
                "clf": {"pred": "ref", "probs": [0.0, 0.0, 0.99, 0.01]},
                "identity": None,
            },
            {
                "track_id": 4,
                "team": "home",
                "camera_persistence": True,
                "clf": {"pred": "home", "probs": [0.6, 0.1, 0.1, 0.2]},
                "identity": None,
            },
        ],
        "frames": [
            {
                "frame_index": 100,
                "players": [
                    {"track_id": 1, "clf": "home", "team": "home"},
                    {"track_id": 2, "clf": "home", "team": "home"},
                    {"track_id": 3, "clf": "ref", "team": "ref"},
                    {"track_id": None, "clf": "home", "team": "home"},
                    {"clf": "away", "team": "away"},
                    {"track_id": None, "clf": "ref", "team": "ref"},
                    {"track_id": None, "clf": "not_on_ice", "team": "not_on_rink"},
                ],
            }
        ],
    }
    n_unk = label_teams_from_names(payload)
    assert n_unk == 1
    assert payload["tracks"][0]["team"] == "away"
    assert payload["tracks"][1]["team"] == "unknown"
    assert payload["tracks"][2]["team"] == "ref"
    assert payload["tracks"][3]["team"] == "not_on_rink"

    pls = payload["frames"][0]["players"]
    assert pls[0]["team"] == "away" and pls[0]["clf"] == "away"
    assert pls[1]["team"] == "unknown" and pls[1]["clf"] == "unknown"
    assert pls[2]["team"] == "ref" and pls[2]["clf"] == "ref"
    # Untracked raw home/away leaks are neutralized to unknown
    assert pls[3]["team"] == "unknown" and pls[3]["clf"] == "unknown"
    assert pls[4]["team"] == "unknown" and pls[4]["clf"] == "unknown"
    # Untracked ref and not_on_ice stay untouched
    assert pls[5]["team"] == "ref" and pls[5]["clf"] == "ref"
    assert pls[6]["team"] == "not_on_rink" and pls[6]["clf"] == "not_on_ice"


def test_split_identity_chimeras_blind_cross_team_fallback_and_normal_parity():
    def _build_scene():
        tr = {
            "track_id": 10,
            "team": "home",
            "clf": {"pred": "home", "probs": [0.99, 0.01, 0.0, 0.0]},
            "start_frame": 0,
            "end_frame": 100,
            "frames": [
                {"frame_index": fi, "x_in": 200.0, "y_in": 500.0, "interpolated": False}
                for fi in range(0, 104, 4)
            ],
        }
        payload = {
            "frame_size": [1280, 720],
            "source_fps": 60.0,
            "tracks": [tr],
            "frames": [
                {
                    "frame_index": fi,
                    "players": [{"track_id": 10, "bbox": [400.0, 250.0, 460.0, 350.0], "clf": "home"}],
                }
                for fi in range(0, 104, 4)
            ],
            "n_tracks": 1,
        }
        # Home player owns 16 frames (0..60), then high-conf away player owns 8 frames (68..96)
        seg = {
            "identity_frame_width": 1280,
            "tracklets": [
                {
                    "tracklet_id": 1,
                    "status": "player",
                    "player_id": 101,
                    "sweater": 24,
                    "name": "HomeSkater",
                    "team_side": "home",
                    "confidence": 0.99,
                    "frames": [[fi, 400.0, 250.0, 460.0, 350.0, False] for fi in range(0, 64, 4)],
                },
                {
                    "tracklet_id": 2,
                    "status": "player",
                    "player_id": 202,
                    "sweater": 46,
                    "name": "AwaySkater",
                    "team_side": "away",
                    "confidence": 0.98,
                    "frames": [[fi, 400.0, 250.0, 460.0, 350.0, False] for fi in range(68, 100, 4)],
                },
            ],
        }
        return payload, seg

    # Normal mode (blind=False): 8 frames < ID_SPLIT_MIN_RUN (12), exact parity (no cut)
    p_norm, seg_norm = _build_scene()
    assert split_identity_chimeras(p_norm, seg_norm, identity_width=1280.0, blind=False) == 0
    assert len(p_norm["tracks"]) == 1

    # Blind mode (blind=True): high-conf opposite-team 8-frame switch splits cleanly
    p_blind, seg_blind = _build_scene()
    assert split_identity_chimeras(p_blind, seg_blind, identity_width=1280.0, blind=True) == 1
    assert len(p_blind["tracks"]) == 2


def test_resolve_local_video_in_roots_prefers_remapped_mp4_over_m3u8(tmp_path: Path):
    gid = "2026020223"
    trim = "47dac848175cceb9071d3fadf0a68fbd"
    root_a = tmp_path / "root_a"
    root_b = tmp_path / "root_b"
    mp4 = root_b / gid / trim / "recording.mp4"
    mp4.parent.mkdir(parents=True)
    mp4.write_bytes(b"mp4-placeholder")
    m3u8 = tmp_path / "playlists" / gid / "stream.m3u8"
    m3u8.parent.mkdir(parents=True)
    m3u8.write_text("#EXTM3U\n", encoding="utf-8")

    remote_path = f"/remote/worker/inputs/{gid}/{trim}/recording.mp4"
    rel = extract_game_relative_video_suffix(remote_path, gid)
    assert rel == Path(gid) / trim / "recording.mp4"
    assert is_direct_video_file(mp4) is True
    assert is_direct_video_file(m3u8) is False

    resolved = resolve_local_video_in_roots(
        remote_path,
        gid,
        [root_a, root_b],
        fallback_paths=[m3u8],
    )
    assert resolved == mp4

    # When no direct video exists anywhere, falls back to existing m3u8 rather than None
    mp4.unlink()
    fallback = resolve_local_video_in_roots(
        remote_path,
        gid,
        [root_a, root_b],
        fallback_paths=[m3u8],
    )
    assert fallback == m3u8


def test_jersey_descriptor_store_calibrates_scores_and_strips_transient_keys():
    from deephockeyvision.tracking.game_tracks import DEFAULT_JOIN

    rng = np.random.default_rng(123)
    store = JerseyDescriptorStore(patch_size=12)
    frames = []
    tracks = []
    tracklets = []
    # 6 home players (red) + 6 away players (gold) across 20 frames each
    for p_idx in range(12):
        is_home = p_idx < 6
        tid = p_idx + 1
        pid = 1000 + p_idx
        side = "home" if is_home else "away"
        x0 = 40.0 + p_idx * 95.0
        bbox = [x0, 200.0, x0 + 40.0, 280.0]
        tracks.append({
            "track_id": tid,
            "team": "home",
            "clf": {"pred": "home", "probs": [0.95, 0.05, 0.0, 0.0]},
            "frames": [{"frame_index": fi, "x_in": 200.0 + p_idx * 120.0, "y_in": 500.0, "interpolated": False} for fi in range(0, 240, 12)],
        })
        tracklets.append({
            "tracklet_id": tid,
            "status": "player",
            "player_id": pid,
            "sweater": p_idx + 10,
            "name": f"Player{p_idx}",
            "team_side": side,
            "confidence": 0.96,
            "frames": [[fi, *bbox, False] for fi in range(0, 240, 12)],
        })

    for fi in range(0, 240, 12):
        pls = []
        patches = []
        for p_idx in range(12):
            is_home = p_idx < 6
            x0 = 40.0 + p_idx * 95.0
            det = {
                "track_id": p_idx + 1,
                "bbox": [x0, 200.0, x0 + 40.0, 280.0],
                "clf": "home",
                "team": "home",
                "team_conf": 0.95,
                "player_type_source": "npclf_v1",
                "player_type_probs": [0.94, 0.04, 0.01, 0.01],
            }
            pls.append(det)
            bgr = (30, 30, 195) if is_home else (30, 195, 230)
            patches.append(resize_torso_patch(_make_jersey_patch(bgr, rng), patch_size=12))
        # Also include a referee that must NEVER be overwritten
        pls.append({
            "track_id": None,
            "bbox": [1180.0, 200.0, 1220.0, 280.0],
            "clf": "ref",
            "team": "ref",
            "team_conf": 0.96,
            "player_type_source": "npclf_v1",
            "player_type_probs": [0.01, 0.01, 0.96, 0.02],
        })
        store.add_batch(pls[:12], patches)
        frames.append({"frame_index": fi, "passed_gate": True, "players": pls})

    payload = {"frame_size": [1280, 720], "source_fps": 60.0, "tracks": tracks, "frames": frames}
    results = {"seg0": payload}
    id_segs = {"seg0": {"identity_frame_width": 1280, "tracklets": tracklets}}

    fit = calibrate_blind_jersey_color_from_store(
        store,
        results,
        id_segs,
        join_cfg=DEFAULT_JOIN,
        cfg=BlindJerseyColorConfig(min_crops_per_class=60, min_cv_balanced_acc=0.85),
    )
    assert fit.activated is True and fit.model is not None
    assert fit.cv_balanced_acc >= 0.98

    stats = score_payloads_from_store(store, results, fit.model)
    assert stats["mode"] == "in_pass_store"
    assert stats["decoded_frames"] == 0
    assert stats["scored_crops"] == 240

    for fr in payload["frames"]:
        for idx in range(6):
            assert fr["players"][idx]["team"] == "home"
            assert fr["players"][idx]["player_type_probs"][2] == 0.01  # ref prob preserved
        for idx in range(6, 12):
            assert fr["players"][idx]["team"] == "away"
            assert fr["players"][idx]["player_type_probs"][3] == 0.01  # not_on_ice prob preserved
        assert fr["players"][12]["team"] == "ref"  # referee untouched

    strip_transient_jersey_keys(results)
    assert all(TRANSIENT_DESC_KEY not in p for fr in payload["frames"] for p in fr["players"])
