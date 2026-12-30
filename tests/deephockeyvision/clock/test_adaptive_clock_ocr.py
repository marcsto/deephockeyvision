"""Unit tests for adaptive Sportsnet/windowed clock OCR fixes."""
from __future__ import annotations

import importlib
import sys
import types
from unittest.mock import MagicMock, patch

import numpy as np
import pytest


def _load_ocr_module():
    """Import deephockeyvision.clock.ocr even in environments without paddle installed."""
    if "deephockeyvision.clock.ocr" in sys.modules:
        return sys.modules["deephockeyvision.clock.ocr"]
    try:
        return importlib.import_module("deephockeyvision.clock.ocr")
    except ImportError:
        fake_paddle = types.ModuleType("paddle")
        fake_paddle.__file__ = __file__
        fake_paddle.get_device = lambda: "cpu"
        fake_paddleocr = types.ModuleType("paddleocr")
        fake_paddleocr.PaddleOCR = MagicMock()
        with patch.dict(sys.modules, {"paddle": fake_paddle, "paddleocr": fake_paddleocr}):
            mod = importlib.import_module("deephockeyvision.clock.ocr")
        # Leave sys.modules clean of fake paddle so test_runner_imports_without_paddle stays true
        sys.modules.pop("deephockeyvision.clock.ocr", None)
        return mod


def _make_box(x, y, w, h):
    return [(x, y), (x + w, y), (x + w, y + h), (x, y + h)]


def _make_extractor(ocr_mod, *, adaptive: bool):
    with patch.object(ocr_mod, "PaddleOCR", return_value=MagicMock()):
        ext = ocr_mod.HockeyClockExtractor(use_gpu=False, adaptive=adaptive)
    return ext


def test_time_parser_strict_boundaries_reject_wall_clock_and_word_mutations():
    ocr_mod = _load_ocr_module()
    parser = ocr_mod.TimeParser()

    # Wall clock HH:MM:SS and word+colon artifacts must be rejected in strict mode
    assert parser.parse("05 / Apr / 2026 00:30:35", strict_boundaries=True) is None
    assert parser.parse("auto:182", strict_boundaries=True) is None
    assert parser.parse("auto:18", strict_boundaries=True) is None
    assert parser.parse("2.78", strict_boundaries=True) is None
    assert parser.parse(".901", strict_boundaries=True) is None

    # Legitimate hockey clocks and isolated OCR char misreads remain accepted
    assert parser.parse("19:21", strict_boundaries=True) == 1161
    assert parser.parse("7:32", strict_boundaries=True) == 452
    assert parser.parse("O9:59", strict_boundaries=True) == 599
    assert parser.parse("1O:00", strict_boundaries=True) == 600
    assert parser.parse("19:l5", strict_boundaries=True) == 1155
    assert parser.parse("Z:30", strict_boundaries=True) == 150
    assert parser.parse(":50.0", strict_boundaries=True) == 50.0
    assert parser.parse("59.9", strict_boundaries=True) == 59.9
    assert parser.parse("0.3", strict_boundaries=True) == 0.3
    assert parser.parse("TOR 1 MTL 0 15:37 2ND", strict_boundaries=True) == 937


def test_windowed_small_area_accepted_and_bottom_ad_timer_rejected():
    ocr_mod = _load_ocr_module()
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    pred = [{
        "rec_texts": ["11:54", "0:25"],
        "rec_scores": [0.95, 0.98],
        # Windowed clock (area 420) vs bottom-left player ad timer (area 264, y=1042)
        "dt_polys": [_make_box(754, 246, 30, 14), _make_box(41, 1042, 22, 12)],
    }]

    base_ext = _make_extractor(ocr_mod, adaptive=False)
    base_ext.ocr.predict.return_value = pred
    assert base_ext._extract_clock_candidates(frame) == []

    cand_ext = _make_extractor(ocr_mod, adaptive=True)
    cand_ext.ocr.predict.return_value = pred
    cands = cand_ext._extract_clock_candidates(frame)
    assert len(cands) == 1
    assert cands[0]["val"] == 714
    assert cands[0]["rect"] == (754, 246, 30, 14)


def test_spaced_discovery_rejects_wall_clock_and_schedule_picks_countdown():
    ocr_mod = _load_ocr_module()
    ext = _make_extractor(ocr_mod, adaptive=True)
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)

    ext.ocr.predict.side_effect = [
        [{
            "rec_texts": ["05 / Apr / 2026 00:30:35", "00:00 MTL - NJ", "03:00 VGK - EDM", "11:54"],
            "rec_scores": [0.98, 0.99, 0.99, 0.95],
            "dt_polys": [
                _make_box(400, 236, 130, 13),
                _make_box(331, 308, 145, 15),
                _make_box(332, 323, 156, 13),
                _make_box(754, 246, 30, 14),
            ],
        }],
        [{
            "rec_texts": ["05 / Apr / 2026 00:31:35", "00:00 MTL - NJ", "03:00 VGK - EDM", "10:55"],
            "rec_scores": [0.98, 0.99, 0.99, 0.97],
            "dt_polys": [
                _make_box(400, 236, 130, 13),
                _make_box(331, 308, 145, 15),
                _make_box(332, 323, 156, 13),
                _make_box(754, 246, 30, 14),
            ],
        }],
        [{
            "rec_texts": ["05 / Apr / 2026 00:32:35", "00:00 MTL - NJ", "03:00 VGK - EDM", "9:56"],
            "rec_scores": [0.98, 0.99, 0.99, 0.98],
            "dt_polys": [
                _make_box(400, 236, 130, 13),
                _make_box(331, 308, 145, 15),
                _make_box(332, 323, 156, 13),
                _make_box(754, 245, 28, 17),
            ],
        }],
    ]

    for ts in (1800.0, 1860.0, 1920.0):
        ext.observe_spaced_discovery_frame(ts, frame)

    roi = ext.confirm_spaced_discovery(min_clocks=3, min_spacing_seconds=60.0)
    assert roi == (744, 236, 50, 34)
    assert ext.get_stream_crop_rect() is not None
    assert ext.get_stream_crop_rect()[2] > roi[2]


def test_adaptive_horizontal_strip_recovers_pp_shift_and_return_without_dropping():
    ocr_mod = _load_ocr_module()
    ext = _make_extractor(ocr_mod, adaptive=True)
    ext._set_tracking_roi((462, 68, 82, 54), frame_shape=(1080, 1920, 3))
    sx, sy, sw, sh = ext.get_stream_crop_rect()
    strip_frame = np.zeros((sh, sw, 3), dtype=np.uint8)

    # Frame 1: normal position (Tier 1 hits immediately, 1 OCR call)
    ext.ocr.predict.side_effect = [
        [{"rec_texts": ["9:48"], "rec_scores": [0.99], "dt_polys": [_make_box(10, 10, 62, 30)]}],
    ]
    r1 = ext.process_frame(strip_frame, 100.0)
    assert r1["raw_time_seconds"] == 588
    assert ext.ocr.predict.call_count == 1

    # Frame 2: Sportsnet PP shifts clock +80px right to x=552 (strip-local x = 552 - sx)
    # Tier 1 misses on primary ROI -> Tier 3 probes strip and finds 9:47 at x=552 (ignores 1:59 PP box if any)
    ext.ocr.predict.reset_mock()
    ext.ocr.predict.side_effect = [
        [{"rec_texts": [""], "rec_scores": [0.0], "dt_polys": []}],  # Tier 1 miss
        [{
            "rec_texts": ["9:47", "1:59"],
            "rec_scores": [0.99, 0.99],
            "dt_polys": [
                _make_box(552 - sx, 79 - sy, 61, 30),
                _make_box(552 - sx, 79 - sy, 61, 30),  # penalty clock value rejected by temporal check
            ],
        }],
    ]
    r2 = ext.process_frame(strip_frame, 101.0)
    assert r2["state"] == "TRACKING"
    assert r2["raw_time_seconds"] == 587
    assert ext._alt_roi is not None
    assert ext._active_roi == ext._alt_roi

    # Frame 3: PP ends -> clock shifts back to primary ROI. Tier 1 misses alt -> Tier 2 hits primary!
    ext.ocr.predict.reset_mock()
    ext.ocr.predict.side_effect = [
        [{"rec_texts": [], "rec_scores": [], "dt_polys": []}],  # Tier 1 miss on alt
        [{"rec_texts": ["9:46"], "rec_scores": [0.99], "dt_polys": [_make_box(10, 10, 62, 30)]}],  # Tier 2 hit on primary
    ]
    r3 = ext.process_frame(strip_frame, 102.0)
    assert r3["state"] == "TRACKING"
    assert r3["raw_time_seconds"] == 586
    assert ext._active_roi == ext.roi


def test_env_rollback_switch_controls_adaptive_flag(monkeypatch):
    ocr_mod = _load_ocr_module()
    assert ocr_mod.DEFAULT_ADAPTIVE_CLOCK_OCR is True
    # Restoring the whole environment drops empty Git config values on Windows.
    with monkeypatch.context() as env:
        env.delenv("HOCKEYVISION_ADAPTIVE_CLOCK_OCR", raising=False)
        assert ocr_mod.adaptive_clock_ocr_enabled() is True
        env.setenv("HOCKEYVISION_ADAPTIVE_CLOCK_OCR", "0")
        assert ocr_mod.adaptive_clock_ocr_enabled() is False
        env.setenv("HOCKEYVISION_ADAPTIVE_CLOCK_OCR", "1")
        assert ocr_mod.adaptive_clock_ocr_enabled() is True
    assert ocr_mod.adaptive_clock_ocr_enabled(False) is False
    assert ocr_mod.adaptive_clock_ocr_enabled(True) is True


def test_reset_state_clears_adaptive_fields_across_clips():
    ocr_mod = _load_ocr_module()
    ext = _make_extractor(ocr_mod, adaptive=True)
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)

    # Populate tracking, alternate ROI, remembered layout, and discovery buffers on Clip 1.
    ext._set_tracking_roi((462, 68, 82, 54), frame_shape=frame.shape, alt_roi=(542, 68, 82, 54), spaced_confirmed=True)
    ext._active_roi = (542, 68, 82, 54)
    ext._tracked_hits_since_lock = 25
    ext._last_tracked_clock = (100.0, 588.0)
    ext._remember_current_layout()
    ext.missing_tracking_frames = 14
    ext.state = "DISCOVERY"
    ext.roi = None
    ext._relock_pending = {"roi": (462, 68, 82, 54), "val": 587.0, "ts": 101.0}
    ext._discovery_cand_buffer = [
        [{"rect": (472, 78, 62, 34), "val": 600.0, "score": 0.99, "text": "10:00"}],
        [{"rect": (472, 78, 62, 34), "val": 599.0, "score": 0.99, "text": "9:59"}],
    ]

    # 1. Reset to unseeded DISCOVERY: Clip 2 frame 1 must not lock from Clip 1 buffers or remembered ROI.
    ext.reset_state(None)
    assert ext.state == "DISCOVERY"
    assert ext.roi is None
    assert ext.frame_counter == 0
    assert ext.missing_tracking_frames == 0
    assert ext._frame_shape is None
    assert ext._stream_roi is None
    assert ext._alt_roi is None
    assert ext._active_roi is None
    assert ext._tracked_hits_since_lock == 0
    assert ext._current_roi_spaced_confirmed is False
    assert ext._last_tracked_clock is None
    assert ext._remembered_rois == []
    assert ext._relock_pending is None
    assert ext.discovery_buffer == []
    assert ext._discovery_cand_buffer == []

    ext.ocr.predict.return_value = [{
        "rec_texts": ["9:58"],
        "rec_scores": [0.99],
        "dt_polys": [_make_box(472, 78, 62, 34)],
    }]
    r_clip2_f1 = ext.process_frame(frame, 0.0)
    assert r_clip2_f1["state"] == "DISCOVERY"
    assert ext.roi is None

    # 2. Reset with a seeded ROI for Clip 2: must adopt the new ROI and drop Clip 1's active/alt/stream ROIs.
    ext._set_tracking_roi((462, 68, 82, 54), frame_shape=frame.shape, alt_roi=(542, 68, 82, 54), spaced_confirmed=True)
    ext._active_roi = (542, 68, 82, 54)
    ext.missing_tracking_frames = 14
    ext._last_tracked_clock = (100.0, 588.0)

    seed_roi = [120, 40, 80, 44]
    ext.reset_state(seed_roi)
    assert ext.state == "TRACKING"
    assert ext.roi == (120, 40, 80, 44)
    assert ext._active_roi == (120, 40, 80, 44)
    assert ext._alt_roi is None
    assert ext._stream_roi is None
    assert ext._frame_shape is None
    assert ext.missing_tracking_frames == 0
    assert ext._last_tracked_clock is None
    assert ext._remembered_rois == []

    # First full frame on seeded Clip 2 computes stream_roi around Clip 2's seeded ROI.
    ext.ocr.predict.return_value = [{
        "rec_texts": ["14:20"],
        "rec_scores": [0.99],
        "dt_polys": [_make_box(10, 10, 60, 24)],
    }]
    r_seeded = ext.process_frame(frame, 0.0)
    assert r_seeded["state"] == "TRACKING"
    assert r_seeded["raw_time_seconds"] == 860
    assert r_seeded["roi"] == (120, 40, 80, 44)
    assert ext._stream_roi is not None
    assert ext._stream_roi[0] <= 120 < ext._stream_roi[0] + ext._stream_roi[2]


def test_ad_countdown_banner_rejected_and_spaced_anchor_blocks_pregame_hijack():
    ocr_mod = _load_ocr_module()
    ext = _make_extractor(ocr_mod, adaptive=True)
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)

    # Confirm primary top-left scorebug via spaced discovery
    ext._set_tracking_roi((456, 68, 96, 52), frame_shape=frame.shape, spaced_confirmed=True)
    ext._remember_current_layout()
    ext.state = "DISCOVERY"
    ext.roi = None

    # 1. Explicit "Ad 3:17 | Learn More" and bottom-chrome 3:17 timer must be rejected
    ext.ocr.predict.side_effect = [
        [{"rec_texts": ["Ad 3:17 | Learn More", "3:17"], "rec_scores": [0.99, 0.99], "dt_polys": [_make_box(39, 1038, 87, 18), _make_box(43, 1042, 21, 12)]}],
        [{"rec_texts": ["Ad 3:16 | Learn More", "3:16"], "rec_scores": [0.99, 0.99], "dt_polys": [_make_box(39, 1038, 87, 18), _make_box(43, 1042, 21, 12)]}],
        [{"rec_texts": ["Ad 3:15 | Learn More", "3:15"], "rec_scores": [0.99, 0.99], "dt_polys": [_make_box(39, 1038, 87, 18), _make_box(43, 1042, 21, 12)]}],
    ]
    for i in range(3):
        r = ext.process_frame(frame, 736.0 + i)
        assert r["state"] == "DISCOVERY"

    # 2. Genuine mid-game layout switch (e.g. fullscreen scorebug at 13:16) still locks cleanly
    ext.ocr.predict.side_effect = [
        [{"rec_texts": ["13:16"], "rec_scores": [0.99], "dt_polys": [_make_box(464, 79, 75, 29)]}],
        [{"rec_texts": ["13:15"], "rec_scores": [0.99], "dt_polys": [_make_box(464, 79, 75, 29)]}],
        [{"rec_texts": ["13:14"], "rec_scores": [0.99], "dt_polys": [_make_box(464, 79, 75, 29)]}],
    ]
    res = None
    for i in range(3):
        res = ext.process_frame(frame, 4832.0 + i)
    assert res["state"] in ("DISCOVERY_FOUND", "TRACKING")
    assert ext.roi == (456, 68, 96, 52) or ext.roi == (454, 69, 95, 49)
