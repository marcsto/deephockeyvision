from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np

from deephockeyvision.rink import batch_worker as subject  # worker state + functions live here since 2026-11-25
from deephockeyvision.rink.provenance import stamp


def test_game_resume_before_worker_initialization(tmp_path, monkeypatch):
    from deephockeyvision.rink.game_batch import _precheck_existing_raw_segments

    monkeypatch.setattr(subject, "_WORKER_CFG", {})
    final, raw, stale = [
        stamp({"contract": "rink_batch_camera_v2", "settings": {"xy_model": xy}})
        for xy in ("new", None, "old")
    ]
    path = tmp_path / "clip.json"

    def precheck(provenance, window=(1., 2.)):
        path.write_text(json.dumps({"camera_provenance": provenance, "solve_window_sec": window}))
        return _precheck_existing_raw_segments(
            [("clip", "game.mp4", path, 4, False, (1., 2.), 10)],
            detections_dir=None, yolo_model="unused", overwrite=False,
            resume_camera_fingerprints={final["fingerprint"], raw["fingerprint"]},
            final_fp=final["fingerprint"],
        )

    assert precheck(final)[::2] == (True, [])
    assert precheck(raw)[::2] == (True, ["clip"])
    assert precheck(stale) == (False, [], [])
    assert precheck(final, (2., 3.)) == (False, [], [])


def test_pre_xy_payload_is_not_resume_ready(tmp_path) -> None:
    final = stamp({"contract": "rink_batch_camera_v2", "settings": {"xy_model": "new"}})
    pre_xy = stamp({"contract": "rink_batch_camera_v2", "settings": {"xy_model": None}})
    path = tmp_path / "clip.json"
    path.write_text(
        json.dumps(
            {
                "camera_provenance": pre_xy,
                "solve_window_sec": [1.0, 2.0],
            }
        ),
        encoding="utf-8",
    )
    old = subject._WORKER_CFG
    try:
        subject._WORKER_CFG = {"camera_provenance": final}
        assert subject._existing_payload_mismatch(path, (1.0, 2.0)) == "stale fingerprint"
        assert subject._existing_payload_mismatch(
            path,
            (1.0, 2.0),
            acceptable_fingerprints={pre_xy["fingerprint"]},
        ) is None
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload["camera_provenance"] = final
        path.write_text(json.dumps(payload), encoding="utf-8")
        assert subject._existing_payload_mismatch(path, (1.0, 2.0)) is None
    finally:
        subject._WORKER_CFG = old


def test_frame_record_keeps_temporary_full_precision_xy_inputs() -> None:
    solution = SimpleNamespace(
        fov_deg=49.123456,
        roll_deg=0.123456,
        center_inches=(1200.1234, 2000.2345, -500.3456),
        target_xy_inches=(1300.4567, 700.5678),
        median_residual_px=2.0,
        prior_deviation_px=3.0,
        homography_rink_to_image=np.asarray(
            [[1.0, 0.0, 4.0], [0.0, 2.0, 5.0], [0.0, 0.0, 1.0]]
        ),
        homography_image_to_rink=np.asarray(
            [[1.0, 0.0, -4.0], [0.0, 0.5, -2.5], [0.0, 0.0, 1.0]]
        ),
    )
    player = {
        "x_in": 1.234,
        "y_in": 2.345,
        "team": "home",
        "team_conf": 0.9,
        "conf": 0.8,
        "on_rink": True,
        "u": 10.12345,
        "v": 20.23456,
        "bbox": [1.12345, 2.23456, 30.34567, 40.45678],
    }
    result = SimpleNamespace(
        solution=solution,
        passed_gate=True,
        num_features=7,
        timings=SimpleNamespace(solve_mode="chunk"),
        players=[player],
    )

    record = subject._frame_record(4, 0.2, result, preserve_xy_inputs=True)
    assert record["players"][0]["u"] == 10.1
    assert record["camera"]["fov_deg"] == 49.123
    assert record["_xy_input"]["players"][0]["u"] == 10.12345
    assert record["_xy_input"]["camera"]["fov_deg"] == 49.123456
    assert record["_xy_input"]["homography_rink_to_image"][0][2] == 4.0


def test_timing_report_keeps_worker_sums_off_the_critical_path() -> None:
    rows = [
        {
            "status": "ok",
            "timing_ms": {
                "bundle": {
                    "worker_wall": 100.0,
                    "roundtrip": 50.0,
                    "actor_service": 40.0,
                    "queue_wait": 5.0,
                    "transport": 20.0,
                    "build": 10.0,
                    "solve": 30.0,
                },
                "main": {
                    "worker_wall": 900.0,
                    "evidence": 300.0,
                    "actor_service": 250.0,
                    "queue_wait": 100.0,
                    "transport": 150.0,
                    "warm_solve": 200.0,
                    "retry_solve": 20.0,
                    "cold_solve": 80.0,
                    "solve": 310.0,
                    "solve_overhead": 10.0,
                },
                "task_wall": 1000.0,
            },
        },
        {
            "status": "skip",
            "reason": "exists",
        },
    ]

    report = subject._build_timing_report(
        rows,
        observed_camera_wall_sec=0.8,
        workers=2,
        evidence_topology="shared_process",
        total_frames=10,
    )

    assert report["contract"] == "rink_batch_timing_v2"
    assert report["scope"]["rebuilt_clips"] == 1
    assert report["scope"]["resume_skips_included"] is False
    assert report["critical_path"]["serialized_actor_service_sec"] == 0.29
    # 1,000 ms task work - 350 ms evidence roundtrip, divided over two workers.
    assert report["critical_path"]["parallel_worker_floor_sec"] == 0.325
    assert report["critical_path"]["largest_indivisible_worker_task_sec"] == 1.0
    assert report["critical_path"]["idealized_lower_bound_sec"] == 1.0
    assert report["critical_path"]["floor_bottleneck"] == "largest_indivisible_clip"
    assert report["worker_totals_sec"]["evidence_queue_wait"] == 0.105
    assert report["worker_totals_sec"]["solve_warm"] == 0.2
    assert report["per_output_frame_ms"]["solve_cold"] == 8.0

    game_report = subject._build_timing_report(
        rows,
        observed_camera_wall_sec=1.0,
        workers=2,
        evidence_topology="shared_process",
        total_frames=10,
        fixed_serial_timing_ms={
            "worker_wall": 200.0,
            "roundtrip": 80.0,
            "actor_service": 50.0,
        },
    )
    assert game_report["scope"]["has_fixed_serial_setup"] is True
    assert game_report["critical_path"]["fixed_serial_setup_sec"] == 0.2
    assert game_report["critical_path"]["serialized_actor_service_sec"] == 0.34
    # Fixed bundle + max(concurrent actor, parallel-worker floor, largest clip).
    assert game_report["critical_path"]["idealized_lower_bound_sec"] == 1.2


def test_timing_report_uses_busiest_parallel_actor_lane() -> None:
    rows = [
        {
            "status": "ok",
            "evidence_actor_index": actor_index,
            "timing_ms": {
                "bundle": {},
                "main": {"actor_service": actor_ms, "evidence": actor_ms},
                "task_wall": 1_000.0,
            },
        }
        for actor_index, actor_ms in ((0, 700.0), (1, 400.0), (0, 300.0), (1, 500.0))
    ]

    report = subject._build_timing_report(
        rows,
        observed_camera_wall_sec=1.5,
        workers=4,
        evidence_topology="shared_process",
        total_frames=40,
        evidence_actors=2,
    )

    assert report["scope"]["evidence_actors"] == 2
    assert report["critical_path"]["serialized_actor_service_sec"] == 1.9
    assert report["critical_path"]["actor_lane_service_sec"] == {"0": 1.0, "1": 0.9}
    assert report["critical_path"]["concurrent_actor_service_sec"] == 1.0
    assert report["critical_path"]["floor_bottleneck"] == "shared_evidence_actor_pool"


def test_two_phase_xy_consumes_raw_inputs_then_removes_them(tmp_path, monkeypatch) -> None:
    checkpoint = tmp_path / "xy.pt"
    checkpoint.write_bytes(b"xy")
    payload_path = tmp_path / "clip.json"
    raw_bbox = [10.123, 5.234, 40.345, 60.456]
    raw_u, raw_v = 25.678, 60.456
    compact_bbox = [10.1, 5.2, 40.3, 60.5]
    payload = {
        "clip_id": "clip",
        "video_path": "fake.mp4",
        "frame_size": [128, 72],
        "camera_provenance": stamp(
            {
                "contract": "rink_batch_camera_v2",
                "feature_seg": None,
                "settings": {"xy_model": None, "evidence": {"topology": "shared_process"}},
            }
        ),
        "frames": [
            {
                "frame_index": 12,
                "camera": {
                    "fov_deg": 50.0,
                    "roll_deg": 0.0,
                    "center_inches": [1200.0, 2100.0, -600.0],
                    "target_xy_inches": [1200.0, 500.0],
                },
                "players": [
                    {
                        "bbox": compact_bbox,
                        "u": 25.7,
                        "v": 60.5,
                        "x_in": 0.0,
                        "y_in": 0.0,
                        "on_rink": True,
                    }
                ],
                "_xy_input": {
                    "camera": {
                        "fov_deg": 50.123456,
                        "roll_deg": 0.012345,
                        "center_inches": [1200.123, 2100.234, -600.345],
                        "target_xy_inches": [1200.456, 500.567],
                    },
                    "players": [{"bbox": raw_bbox, "u": raw_u, "v": raw_v}],
                },
            },
            {
                "frame_index": 13,
                "camera": {
                    "fov_deg": 50.0,
                    "roll_deg": 0.0,
                    "center_inches": [1200.0, 2100.0, -600.0],
                    "target_xy_inches": [1200.0, 500.0],
                },
                "players": [],
                "_xy_input": {
                    "camera": {
                        "fov_deg": 50.0,
                        "roll_deg": 0.0,
                        "center_inches": [1200.0, 2100.0, -600.0],
                        "target_xy_inches": [1200.0, 500.0],
                    },
                    "homography_rink_to_image": np.eye(3).tolist(),
                    "homography_image_to_rink": np.eye(3).tolist(),
                    "players": [],
                },
            },
        ],
    }
    payload_path.write_text(json.dumps(payload), encoding="utf-8")

    class FakeCapture:
        def isOpened(self):
            return True

        def set(self, *_args):
            return True

        def grab(self):
            return True

        def read(self):
            return True, np.zeros((144, 256, 3), np.uint8)

        def release(self):
            return None

    seen = {}

    class FakeRefiner:
        def __init__(self, *_args, **_kwargs):
            pass

        def prepare(self, _frame, dets, _h1, _h2):
            seen["frame_shape"] = _frame.shape
            seen["bbox"] = list(dets[0]["bbox"])
            seen["u"] = dets[0]["u"]
            return [np.zeros((1,), np.float32)], [np.zeros((1,), np.float32)], dets

        def infer_prepared(self, _images, _scalars, dets):
            for det in dets:
                det["u_model"] = det["u"] + 1.234
                det["v_model"] = det["v"] - 0.321
                det["sigma_px"] = [2.345, 3.456]

    monkeypatch.setattr(subject.cv2, "VideoCapture", lambda _path: FakeCapture())
    import deephockeyvision.playerxy.infer as xy_infer

    monkeypatch.setattr(xy_infer, "XyPointRefiner", FakeRefiner)
    args = SimpleNamespace(xy_model=str(checkpoint), device="cpu", chunk_frames=8)

    assert subject._enrich_xy_only(args, ["clip"], tmp_path) == 0
    got = json.loads(payload_path.read_text(encoding="utf-8"))
    player = got["frames"][0]["players"][0]
    assert seen == {"frame_shape": (72, 128, 3), "bbox": raw_bbox, "u": raw_u}
    assert "_xy_input" not in got["frames"][0]
    assert "_xy_input" not in got["frames"][1]
    assert player["bbox"] == compact_bbox
    assert player["u"] == 25.7
    assert player["u_model"] == round(raw_u + 1.234, 1)
    assert player["sigma_px"] == [2.3, 3.5]
    assert got["camera_provenance"]["settings"]["xy_model"]["path"] == str(checkpoint)
