"""Unit tests for Fleet Multiplier Part 5: Pascal SM 6.1 FP32 dispatch & Stage-3 parallel decode/CPU."""

from __future__ import annotations

from unittest.mock import patch

import pytest
import torch

from deephockeyvision import device as dhv_device
from deephockeyvision.identity import nonplayer_clf as npclf_mod
from deephockeyvision.identity.model import infer as id_infer
from deephockeyvision.puck import infer as puck_infer
from deephockeyvision.puck_entity import visual as vis_mod
from deephockeyvision.rink.feature_seg import infer as fseg_infer


def test_pascal_native_fp32_env_resolution(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(dhv_device.PASCAL_NATIVE_FP32_ENV, raising=False)
    assert dhv_device.DEFAULT_PASCAL_NATIVE_FP32 is True
    assert dhv_device.pascal_native_fp32_enabled() is dhv_device.DEFAULT_PASCAL_NATIVE_FP32
    assert dhv_device.pascal_native_fp32_enabled(True) is True
    assert dhv_device.pascal_native_fp32_enabled(False) is False

    monkeypatch.setenv(dhv_device.PASCAL_NATIVE_FP32_ENV, "1")
    assert dhv_device.pascal_native_fp32_enabled() is True
    monkeypatch.setenv(dhv_device.PASCAL_NATIVE_FP32_ENV, "0")
    assert dhv_device.pascal_native_fp32_enabled() is False
    monkeypatch.setenv(dhv_device.PASCAL_NATIVE_FP32_ENV, "off")
    assert dhv_device.pascal_native_fp32_enabled() is False


def test_nonplayer_clf_pascal_sm61_fp32_and_rollback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(dhv_device.PASCAL_NATIVE_FP32_ENV, "1")
    with patch.object(torch.cuda, "get_device_capability", return_value=(6, 1)):
        assert npclf_mod.select_clf_autocast("cuda:0", fast=True) == (torch.float32, False)
        assert npclf_mod.select_clf_autocast("cuda:0", fast=False) == (torch.bfloat16, True)
    with patch.object(torch.cuda, "get_device_capability", return_value=(7, 5)):
        assert npclf_mod.select_clf_autocast("cuda:0", fast=True) == (torch.float16, True)
    for cap in ((8, 6), (8, 9), (12, 0)):
        with patch.object(torch.cuda, "get_device_capability", return_value=cap):
            assert npclf_mod.select_clf_autocast("cuda:0", fast=True) == (torch.bfloat16, True)
    assert npclf_mod.select_clf_autocast("mps", fast=True) == (torch.float16, True)
    assert npclf_mod.select_clf_autocast("cpu", fast=True) == (torch.float32, False)

    monkeypatch.setenv(dhv_device.PASCAL_NATIVE_FP32_ENV, "0")
    with patch.object(torch.cuda, "get_device_capability", return_value=(6, 1)):
        assert npclf_mod.select_clf_autocast("cuda:0", fast=True) == (torch.bfloat16, True)


def test_feature_seg_pascal_sm61_fp32_and_rollback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(dhv_device.PASCAL_NATIVE_FP32_ENV, "1")
    with patch.object(torch.cuda, "get_device_capability", return_value=(6, 1)):
        assert fseg_infer.select_autocast_dtype("cuda:0", fast=True) == (torch.float32, False)
        assert fseg_infer.select_autocast_dtype("cuda:0", fast=False) == (torch.bfloat16, True)
    for cap in ((7, 0), (7, 5), (8, 9), (12, 0)):
        with patch.object(torch.cuda, "get_device_capability", return_value=cap):
            assert fseg_infer.select_autocast_dtype("cuda:0", fast=True) == (torch.float16, True)
    assert fseg_infer.select_autocast_dtype("mps", fast=True) == (torch.float16, True)
    assert fseg_infer.select_autocast_dtype("cpu", fast=True) == (torch.float32, False)

    monkeypatch.setenv(dhv_device.PASCAL_NATIVE_FP32_ENV, "0")
    with patch.object(torch.cuda, "get_device_capability", return_value=(6, 1)):
        assert fseg_infer.select_autocast_dtype("cuda:0", fast=True) == (torch.bfloat16, True)


def test_identity_net_pascal_sm61_fp32_and_rollback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(dhv_device.PASCAL_NATIVE_FP32_ENV, "1")
    with patch.object(torch.cuda, "get_device_capability", return_value=(6, 1)):
        assert id_infer.select_identity_autocast("cuda:0", fast=True) == (torch.float32, False)
        assert id_infer.select_identity_autocast("cuda:0", fast=False) == (torch.bfloat16, True)
    with patch.object(torch.cuda, "get_device_capability", return_value=(7, 5)):
        assert id_infer.select_identity_autocast("cuda:0", fast=True) == (torch.float16, True)
    for cap in ((8, 6), (8, 9), (12, 0)):
        with patch.object(torch.cuda, "get_device_capability", return_value=cap):
            assert id_infer.select_identity_autocast("cuda:0", fast=True) == (torch.bfloat16, True)
    assert id_infer.select_identity_autocast("mps", fast=True) == (torch.float16, True)
    assert id_infer.select_identity_autocast("cpu", fast=True) == (torch.float32, False)

    monkeypatch.setenv(dhv_device.PASCAL_NATIVE_FP32_ENV, "0")
    with patch.object(torch.cuda, "get_device_capability", return_value=(6, 1)):
        assert id_infer.select_identity_autocast("cuda:0", fast=True) == (torch.bfloat16, True)


def test_visual_dinov2_pascal_sm61_fp32_and_rollback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(dhv_device.PASCAL_NATIVE_FP32_ENV, "1")
    with patch.object(torch.cuda, "get_device_capability", return_value=(6, 1)):
        assert vis_mod._amp_dtype_for_device(torch.device("cuda:0"), fast=True) is None
        assert vis_mod._amp_dtype_for_device(torch.device("cuda:0"), fast=False) == torch.float16
    with patch.object(torch.cuda, "get_device_capability", return_value=(7, 5)):
        assert vis_mod._amp_dtype_for_device(torch.device("cuda:0"), fast=True) == torch.float16
    for cap in ((8, 6), (8, 9), (12, 0)):
        with patch.object(torch.cuda, "get_device_capability", return_value=cap):
            assert vis_mod._amp_dtype_for_device(torch.device("cuda:0"), fast=True) == torch.bfloat16
    assert vis_mod._amp_dtype_for_device(torch.device("mps"), fast=True) == torch.float16
    assert vis_mod._amp_dtype_for_device(torch.device("cpu"), fast=True) is None

    monkeypatch.setenv(dhv_device.PASCAL_NATIVE_FP32_ENV, "0")
    with patch.object(torch.cuda, "get_device_capability", return_value=(6, 1)):
        assert vis_mod._amp_dtype_for_device(torch.device("cuda:0"), fast=True) == torch.float16


def test_puck_select_autocast_pascal_sm61_consistency() -> None:
    with patch.object(torch.cuda, "get_device_capability", return_value=(6, 1)):
        assert puck_infer.select_puck_autocast("cuda:0", use_amp=True, fast=True) == ("cuda", torch.float32, False)
    with patch.object(torch.cuda, "get_device_capability", return_value=(7, 5)):
        assert puck_infer.select_puck_autocast("cuda:0", use_amp=True, fast=True) == ("cuda", torch.float16, True)


def _write_test_video(path, *, n_frames: int = 48, width: int = 160, height: int = 96) -> None:
    import cv2
    import numpy as np

    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 30.0, (width, height))
    assert writer.isOpened()
    rng = np.random.default_rng(123)
    for fi in range(n_frames):
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        frame[:, :, 0] = (fi * 5) % 255
        frame[:, :, 1] = (fi * 7 + 40) % 255
        frame[:, :, 2] = (fi * 11 + 80) % 255
        frame[10:80, 15:145] = rng.integers(0, 255, (70, 130, 3), dtype=np.uint8)
        writer.write(frame)
    writer.release()


class _DummyClfNet(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc = torch.nn.Linear(3, 4)
        with torch.no_grad():
            self.fc.weight.copy_(
                torch.tensor([[2.0, -1.0, -1.0], [-1.0, 2.0, -1.0], [-1.0, -1.0, 2.0], [0.4, 0.4, 0.4]])
            )
            self.fc.bias.zero_()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x.mean(dim=(-2, -1)))


def test_stage3_fast_flags_and_rollback(monkeypatch: pytest.MonkeyPatch) -> None:
    from deephockeyvision.tracking import game_tracks as gt

    monkeypatch.delenv("HOCKEYVISION_FAST_NPCLF_DECODE", raising=False)
    monkeypatch.delenv("HOCKEYVISION_FAST_STAGE3_CPU", raising=False)
    monkeypatch.delenv("HOCKEYVISION_FAST_NPCLF", raising=False)
    assert gt.DEFAULT_FAST_NPCLF_DECODE is True
    assert gt.DEFAULT_FAST_STAGE3_CPU is True
    assert gt.fast_npclf_decode_enabled() is gt.DEFAULT_FAST_NPCLF_DECODE
    assert gt.fast_stage3_cpu_enabled() is gt.DEFAULT_FAST_STAGE3_CPU

    monkeypatch.setenv("HOCKEYVISION_FAST_NPCLF_DECODE", "1")
    monkeypatch.setenv("HOCKEYVISION_FAST_STAGE3_CPU", "1")
    assert gt.fast_npclf_decode_enabled() is True
    assert gt.fast_stage3_cpu_enabled() is True

    # Master HOCKEYVISION_FAST_NPCLF=0 also disables parallel decode cleanly.
    monkeypatch.setenv("HOCKEYVISION_FAST_NPCLF", "0")
    assert gt.fast_npclf_decode_enabled() is False
    monkeypatch.delenv("HOCKEYVISION_FAST_NPCLF", raising=False)

    monkeypatch.setenv("HOCKEYVISION_FAST_NPCLF_DECODE", "0")
    monkeypatch.setenv("HOCKEYVISION_FAST_STAGE3_CPU", "0")
    assert gt.fast_npclf_decode_enabled() is False
    assert gt.fast_stage3_cpu_enabled() is False


def test_stage3_parallel_npclf_decode_bit_exact_and_fail_closed_fallback(tmp_path) -> None:
    import copy
    import cv2
    import numpy as np
    from deephockeyvision.tracking import game_tracks as gt

    vid = tmp_path / "par_npclf.avi"
    _write_test_video(vid, n_frames=48, width=160, height=96)
    model = _DummyClfNet().eval()
    base = {
        "frame_size": [160, 96],
        "video_path": str(vid),
        "frames": [
            {
                "frame_index": fi,
                "players": [
                    {"bbox": [18.0, 12.0, 58.0, 74.0]},
                    {"bbox": [76.0, 16.0, 120.0, 78.0]},
                ],
            }
            for fi in range(0, 48, 2)
        ],
    }

    p_seq = copy.deepcopy(base)
    p_par = copy.deepcopy(base)
    p_fb = copy.deepcopy(base)

    st_seq = gt.classify_rink_detections(
        p_seq, model, "cpu", topology="pipelined", fast_npclf=True, fast_npclf_decode=False
    )
    st_par = gt.classify_rink_detections(
        p_par,
        model,
        "cpu",
        topology="pipelined",
        fast_npclf=True,
        fast_npclf_decode=True,
        _min_parallel_span=12,
        _min_parallel_frames=12,
    )
    assert st_par["classified_crops"] == st_seq["classified_crops"] == 48
    for fa, fb in zip(p_seq["frames"], p_par["frames"], strict=True):
        for pa, pb in zip(fa["players"], fb["players"], strict=True):
            assert pa["clf"] == pb["clf"]
            assert pa["team"] == pb["team"]
            np.testing.assert_allclose(pb["player_type_probs"], pa["player_type_probs"], atol=1e-5)

    # Simulate seek mismatch in parallel workers -> must fail closed onto sequential decode.
    real_open = gt._open_npclf_video

    class _BadSeekCap:
        def __init__(self, inner) -> None:
            self._inner = inner

        def isOpened(self) -> bool:
            return self._inner.isOpened()

        def set(self, prop, val):
            return self._inner.set(prop, val)

        def grab(self):
            return self._inner.grab()

        def read(self):
            return self._inner.read()

        def get(self, prop):
            if prop == cv2.CAP_PROP_POS_FRAMES:
                return 9999.0  # force actual != index mismatch
            return self._inner.get(prop)

        def release(self):
            return self._inner.release()

    calls = {"n": 0}

    def _wrapped_open(vpath, *, n_threads=gt.CLF_VIDEO_DECODE_THREADS):
        calls["n"] += 1
        cap = real_open(vpath, n_threads=n_threads)
        # Inject mismatch only for parallel worker opens (n_threads < default 8).
        if n_threads != gt.CLF_VIDEO_DECODE_THREADS:
            return _BadSeekCap(cap)
        return cap

    with patch.object(gt, "_open_npclf_video", side_effect=_wrapped_open):
        st_fb = gt.classify_rink_detections(
            p_fb,
            model,
            "cpu",
            topology="pipelined",
            fast_npclf=True,
            fast_npclf_decode=True,
            _min_parallel_span=12,
            _min_parallel_frames=12,
        )
    assert st_fb["classified_crops"] == 48
    for fa, fb in zip(p_seq["frames"], p_fb["frames"], strict=True):
        for pa, pb in zip(fa["players"], fb["players"], strict=True):
            assert pa["clf"] == pb["clf"]
            np.testing.assert_allclose(pb["player_type_probs"], pa["player_type_probs"], atol=1e-5)


def test_identity_graph_product_fast_cpu_bit_exact_parity() -> None:
    import copy
    from deephockeyvision.tracking.identity_graph import GraphPlayer
    from deephockeyvision.tracking.identity_graph_product import apply_identity_graph_product

    baseline = {
        "frame_size": [1280, 720],
        "fps": 60.0,
        "frames": [
            {
                "frame_index": fi,
                "video_time_sec": fi / 60.0,
                "players": [
                    {"bbox": [100.0, 200.0, 140.0, 300.0], "track_id": 1, "x_in": 600.0, "y_in": 400.0, "team": "home"}
                ],
            }
            for fi in (0, 4, 8, 12)
        ],
        "tracks": [
            {
                "track_id": 1,
                "start_frame": 0,
                "end_frame": 12,
                "team": "home",
                "identity": {
                    "player_id": "101",
                    "name": "Test Player",
                    "sweater": 19,
                    "team_side": "home",
                    "join_purity": 1.0,
                    "assign_confidence": 0.99,
                },
                "frames": [
                    {"frame_index": fi, "x_in": 600.0, "y_in": 400.0, "interpolated": False}
                    for fi in (0, 4, 8, 12)
                ],
            }
        ],
        "n_tracks": 1,
    }
    id_seg = {"identity_frame_width": 1920.0, "tracklets": []}
    roster = [GraphPlayer("101", "Test Player", "home", 19)]

    ref_out, ref_diag = apply_identity_graph_product(
        copy.deepcopy(baseline), id_seg, roster, inplace=False, fast_cpu=False
    )
    fast_out, fast_diag = apply_identity_graph_product(
        copy.deepcopy(baseline), id_seg, roster, inplace=True, fast_cpu=True
    )
    assert fast_diag == ref_diag
    assert fast_out == ref_out

