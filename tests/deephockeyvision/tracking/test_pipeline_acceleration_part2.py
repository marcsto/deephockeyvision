"""Unit tests for Stage 1 (identity/shared_cache), Stage 3 (npclf) & Stage 5 (visual) acceleration."""

from __future__ import annotations

import copy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np
import pytest
import torch
import torch.nn as nn

from deephockeyvision.detection import shared_cache as sc
from deephockeyvision.detection.person_detector import DEFAULT_PERSON_MODEL
from deephockeyvision.identity import game_pipeline as gp
from deephockeyvision.identity import nonplayer_clf as npclf_mod
from deephockeyvision.identity import number_reader as nr_mod
from deephockeyvision.identity.model import infer as id_infer
from deephockeyvision.identity.model.net import IdentityNetConfig
from deephockeyvision.puck_entity import visual as vis_mod
from deephockeyvision.tracking import game_tracks as gt


def _write_synthetic_video(path: Path, n_frames: int = 24, width: int = 160, height: int = 96) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 30.0, (width, height))
    assert writer.isOpened(), f"failed to open writer at {path}"
    try:
        for idx in range(n_frames):
            frame = np.zeros((height, width, 3), dtype=np.uint8)
            frame[:, :, 0] = (idx * 11) % 251
            frame[:, :, 1] = (idx * 19 + 30) % 251
            frame[:, :, 2] = (idx * 29 + 60) % 251
            cv2.rectangle(frame, (15 + idx * 2, 12), (45 + idx * 2, 72), (235, 210, 180), -1)
            writer.write(frame)
    finally:
        writer.release()


class _DeterministicDetector:
    def __init__(self) -> None:
        self.calls: list[int] = []

    def predict_people(self, frames: list[np.ndarray]) -> list[list[dict]]:
        self.calls.append(len(frames))
        out = []
        for f in frames:
            mean_val = float(f.mean())
            out.append([{"bbox": [10.0, 12.0, 50.0, 80.0], "conf": round(min(0.99, 0.5 + mean_val / 1000.0), 4)}])
        return out


def test_shared_cache_async_prefetch_shared_cap_and_thumb_hook(tmp_path: Path) -> None:
    vid = tmp_path / "clip.avi"
    _write_synthetic_video(vid, n_frames=24)
    indices = list(range(24))

    det_ref = _DeterministicDetector()
    ref = sc.ensure_cache(
        tmp_path / "ref.json", vid, DEFAULT_PERSON_MODEL, indices, device="cpu", detector=det_ref, fast_cache=False
    )

    det_fast = _DeterministicDetector()
    thumbs: dict[int, np.ndarray] = {}
    cap = cv2.VideoCapture(str(vid))
    cap_pos = [-1]
    info = sc.video_info(vid)
    vref = sc.video_reference(vid)
    try:
        fast = sc.ensure_cache(
            tmp_path / "fast.json",
            vid,
            DEFAULT_PERSON_MODEL,
            indices,
            device="cpu",
            detector=det_fast,
            cap=cap,
            cap_pos=cap_pos,
            info=info,
            video_ref=vref,
            on_frame=lambda fi, fr: thumbs.__setitem__(fi, gp._frame_thumb(fr)),
            fast_cache=True,
        )
        assert cap.isOpened(), "caller-owned capture must not be closed by ensure_cache"
        assert cap_pos[0] == indices[-1] + 1
    finally:
        cap.release()

    assert fast["frames"] == ref["frames"]
    assert det_fast.calls == det_ref.calls
    assert sorted(thumbs.keys()) == indices

    # Verify _detect_segment skips video reads when cached_thumbs covers the segment
    # and matches legacy decode bit-for-bit.
    seg = gp.Segment(index=0, period=1, video_start_sec=0.0, video_end_sec=22.0 / 30.0, rows=[])
    rows_map = {r["frame_index"]: r for r in fast["frames"]}
    cap_ref = cv2.VideoCapture(str(vid))
    try:
        legacy_rows = gp._detect_segment(cap_ref, seg, 30.0, None, "cpu", cached_rows=rows_map)
    finally:
        cap_ref.release()

    class _NoReadCap:
        def get(self, prop: int) -> float:
            if prop == cv2.CAP_PROP_FRAME_COUNT:
                return 24.0
            if prop == cv2.CAP_PROP_FRAME_HEIGHT:
                return 96.0
            return 0.0

        def set(self, *_a, **_kw):
            raise AssertionError("fast _detect_segment must not seek video")

        def read(self):
            raise AssertionError("fast _detect_segment must not decode video")

    fast_rows = gp._detect_segment(
        _NoReadCap(),  # type: ignore[arg-type]
        seg,
        30.0,
        None,
        "cpu",
        cached_rows=rows_map,
        cached_thumbs=thumbs,
        frame_height=96,
    )
    assert len(fast_rows) == len(legacy_rows)
    for r_a, r_b in zip(legacy_rows, fast_rows, strict=True):
        assert r_a["frame_index"] == r_b["frame_index"]
        assert r_a["frame_height"] == r_b["frame_height"]
        assert r_a["detections"] == r_b["detections"]
        assert np.array_equal(r_a["thumb"], r_b["thumb"])


class _DummyNumberReader(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.proj = nn.Linear(3, 21)
        nn.init.ones_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        pooled = x.mean(dim=(-2, -1))
        out = self.proj(pooled)
        return {
            "readable": out[:, 0],
            "tens": out[:, 1:11],
            "units": out[:, 11:21],
        }


def test_number_reader_batched_parity_and_autocast_matrix() -> None:
    assert nr_mod.select_number_reader_autocast("cpu", fast=True) == (torch.float32, False)
    assert nr_mod.select_number_reader_autocast("cuda", fast=False) == (torch.float32, False)
    assert nr_mod.select_number_reader_autocast("mps", fast=True) == (torch.float16, True)
    with patch.object(torch.cuda, "get_device_capability", return_value=(6, 1)):
        assert nr_mod.select_number_reader_autocast("cuda:0", fast=True) == (torch.float32, False)
    for cap_t in ((7, 0), (8, 6), (12, 0)):
        with patch.object(torch.cuda, "get_device_capability", return_value=cap_t):
            assert nr_mod.select_number_reader_autocast("cuda:0", fast=True) == (torch.float16, True)

    rng = np.random.default_rng(7)
    model = _DummyNumberReader().eval()
    crops_map = {
        1: [rng.integers(0, 255, (80, 48, 3), dtype=np.uint8) for _ in range(5)],
        2: [],
        3: [rng.integers(0, 255, (64, 40, 3), dtype=np.uint8) for _ in range(11)],
    }
    ref = {tid: nr_mod.tracklet_number_logp(model, cs, "cpu", fast=False) for tid, cs in crops_map.items()}
    fast_single = {tid: nr_mod.tracklet_number_logp(model, cs, "cpu", fast=True) for tid, cs in crops_map.items()}
    fast_batched = nr_mod.batch_tracklet_number_logp(model, crops_map, "cpu", batch=6, fast=True)

    for tid in crops_map:
        np.testing.assert_allclose(fast_single[tid], ref[tid], atol=1e-5)
        np.testing.assert_allclose(fast_batched[tid], ref[tid], atol=1e-5)


class _DummyClf(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc = nn.Linear(3, len(npclf_mod.CLASSES))
        with torch.no_grad():
            self.fc.weight.copy_(
                torch.tensor([[2.0, -1.0, -1.0], [-1.0, 2.0, -1.0], [-1.0, -1.0, 2.0], [0.5, 0.5, 0.5]])
            )
            self.fc.bias.zero_()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x.mean(dim=(-2, -1)))


def test_nonplayer_clf_fast_parity_autocast_and_batched_veto(monkeypatch) -> None:
    assert npclf_mod.select_clf_autocast("cpu", fast=True) == (torch.float32, False)
    assert npclf_mod.select_clf_autocast("mps", fast=False) == (torch.bfloat16, False)
    assert npclf_mod.select_clf_autocast("mps", fast=True) == (torch.float16, True)
    with patch.object(torch.cuda, "get_device_capability", return_value=(6, 1)):
        assert npclf_mod.select_clf_autocast("cuda:0", fast=True) == (torch.float32, False)
        with monkeypatch.context() as env:
            env.setenv("HOCKEYVISION_PASCAL_NATIVE_FP32", "0")
            assert npclf_mod.select_clf_autocast("cuda:0", fast=True) == (torch.bfloat16, True)
    with patch.object(torch.cuda, "get_device_capability", return_value=(7, 5)):
        assert npclf_mod.select_clf_autocast("cuda:0", fast=True) == (torch.float16, True)
    with patch.object(torch.cuda, "get_device_capability", return_value=(12, 0)):
        assert npclf_mod.select_clf_autocast("cuda:0", fast=True) == (torch.bfloat16, True)

    rng = np.random.default_rng(11)
    model = _DummyClf().eval()
    crops = [rng.integers(0, 255, (72, 36, 3), dtype=np.uint8) for _ in range(15)]
    ref = npclf_mod.predict_crops(model, crops, "cpu", batch=8, fast=False)
    fast = npclf_mod.predict_crops(model, crops, "cpu", batch=8, fast=True)
    np.testing.assert_allclose(fast, ref, atol=1e-5)

    # Also verify non-nn.Module callable mock still works cleanly.
    fake_callable = lambda t: torch.zeros((t.shape[0], 4))  # noqa: E731
    p_fake = npclf_mod.predict_crops(fake_callable, crops[:3], "cpu", fast=True)
    assert p_fake.shape == (3, 4)

    # Batched classify_non_players_from_clf matches legacy per-tracklet loop.
    crop_map = {
        10: [(i, crops[i]) for i in range(6)],
        11: [(i, crops[6 + i]) for i in range(6)],
        12: [],
    }
    v_ref = gp.classify_non_players_from_clf(crop_map, model, "cpu", fast=False)
    v_fast = gp.classify_non_players_from_clf(crop_map, model, "cpu", fast=True)
    assert v_fast == v_ref


class _DummyIdentityNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.cfg = IdentityNetConfig(arch="dummy", embedding_dim=16, pretrained=False, num_team_classes=5)
        self.fc_num = nn.Linear(3, 100)
        self.fc_team = nn.Linear(3, 5)
        self.fc_pos = nn.Linear(3, 3)
        self.fc_emb = nn.Linear(3, 16)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        p = x.mean(dim=(-2, -1))
        return {
            "number": self.fc_num(p),
            "team": self.fc_team(p),
            "position": self.fc_pos(p),
            "embedding": self.fc_emb(p),
        }


def test_identity_net_fast_predict_parity() -> None:
    rng = np.random.default_rng(13)
    net = _DummyIdentityNet().eval()
    imgs = [rng.integers(0, 255, (90, 44, 3), dtype=np.uint8) for _ in range(14)]
    ref = id_infer.predict(net, imgs, device="cpu", batch_size=6, preprocess_workers=1, fast=False)
    fast = id_infer.predict(net, imgs, device="cpu", batch_size=6, preprocess_workers=2, fast=True)
    for k in ref:
        np.testing.assert_allclose(fast[k], ref[k], atol=1e-5)


def test_game_tracks_fast_npclf_matches_legacy_with_shared_cap(tmp_path: Path) -> None:
    vid = tmp_path / "npclf.avi"
    _write_synthetic_video(vid, n_frames=16, width=160, height=96)
    model = _DummyClf().eval()

    payload_base = {
        "frame_size": [160, 96],
        "video_path": str(vid),
        "frames": [
            {"frame_index": fi, "players": [{"bbox": [20.0, 15.0, 60.0, 75.0]}, {"bbox": [70.0, 20.0, 110.0, 80.0]}]}
            for fi in (0, 4, 8, 12)
        ],
    }
    p_ref = copy.deepcopy(payload_base)
    p_fast = copy.deepcopy(payload_base)

    st_ref = gt.classify_rink_detections(p_ref, model, "cpu", topology="pipelined", fast_npclf=False)
    cap = cv2.VideoCapture(str(vid))
    pos = [-1]
    try:
        st_fast = gt.classify_rink_detections(
            p_fast, model, "cpu", topology="pipelined", shared_cap=cap, shared_cap_pos=pos, fast_npclf=True
        )
        assert cap.isOpened()
    finally:
        cap.release()

    assert st_fast["classified_crops"] == st_ref["classified_crops"] == 8
    for fa, fb in zip(p_ref["frames"], p_fast["frames"], strict=True):
        for pa, pb in zip(fa["players"], fb["players"], strict=True):
            assert pa["clf"] == pb["clf"]
            np.testing.assert_allclose(pb["player_type_probs"], pa["player_type_probs"], atol=1e-5)


def test_visual_fast_patch_motion_bit_exact_and_mps_amp() -> None:
    assert vis_mod._amp_dtype_for_device(torch.device("cpu"), fast=True) is None
    assert vis_mod._amp_dtype_for_device(torch.device("mps"), fast=False) is None
    assert vis_mod._amp_dtype_for_device(torch.device("mps"), fast=True) == torch.float16

    rng = np.random.default_rng(21)
    bgr_prev = rng.integers(0, 255, (180, 320, 3), dtype=np.uint8)
    bgr_cur = rng.integers(0, 255, (180, 320, 3), dtype=np.uint8)
    bgr_next = rng.integers(0, 255, (180, 320, 3), dtype=np.uint8)

    rgb_cur = cv2.cvtColor(bgr_cur, cv2.COLOR_BGR2RGB)
    gray_prev = cv2.cvtColor(bgr_prev, cv2.COLOR_BGR2GRAY)
    gray_cur = cv2.cvtColor(bgr_cur, cv2.COLOR_BGR2GRAY)
    gray_next = cv2.cvtColor(bgr_next, cv2.COLOR_BGR2GRAY)

    # Include interior boxes and edge-clipped boxes requiring BORDER_REPLICATE padding.
    for box in ((40, 20, 140, 150), (-15, -10, 85, 95), (260, 110, 345, 205)):
        ref_m = vis_mod.encode_motion_crop_u8(rgb_cur, gray_prev, gray_cur, gray_next, box, size=64)
        fast_m = vis_mod.encode_motion_crop_from_bgr_u8(bgr_cur, bgr_prev, bgr_next, box, size=64)
        assert np.array_equal(fast_m, ref_m), f"motion crop mismatch for box={box}"

        ref_m_none = vis_mod.encode_motion_crop_u8(rgb_cur, None, gray_cur, None, box, size=64)
        fast_m_none = vis_mod.encode_motion_crop_from_bgr_u8(bgr_cur, None, None, box, size=64)
        assert np.array_equal(fast_m_none, ref_m_none)

        ref_rgb = vis_mod.crop_with_pad(rgb_cur, box, size=64)
        fast_rgb = vis_mod.crop_rgb_from_bgr_u8(bgr_cur, box, size=64)
        assert np.array_equal(fast_rgb, ref_rgb)


def test_env_flag_resolution_and_rollback(monkeypatch: pytest.MonkeyPatch) -> None:
    # Promoted 2026-12-12: all 7 acceleration switches default to True.
    env_keys = (
        "HOCKEYVISION_FAST_SHARED_CACHE",
        "HOCKEYVISION_FAST_IDENTITY",
        "HOCKEYVISION_FAST_IDENTITY_NET",
        "HOCKEYVISION_FAST_NUMBER_READER",
        "HOCKEYVISION_FAST_NONPLAYER_CLF",
        "HOCKEYVISION_FAST_NPCLF",
        "HOCKEYVISION_FAST_VISUAL",
    )
    for env_k in env_keys:
        monkeypatch.delenv(env_k, raising=False)

    assert sc.DEFAULT_FAST_SHARED_CACHE is True
    assert gp.DEFAULT_FAST_IDENTITY is True
    assert id_infer.DEFAULT_FAST_IDENTITY_NET is True
    assert nr_mod.DEFAULT_FAST_NUMBER_READER is True
    assert npclf_mod.DEFAULT_FAST_NONPLAYER_CLF is True
    assert gt.DEFAULT_FAST_NPCLF is True
    assert vis_mod.DEFAULT_FAST_VISUAL is True

    assert sc.fast_shared_cache_enabled() is True
    assert gp.fast_identity_enabled() is True
    assert id_infer.fast_identity_net_enabled() is True
    assert nr_mod.fast_number_reader_enabled() is True
    assert npclf_mod.fast_nonplayer_clf_enabled() is True
    assert gt.fast_npclf_enabled() is True
    assert vis_mod.fast_visual_enabled() is True

    # Env =0 rolls back cleanly even when parent group env =1.
    monkeypatch.setenv("HOCKEYVISION_FAST_IDENTITY", "1")
    monkeypatch.setenv("HOCKEYVISION_FAST_NUMBER_READER", "0")
    monkeypatch.setenv("HOCKEYVISION_FAST_NONPLAYER_CLF", "0")
    assert nr_mod.fast_number_reader_enabled() is False
    assert nr_mod.fast_number_reader_enabled(True) is True
    assert npclf_mod.fast_nonplayer_clf_enabled() is False

    # Verify classify_non_players_from_clf passes fast=None through to predict_crops
    # so HOCKEYVISION_FAST_NONPLAYER_CLF=0 is honored without hardcoding fast=True.
    seen_fast: list[bool | None] = []
    orig_predict_crops = npclf_mod.predict_crops

    def _spy_predict(clf, imgs, device, *, batch=256, fast=None):
        seen_fast.append(fast)
        return orig_predict_crops(clf, imgs, device, batch=batch, fast=fast)

    rng = np.random.default_rng(19)
    dummy_crops = {1: [(0, rng.integers(0, 255, (64, 32, 3), dtype=np.uint8))]}
    with patch.object(npclf_mod, "predict_crops", side_effect=_spy_predict):
        gp.classify_non_players_from_clf(dummy_crops, _DummyClf().eval(), "cpu")
    assert seen_fast == [None]

    for env_k in env_keys:
        monkeypatch.setenv(env_k, "0")
    assert sc.fast_shared_cache_enabled() is False
    assert gp.fast_identity_enabled() is False
    assert id_infer.fast_identity_net_enabled() is False
    assert nr_mod.fast_number_reader_enabled() is False
    assert npclf_mod.fast_nonplayer_clf_enabled() is False
    assert gt.fast_npclf_enabled() is False
    assert vis_mod.fast_visual_enabled() is False
