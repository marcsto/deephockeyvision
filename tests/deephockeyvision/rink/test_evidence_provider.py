from __future__ import annotations

import queue
import threading
from multiprocessing import shared_memory
from types import SimpleNamespace

import numpy as np
import pytest

import deephockeyvision.rink.evidence_provider as evidence_provider
from deephockeyvision.rink.evidence_provider import (
    EVIDENCE_PROVIDER_CONTRACT,
    EvidenceProviderConfig,
    EvidenceProviderError,
    GPU_SUB_BATCH,
    LocalEvidenceProvider,
    SHARED_EVIDENCE_TOPOLOGY,
    SHARED_MASK_CLEAN_WORKERS,
    SharedEvidenceProviderClient,
    VALUE_PROVENANCE_SUB_BATCH,
    _put_actor_response,
    _read_packed_predictions,
    _write_packed_predictions,
    claim_shared_evidence_pool_client,
    normalize_detections,
    evidence_config_fingerprint,
    resolve_camera_player_type_selection,
)


def _prediction(seed: int, *, height: int = 5, width: int = 7) -> dict:
    rng = np.random.default_rng(seed)
    names = ["ice", "board_boundary", "red_line"]
    return {
        "masks": {name: rng.random((height, width)) > 0.5 for name in names},
        "feature_names": names,
        "pose": (seed + 0.1, seed + 0.2, seed + 30.0),
        "width": width,
        "height": height,
    }


def _config() -> EvidenceProviderConfig:
    # No files are opened by the client-side transport tests.
    return EvidenceProviderConfig(model_path="seg.pt", device="cpu", team_classify=False)


def test_packed_boolean_masks_roundtrip_exactly() -> None:
    expected = [_prediction(1), _prediction(2)]
    capacity = len(expected) * 3 * 5  # ceil(5*7/8) = 5 bytes per mask
    storage = bytearray(capacity)
    meta = _write_packed_predictions(expected, memoryview(storage))
    actual = _read_packed_predictions(meta, memoryview(storage))

    assert meta["mask_dtype"] == "bool"
    assert meta["bytes_used"] == capacity
    for want, got in zip(expected, actual):
        assert got["pose"] == want["pose"]
        assert got["feature_names"] == want["feature_names"]
        for name in want["feature_names"]:
            np.testing.assert_array_equal(got["masks"][name], want["masks"][name])


def test_normalize_detections_preserves_stage1_schema_and_footpoint() -> None:
    got = normalize_detections(
        [{"bbox_xyxy": [10, 20, 30, 60], "confidence": 0.8, "team": "home"}]
    )
    assert got == [
        {
            "bbox": [10.0, 20.0, 30.0, 60.0],
            "conf": 0.8,
            "team": "home",
            "team_conf": None,
            "u": 20.0,
            "v": 60.0,
        }
    ]


def test_shared_mask_cleanup_preserves_subbatches_tail_and_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider = LocalEvidenceProvider(_config(), topology=SHARED_EVIDENCE_TOPOLOGY)
    provider._model = object()
    frames = [np.full((5, 7, 3), i, np.uint8) for i in range(10)]
    calls: list[tuple[list[int], bool, int]] = []
    cleanup_started = threading.Event()
    allow_cleanup_finish = threading.Event()
    cleanup_threads: set[str] = set()
    real_clean_masks = evidence_provider.infer.clean_masks

    def fake_predict_frames(_model, batch, *, device, clean=True, sub_batch=4):
        values = [int(frame[0, 0, 0]) for frame in batch]
        calls.append((values, bool(clean), int(sub_batch)))
        if len(calls) == 2:
            # The first cleanup batch must already be running while the actor
            # launches this next, unchanged GPU sub-batch.
            assert cleanup_started.wait(timeout=1.0)
            allow_cleanup_finish.set()
        return [
            {
                "masks": {"line": np.eye(5, 7, k=value % 3, dtype=bool)},
                "feature_names": ["line"],
                "pose": (float(value), 2.0, 3.0),
                "width": 7,
                "height": 5,
            }
            for value in values
        ]

    def blocking_clean_masks(masks):
        cleanup_threads.add(threading.current_thread().name)
        cleanup_started.set()
        assert allow_cleanup_finish.wait(timeout=1.0)
        return real_clean_masks(masks)

    monkeypatch.setattr(evidence_provider.infer, "predict_frames", fake_predict_frames)
    monkeypatch.setattr(evidence_provider.infer, "clean_masks", blocking_clean_masks)
    try:
        got = provider._predict_frames(frames)
        assert calls == [
            ([0, 1, 2, 3, 4, 5, 6, 7], False, 0),
            ([8, 9], False, 0),
        ]
        assert [rec["pose"][0] for rec in got] == [float(i) for i in range(10)]
        assert cleanup_threads
        assert all(name.startswith("camera-mask-clean") for name in cleanup_threads)
        assert provider.metadata()["mask_cleanup_workers"] == SHARED_MASK_CLEAN_WORKERS
    finally:
        provider.close()
    assert provider._mask_clean_executor is None


def test_production_evidence_sub_batch_is_promoted_val40_setting() -> None:
    config = _config()
    assert GPU_SUB_BATCH == 8
    assert config.sub_batch == 8


def test_sub_batch_is_execution_metadata_not_value_provenance() -> None:
    legacy = EvidenceProviderConfig(model_path="seg.pt", device="cpu", sub_batch=4)
    promoted = EvidenceProviderConfig(model_path="seg.pt", device="cpu", sub_batch=8)
    assert VALUE_PROVENANCE_SUB_BATCH == 4
    assert evidence_config_fingerprint(legacy, SHARED_EVIDENCE_TOPOLOGY) == evidence_config_fingerprint(
        promoted, SHARED_EVIDENCE_TOPOLOGY
    )
    assert LocalEvidenceProvider(legacy).metadata()["sub_batch"] == 4
    assert LocalEvidenceProvider(promoted).metadata()["sub_batch"] == 8


def test_backend_and_enable_flag_must_agree() -> None:
    with pytest.raises(ValueError, match="disagree"):
        EvidenceProviderConfig(
            model_path="seg.pt",
            device="cpu",
            team_classify=True,
            team_backend="none",
        )


def test_camera_player_type_selection_defaults_off_and_requires_legacy_opt_in() -> None:
    default = resolve_camera_player_type_selection(legacy_model_path="old.tflite")
    assert (default.enabled, default.backend, default.model_path) == (False, "none", None)

    legacy = resolve_camera_player_type_selection(
        legacy_team_classify=True,
        legacy_model_path="old.tflite",
    )
    assert (legacy.enabled, legacy.backend, legacy.model_path) == (
        True,
        "legacy_tflite",
        "old.tflite",
    )


def test_shared_client_transports_one_whole_chunk_without_rebatching() -> None:
    request_queue: queue.Queue = queue.Queue(maxsize=1)
    response_queue: queue.Queue = queue.Queue(maxsize=1)
    spec = {
        "config": _config(),
        "request_queue": request_queue,
        "response_queues": [response_queue],
        "timeout_sec": 1.0,
    }
    client = SharedEvidenceProviderClient(spec, 0)
    frames = [np.full((5, 7, 3), i, np.uint8) for i in range(3)]
    expected = [_prediction(i, height=5, width=7) for i in range(3)]
    seen = {}

    def respond() -> None:
        request = request_queue.get(timeout=1.0)
        seen.update(request)
        input_shm = shared_memory.SharedMemory(name=request["input_shm"])
        output_shm = shared_memory.SharedMemory(name=request["output_shm"])
        try:
            transported = np.ndarray(tuple(request["input_shape"]), np.uint8, buffer=input_shm.buf)
            np.testing.assert_array_equal(transported, np.stack(frames))
            packed = _write_packed_predictions(expected, output_shm.buf)
        finally:
            input_shm.close()
            output_shm.close()
        response_queue.put(
            {
                "status": "ok",
                "request_id": request["request_id"],
                "predictions": packed,
                "detections": [[], [], []],
                "timings_ms": {
                    "detect": 1.0,
                    "team": 2.0,
                    "seg": 3.0,
                    "queue_wait": 0.5,
                    "pack": 0.25,
                    "actor_service": 6.5,
                },
                "metadata": {"contract": EVIDENCE_PROVIDER_CONTRACT},
            }
        )

    thread = threading.Thread(target=respond)
    thread.start()
    try:
        result = client.infer(frames, classify_teams=False, single_frame=False)
    finally:
        thread.join(timeout=1.0)
        client.close()

    assert seen["input_shape"] == (3, 5, 7, 3)
    assert isinstance(seen["queued_at_ns"], int)
    assert seen["single_frame"] is False
    assert client.metadata()["mask_cleanup_workers"] == SHARED_MASK_CLEAN_WORKERS
    assert len(result.predictions) == 3
    assert result.timings_ms["actor_service"] == 6.5
    assert result.timings_ms["queue_wait"] == 0.5
    assert result.timings_ms["unpack"] >= 0.0
    assert result.timings_ms["roundtrip"] > 0.0
    assert result.timings_ms["transport"] >= 0.0
    for want, got in zip(expected, result.predictions):
        for name in want["feature_names"]:
            np.testing.assert_array_equal(got["masks"][name], want["masks"][name])


def test_shared_pool_pins_workers_round_robin_and_records_actor_identity() -> None:
    specs = []
    for actor_index in range(2):
        specs.append(
            {
                "config": _config(),
                "request_queue": queue.Queue(),
                "response_queues": [queue.Queue(), queue.Queue()],
                "slot_counter": SimpleNamespace(value=0),
                "slot_lock": threading.Lock(),
                "timeout_sec": 1.0,
                "actor_index": actor_index,
                "actor_count": 2,
            }
        )
    actor_counter = SimpleNamespace(value=0)
    actor_lock = threading.Lock()

    clients = [
        claim_shared_evidence_pool_client(specs, actor_counter, actor_lock)
        for _ in range(4)
    ]
    try:
        assert [client.metadata()["actor_index"] for client in clients] == [0, 1, 0, 1]
        assert all(client.metadata()["actor_count"] == 2 for client in clients)
    finally:
        for client in clients:
            client.close()


def test_shared_client_actor_death_is_a_bounded_error() -> None:
    spec = {
        "config": _config(),
        "request_queue": queue.Queue(maxsize=1),
        "response_queues": [queue.Queue(maxsize=1)],
        "timeout_sec": 0.03,
    }
    client = SharedEvidenceProviderClient(spec, 0)
    try:
        with pytest.raises(EvidenceProviderError, match="did not answer"):
            client.infer([np.zeros((4, 4, 3), np.uint8)], classify_teams=False)
    finally:
        client.close()


def test_shared_client_queue_backpressure_is_a_bounded_error() -> None:
    requests: queue.Queue = queue.Queue(maxsize=1)
    requests.put({"occupied": True})
    spec = {
        "config": _config(),
        "request_queue": requests,
        "response_queues": [queue.Queue(maxsize=1)],
        "timeout_sec": 0.03,
    }
    client = SharedEvidenceProviderClient(spec, 0)
    try:
        with pytest.raises(EvidenceProviderError, match="remained full"):
            client.infer([np.zeros((4, 4, 3), np.uint8)], classify_teams=False)
    finally:
        client.close()


def test_actor_drops_reply_for_abandoned_full_slot(monkeypatch: pytest.MonkeyPatch) -> None:
    replies: queue.Queue = queue.Queue(maxsize=1)
    replies.put({"old": True})
    monkeypatch.setattr(evidence_provider, "_RESPONSE_PUT_TIMEOUT_SEC", 0.01)

    assert _put_actor_response(replies, {"new": True}) is False
    assert replies.get_nowait() == {"old": True}
