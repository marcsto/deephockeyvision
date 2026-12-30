"""The camera-solve worker: pipeline state, per-frame records, and the clip/segment worker loop.

Moved verbatim from ``deephockeyvision.rink.batch_process`` on 2026-11-25
so the public runtime does not import that module, which re-exports these names.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import os
import json
import queue
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
import cv2
import numpy as np
from deephockeyvision.alignment.temporal import config as t_config
from deephockeyvision.rink.evidence_provider import (
    EVIDENCE_PROVIDER_CONTRACT,
    LOCAL_EVIDENCE_TOPOLOGY,
    SHARED_EVIDENCE_TOPOLOGY,
    EvidenceProviderConfig,
    SharedEvidenceServer,
    claim_shared_evidence_client,
    claim_shared_evidence_pool_client,
    evidence_config_fingerprint,
    resolve_camera_player_type_selection,
)
from deephockeyvision.rink.rink_pipeline import RinkCameraPipeline


# One worker-global pipeline (loaded once per process, reused across clips).
_PIPELINE: RinkCameraPipeline | None = None


_WORKER_CFG: dict[str, Any] = {}


def _init_worker(cfg: dict[str, Any]) -> None:
    """Pool initializer: single-thread the math libs and build the pipeline once."""
    try:
        cv2.setNumThreads(1)
    except Exception:  # noqa: BLE001
        pass
    try:
        import torch

        torch.set_num_threads(1)
    except Exception:  # noqa: BLE001
        pass
    global _PIPELINE, _WORKER_CFG
    _WORKER_CFG = cfg
    evidence_provider = None
    if cfg.get("evidence_client_specs"):
        evidence_provider = claim_shared_evidence_pool_client(
            cfg["evidence_client_specs"],
            cfg["evidence_actor_counter"],
            cfg["evidence_actor_lock"],
        )
    elif cfg.get("evidence_client_spec") is not None:
        evidence_provider = claim_shared_evidence_client(cfg["evidence_client_spec"])
    _PIPELINE = RinkCameraPipeline(
        cfg["model_path"],
        device=cfg["device"],
        season_start=cfg["season_start"],
        base_directory=cfg["base_directory"],
        yolo_model=cfg["yolo_model"],
        team_classify=cfg["team_classify"],
        team_model_path=cfg["team_model_path"],
        team_backend=cfg["team_backend"],
        xy_model_path=cfg.get("xy_model_path"),
        evidence_provider=evidence_provider,
    )


# Fast two-phase XY enrichment switch (promoted 2026-12-12, Tier A auto-promote;
# HOCKEYVISION_FAST_ENRICH_XY=0 rolls back to sequential per-clip capture/prep).
DEFAULT_FAST_ENRICH_XY = True
_FAST_ENRICH_XY_ENV = "HOCKEYVISION_FAST_ENRICH_XY"


def fast_enrich_xy_enabled(explicit: bool | None = None) -> bool:
    if explicit is not None:
        return bool(explicit)
    raw = os.environ.get(_FAST_ENRICH_XY_ENV)
    if raw is not None and raw.strip() != "":
        return raw.strip().lower() not in ("0", "false", "no", "off")
    return bool(DEFAULT_FAST_ENRICH_XY)


def _open_enrich_capture(video_path: str, *, fast: bool) -> cv2.VideoCapture:
    if fast and hasattr(cv2, "CAP_FFMPEG") and hasattr(cv2, "CAP_PROP_N_THREADS"):
        n_threads = min(8, max(2, os.cpu_count() or 4))
        try:
            cap = cv2.VideoCapture(video_path, cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, n_threads])
            if cap.isOpened():
                return cap
            cap.release()
        except Exception:  # noqa: BLE001
            pass
    return cv2.VideoCapture(video_path)


def _enrich_xy_only(
    args,
    clips: list[str],
    out_dir: Path,
    *,
    fast: bool | None = None,
) -> int:
    """Re-run ONLY the XY enrichment over existing payloads.

    The camera solve, YOLO boxes, and team fields are reused byte-for-byte —
    this exists so an xy-model change never forces a re-solve. Per clip: decode the
    video, run the refiner over the stored player boxes, re-project
    ``x_in/y_in`` from the model point through the stored per-frame camera
    (exactly the pipeline's project stage), and re-stamp provenance — the
    combined stamp is rebuilt from the ARTIFACT's recorded solve/players
    references plus the new xy reference, so unchanged components keep their
    original hashes.
    """
    import numpy as np

    from deephockeyvision.playerxy.infer import XyPointRefiner
    from deephockeyvision.rink.projection import image_to_rink
    from deephockeyvision.rink.provenance import (
        CAMERA_PLAYERS_COMPONENT_CONTRACT,
        CAMERA_SOLVE_COMPONENT_CONTRACT,
        CAMERA_XY_COMPONENT_CONTRACT,
        file_reference,
        stamp,
    )
    from deephockeyvision.rink.rink_pipeline import ON_RINK_MARGIN_IN
    from deephockeyvision.tracking.camera_geometry import CameraParams

    if not args.xy_model:
        raise SystemExit("--enrich-xy-only requires --xy-model")
    use_fast = fast_enrich_xy_enabled(fast)
    refiner = XyPointRefiner(args.xy_model, device=args.device)
    xy_ref = file_reference(args.xy_model)
    length_in = float(t_config.RINK_LENGTH_INCHES)
    width_in = float(t_config.RINK_WIDTH_INCHES)
    t0 = time.time()
    counts = {"ok": 0, "skip": 0, "error": 0}
    shared_cap_path: str | None = None
    shared_cap: cv2.VideoCapture | None = None
    prep_pool = (
        ThreadPoolExecutor(max_workers=min(4, max(2, (os.cpu_count() or 4) // 2)), thread_name_prefix="xy-prep")
        if use_fast
        else None
    )

    def _acquire_cap(video_path: str) -> cv2.VideoCapture:
        nonlocal shared_cap_path, shared_cap
        if not use_fast:
            return cv2.VideoCapture(video_path)
        if shared_cap is not None and shared_cap_path == video_path and shared_cap.isOpened():
            return shared_cap
        if shared_cap is not None:
            shared_cap.release()
        shared_cap = _open_enrich_capture(video_path, fast=True)
        shared_cap_path = video_path
        return shared_cap

    try:
        for done, clip_id in enumerate(clips, 1):
            path = out_dir / f"{clip_id}.json"
            if not path.exists():
                print(f"[enrich] {clip_id} skip: no payload", flush=True)
                counts["skip"] += 1
                continue
            payload = json.loads(path.read_text(encoding="utf-8"))
            old = payload.get("camera_provenance")
            if not isinstance(old, dict) or not old.get("fingerprint"):
                print(f"[enrich] {clip_id} ERROR: payload has no provenance stamp — full rebuild required", flush=True)
                counts["error"] += 1
                continue
            cap = _acquire_cap(payload["video_path"])
            if not cap.isOpened():
                print(f"[enrich] {clip_id} ERROR: cannot open video", flush=True)
                counts["error"] += 1
                if not use_fast:
                    cap.release()
                continue
            width, height = (int(v) for v in payload["frame_size"])
            needed = {int(f["frame_index"]): f for f in payload["frames"] if f.get("camera") and f.get("players")}
            n_players = 0
            order = sorted(needed)
            pos = 0
            index = order[0] if order else 0
            base_batch = max(1, int(getattr(args, "chunk_frames", 8) or 8))
            frame_batch = max(24, base_batch) if use_fast else base_batch
            pending: list[tuple[list[dict], np.ndarray, list[dict[str, Any]], dict]] = []
            all_images: list[np.ndarray] = []
            all_scalars: list[np.ndarray] = []
            all_dets: list[dict] = []

            def _apply_projected(
                batch_pending: list[tuple[list[dict], np.ndarray, list[dict[str, Any]], dict]],
                batch_images: list[np.ndarray],
                batch_scalars: list[np.ndarray],
                batch_dets: list[dict],
            ) -> None:
                nonlocal n_players
                if not batch_pending:
                    return
                if batch_dets:
                    # XyPointRefiner.infer_prepared automatically applies fixed-size
                    # CUDA padding when DEFAULT_FIXED_PAD_BATCH / HOCKEYVISION_XY_FIXED_BATCH
                    # is enabled, keeping mock/fake refiner signatures compatible.
                    refiner.infer_prepared(batch_images, batch_scalars, batch_dets)
                for players, h_img_to_rink, restore_inputs, frame_record in batch_pending:
                    for det in players:
                        if "u_model" in det:
                            # Match _player_record's fused-path precision exactly.
                            det["xy_source"] = "model"
                            point_u = float(det["u_model"])
                            point_v = float(det["v_model"])
                            det["u_model"] = round(float(det["u_model"]), 1)
                            det["v_model"] = round(float(det["v_model"]), 1)
                            det["sigma_px"] = [round(float(s), 1) for s in det["sigma_px"]]
                        else:
                            det.pop("xy_source", None)
                            point_u = det["u"]
                            point_v = det["v"]
                        x_in, y_in = image_to_rink(h_img_to_rink, point_u, point_v)
                        det["x_in"] = round(float(x_in), 1)
                        det["y_in"] = round(float(y_in), 1)
                        det["on_rink"] = bool(
                            -ON_RINK_MARGIN_IN <= x_in <= length_in + ON_RINK_MARGIN_IN
                            and -ON_RINK_MARGIN_IN <= y_in <= width_in + ON_RINK_MARGIN_IN
                        )
                    for det, original in zip(players, restore_inputs):
                        det["bbox"] = original["bbox"]
                        det["u"] = original["u"]
                        det["v"] = original["v"]
                    frame_record.pop("_xy_input", None)
                    n_players += len(players)

            def _flush_xy() -> None:
                _apply_projected(pending, all_images, all_scalars, all_dets)
                pending.clear()
                all_images.clear()
                all_scalars.clear()
                all_dets.clear()

            def _prepare_frame(target: int, frame_bgr: np.ndarray):
                if frame_bgr.shape[1] != width or frame_bgr.shape[0] != height:
                    frame_bgr = cv2.resize(
                        frame_bgr, (width, height), interpolation=cv2.INTER_AREA
                    )
                record = needed[target]
                xy_input = record.get("_xy_input") or {}
                raw_players = xy_input.get("players")
                if xy_input.get("homography_rink_to_image") is not None:
                    h_rink_to_image = np.asarray(
                        xy_input["homography_rink_to_image"], dtype=float
                    )
                    h_img_to_rink = np.asarray(
                        xy_input["homography_image_to_rink"], dtype=float
                    )
                else:
                    cam = CameraParams.from_record(xy_input.get("camera") or record["camera"])
                    h_rink_to_image = cam.rink_to_image(width, height)
                    h_img_to_rink = np.linalg.inv(h_rink_to_image)
                players = record["players"]
                if raw_players is not None and len(raw_players) != len(players):
                    raise RuntimeError(
                        f"{clip_id} frame {target}: temporary XY inputs do not align with players"
                    )
                restore_inputs = [
                    {"bbox": det["bbox"], "u": det["u"], "v": det["v"]}
                    for det in players
                ]
                if raw_players is not None:
                    for det, raw in zip(players, raw_players):
                        det["bbox"] = [float(v) for v in raw["bbox"]]
                        det["u"] = float(raw["u"])
                        det["v"] = float(raw["v"])
                for det in players:
                    for field in ("u_model", "v_model", "sigma_px", "xy_source"):
                        det.pop(field, None)
                prepared = refiner.prepare(frame_bgr, players, h_rink_to_image, h_img_to_rink)
                return prepared, (players, h_img_to_rink, restore_inputs, record)

            try:
                if use_fast and prep_pool is not None and order:
                    batch_q: queue.Queue = queue.Queue(maxsize=3)
                    stop_ev = threading.Event()

                    def _put_q(item) -> bool:
                        while not stop_ev.is_set():
                            try:
                                batch_q.put(item, timeout=0.25)
                                return True
                            except queue.Full:
                                continue
                        return False

                    def _decode_and_prep() -> None:
                        local_pos = 0
                        local_idx = order[0]
                        futs = []

                        def _emit_futs() -> bool:
                            if not futs:
                                return True
                            b_pend = []
                            b_imgs: list[np.ndarray] = []
                            b_scals: list[np.ndarray] = []
                            b_dets: list[dict] = []
                            for fut in futs:
                                prep_res, pend_entry = fut.result()
                                if prep_res is not None:
                                    imgs, scals, elig = prep_res
                                    b_imgs.extend(imgs)
                                    b_scals.extend(scals)
                                    b_dets.extend(elig)
                                b_pend.append(pend_entry)
                            futs.clear()
                            return _put_q(("batch", b_pend, b_imgs, b_scals, b_dets))

                        try:
                            cap.set(cv2.CAP_PROP_POS_FRAMES, order[0])
                            while local_pos < len(order) and not stop_ev.is_set():
                                target = order[local_pos]
                                if local_idx < target:
                                    gap = target - local_idx
                                    if gap <= 32:
                                        advanced = True
                                        for _ in range(gap):
                                            if not cap.grab():
                                                advanced = False
                                                break
                                        if not advanced:
                                            break
                                    else:
                                        cap.set(cv2.CAP_PROP_POS_FRAMES, target)
                                    local_idx = target
                                elif local_idx > target:
                                    cap.set(cv2.CAP_PROP_POS_FRAMES, target)
                                    local_idx = target
                                ok, frame_bgr = cap.read()
                                if not ok:
                                    break
                                futs.append(prep_pool.submit(_prepare_frame, target, frame_bgr))
                                local_idx = target + 1
                                local_pos += 1
                                if len(futs) >= frame_batch:
                                    if not _emit_futs():
                                        return
                            if not stop_ev.is_set():
                                _emit_futs()
                                _put_q(("done", local_pos, local_idx))
                        except BaseException as exc:  # noqa: BLE001
                            _put_q(("error", exc))

                    prod_thread = threading.Thread(
                        target=_decode_and_prep, name=f"xy-decode-{clip_id}", daemon=True
                    )
                    prod_thread.start()
                    try:
                        while True:
                            msg = batch_q.get()
                            kind = msg[0]
                            if kind == "error":
                                raise msg[1]
                            if kind == "done":
                                pos, index = int(msg[1]), int(msg[2])
                                break
                            _apply_projected(msg[1], msg[2], msg[3], msg[4])
                    finally:
                        stop_ev.set()
                        prod_thread.join(timeout=10.0)
                else:
                    if order:
                        # Goal/full-game windows can begin thousands of frames in.  A
                        # direct seek avoids grab()-decoding from frame zero.
                        cap.set(cv2.CAP_PROP_POS_FRAMES, order[0])
                    while pos < len(order):
                        target = order[pos]
                        if index < target:
                            gap = target - index
                            if gap <= 32:
                                advanced = True
                                for _ in range(gap):
                                    if not cap.grab():
                                        advanced = False
                                        break
                                if not advanced:
                                    break
                            else:
                                cap.set(cv2.CAP_PROP_POS_FRAMES, target)
                            index = target
                        elif index > target:
                            cap.set(cv2.CAP_PROP_POS_FRAMES, target)
                            index = target
                        ok, frame_bgr = cap.read()
                        if not ok:
                            break
                        prepared, pend_entry = _prepare_frame(target, frame_bgr)
                        if prepared is not None:
                            images, scalars, eligible = prepared
                            all_images.extend(images)
                            all_scalars.extend(scalars)
                            all_dets.extend(eligible)
                        pending.append(pend_entry)
                        if len(pending) >= frame_batch:
                            _flush_xy()
                        index = target + 1
                        pos += 1
                    _flush_xy()
            finally:
                if not use_fast:
                    cap.release()

            if pos < len(order):
                # The decode ended before every required frame was refined: writing
                # (and re-stamping) a partially enriched payload would mark it
                # current forever — the fingerprint-checked resume would skip it.
                print(
                    f"[enrich] {clip_id} ERROR: video ended at frame {index} with "
                    f"{len(order) - pos} required frame(s) unrefined — payload left untouched",
                    flush=True,
                )
                counts["error"] += 1
                continue

            # Frames without any retained player detections never enter `needed`,
            # but their pre-XY records still carry the temporary exact camera
            # matrices.  A final-stamped artifact must contain none of that
            # transient handoff state.
            for frame_record in payload.get("frames", []):
                frame_record.pop("_xy_input", None)

            # Re-stamp: combined = the artifact's own recorded refs + the new xy.
            unsigned = dict(old)
            unsigned.pop("fingerprint", None)
            settings = dict(unsigned.get("settings") or {})
            settings["xy_model"] = xy_ref
            unsigned["settings"] = settings
            payload["camera_provenance"] = stamp(unsigned)
            comps = payload.get("camera_provenance_components")
            if not isinstance(comps, dict):
                comps = {
                    "solve": stamp(
                        {
                            "contract": CAMERA_SOLVE_COMPONENT_CONTRACT,
                            "feature_seg": unsigned.get("feature_seg"),
                            "settings": {
                                k: settings.get(k)
                                for k in (
                                    "stride", "bundle_frames", "window_mode", "max_frames",
                                    "arena_centers_enabled", "evidence",
                                )
                            },
                        }
                    ),
                    "players": stamp(
                        {
                            "contract": CAMERA_PLAYERS_COMPONENT_CONTRACT,
                            "yolo_model": settings.get("yolo_model"),
                            "team_classify": settings.get("team_classify"),
                            "team_model": settings.get("team_model"),
                            "evidence": settings.get("evidence"),
                        }
                    ),
                }
            comps["xy"] = stamp({"contract": CAMERA_XY_COMPONENT_CONTRACT, "xy_model": xy_ref})
            payload["camera_provenance_components"] = comps
            payload["xy_model"] = str(args.xy_model)
            _atomic_write_json(path, payload)
            counts["ok"] += 1
            print(
                f"[enrich] {done}/{len(clips)} {clip_id} OK {len(needed)}f/{n_players} players ({time.time() - t0:.0f}s)",
                flush=True,
            )
    finally:
        if shared_cap is not None:
            shared_cap.release()
        if prep_pool is not None:
            prep_pool.shutdown(wait=True)
    print(f"[enrich] done: {counts}", flush=True)
    return 0 if counts["error"] == 0 else 1


def _existing_payload_mismatch(
    out: Path,
    window,
    *,
    expected_fingerprint: str | None = None,
    acceptable_fingerprints: set[str] | None = None,
) -> str | None:
    """Why an existing payload is NOT this run's artifact (None = safe to skip).

    Checks a valid provenance stamp, an identical combined fingerprint, and the
    same per-clip solve window (the fingerprint records only the window MODE).
    """
    from deephockeyvision.rink.provenance import is_valid_stamp

    try:
        existing = json.loads(out.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return "unreadable payload"
    stamp = existing.get("camera_provenance")
    if not is_valid_stamp(stamp):
        return "no valid provenance"
    # The parent can preflight a resume before any worker has been initialized.
    expected = expected_fingerprint or str(_WORKER_CFG["camera_provenance"]["fingerprint"])
    accepted = {expected}
    if acceptable_fingerprints:
        accepted.update(str(value) for value in acceptable_fingerprints)
    if stamp.get("fingerprint") not in accepted:
        return "stale fingerprint"
    stored_win = existing.get("solve_window_sec")
    if (stored_win is None) != (window is None):
        return "different solve window"
    if window is not None:
        try:
            same = all(abs(float(a) - float(b)) < 1e-3 for a, b in zip(stored_win, window)) and len(stored_win) == 2
        except (TypeError, ValueError):
            same = False
        if not same:
            return "different solve window"
    return None


def _atomic_write_json(path: Path, obj: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(obj, fh)
    os.replace(tmp, path)


def _player_record(p: dict) -> dict:
    """Compact per-player output: rink XY + team + the footpoint it came from."""
    x1, y1, x2, y2 = p["bbox"]
    record = {
        "x_in": round(float(p["x_in"]), 1),
        "y_in": round(float(p["y_in"]), 1),
        "team": p.get("team") or "unknown",
        "team_conf": round(float(p["team_conf"]), 3) if p.get("team_conf") is not None else None,
        "conf": round(float(p["conf"]), 3) if p.get("conf") is not None else None,
        "on_rink": bool(p["on_rink"]),
        "u": round(float(p["u"]), 1),
        "v": round(float(p["v"]), 1),
        "bbox": [round(float(x1), 1), round(float(y1), 1), round(float(x2), 1), round(float(y2), 1)],
    }
    if p.get("xy_source") == "model":
        record["xy_source"] = "model"
        record["u_model"] = round(float(p["u_model"]), 1)
        record["v_model"] = round(float(p["v_model"]), 1)
        record["sigma_px"] = [round(float(s), 1) for s in p["sigma_px"]]
    return record


def _frame_record(index: int, video_time: float, result, *, preserve_xy_inputs: bool = False) -> dict:
    sol = result.solution
    chamfer = sol.median_residual_px
    prior_dev = sol.prior_deviation_px
    record = {
        "frame_index": index,
        "video_time_sec": round(video_time, 4),
        "passed_gate": bool(result.passed_gate),
        "num_features": int(result.num_features),
        "solve_mode": result.timings.solve_mode,
        "camera": {
            "fov_deg": round(sol.fov_deg, 3),
            "roll_deg": round(sol.roll_deg, 3),
            "center_inches": [round(float(c), 1) for c in sol.center_inches],
            "target_xy_inches": [round(float(t), 1) for t in sol.target_xy_inches],
            "chamfer_median_px": round(chamfer, 3) if chamfer == chamfer else None,
            "prior_deviation_px": round(prior_dev, 2) if prior_dev == prior_dev else None,
        },
        "players": [_player_record(p) for p in result.players],
    }
    if preserve_xy_inputs:
        # The two-phase PlayerXY path must see the exact same unrounded camera,
        # bbox and footpoint values as fused process_chunk.  This temporary
        # block exists only under the truthful pre-XY provenance stamp and is
        # removed before the final production stamp is written.
        record["_xy_input"] = {
            "homography_rink_to_image": np.asarray(
                sol.homography_rink_to_image, dtype=float
            ).tolist(),
            "homography_image_to_rink": np.asarray(
                sol.homography_image_to_rink, dtype=float
            ).tolist(),
            "camera": {
                "fov_deg": float(sol.fov_deg),
                "roll_deg": float(sol.roll_deg),
                "center_inches": [float(c) for c in sol.center_inches],
                "target_xy_inches": [float(t) for t in sol.target_xy_inches],
            },
            "players": [
                {
                    "bbox": [float(v) for v in p["bbox"]],
                    "u": float(p["u"]),
                    "v": float(p["v"]),
                }
                for p in result.players
            ],
        }
    return record


def _sample_frame_indices(lo: int, hi: int, n: int) -> list[int]:
    """Evenly spread ``n`` indices over [lo, hi] — pan/zoom diversity constrains the centre."""
    if hi <= lo or n <= 0:
        return []
    import numpy as _np

    return sorted({int(i) for i in _np.linspace(lo, hi, min(n, hi - lo + 1))})


_FRAME_TIMING_FIELDS = (
    "detect_ms",
    "team_ms",
    "seg_ms",
    "evidence_ms",
    "actor_service_ms",
    "queue_wait_ms",
    "transport_ms",
    "build_ms",
    "solve_ms",
    "warm_solve_ms",
    "retry_solve_ms",
    "cold_solve_ms",
    "solve_overhead_ms",
    "xy_ms",
    "project_ms",
    "total_ms",
)


def _process_clip(job: tuple) -> dict:
    """Run the pipeline over one clip's frames (sequential or chunked, warm-started)."""
    (clip_id, video_path, out_path, stride, max_frames, overwrite, window,
     center_init, bundle_frames, window_mode, chunk_frames) = job
    task_started = time.perf_counter()
    out = Path(out_path)
    cached_boxes = None
    if _WORKER_CFG.get("detections_dir"):
        from deephockeyvision.detection.shared_cache import read_cache, rows_for
        cached_boxes = read_cache(Path(_WORKER_CFG["detections_dir"]) / f"{clip_id}.json", video_path, _WORKER_CFG["yolo_model"])
    regen_reason = None
    if out.exists() and not overwrite:
        # Resume-skip ONLY when the existing artifact is the same generation:
        # a dir must never silently mix solver generations (e.g. sequential
        # payloads from before a --chunk-frames/model change alongside new
        # ones) — consumers pin the fingerprint and the game-level smoothing
        # locks clips of a game together. The fingerprint deliberately records
        # only the window MODE, so the per-clip window itself must match too
        # (a changed --window-file entry is a different artifact).
        regen_reason = _existing_payload_mismatch(out, window)
        if cached_boxes is not None and json.loads(out.read_text(encoding="utf-8")).get("person_detection_cache_fingerprint") != cached_boxes["fingerprint"]:
            regen_reason = "shared detections changed"
        if regen_reason is None:
            return {"clip_id": clip_id, "status": "skip", "reason": "exists"}
    assert _PIPELINE is not None
    pipe = _PIPELINE
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return {"clip_id": clip_id, "status": "error", "reason": "cannot open video"}
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0) or 30.0
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    # -- clip-level shared-centre calibration -------------------------------
    # The mount is fixed, but a single-frame solve barely observes position, so without
    # this every frame re-solves the centre and can settle into a wrong-but-low-chamfer
    # alias. Bundle a spread of this clip's frames once, then the per-frame solves only
    # have to fit pan/tilt/zoom. ``center_init`` is the per-arena/season centre.
    prev_center = pipe.center_inches
    prev_viewport = pipe.viewport
    clip_viewport: tuple[int, int, int, int] | None = None
    if _WORKER_CFG.get("viewport_normalize"):
        from deephockeyvision.tracking.viewport_crop import detect_active_viewport

        vp_lo = int((window[0] * fps) if window else 0)
        vp_hi = int(min((window[1] * fps) if window else frame_count, frame_count or 0)) - 1
        vp_fis = _sample_frame_indices(vp_lo, max(vp_lo, vp_hi), 16) if vp_hi > vp_lo else None
        clip_viewport = detect_active_viewport(cap, vp_fis)
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    pipe.viewport = clip_viewport
    clip_center = tuple(center_init) if center_init else prev_center
    bundle_status = "arena_prior" if center_init else "global_canonical"
    bundle_timing: dict[str, float] = {
        name: 0.0
        for name in (
            "worker_wall", "decode_and_other", "total", "detect", "team", "seg",
            "roundtrip", "actor_service", "queue_wait", "transport", "build", "solve",
        )
    }
    if bundle_frames and bundle_frames > 0:
        from deephockeyvision.rink.rink_pipeline import robust_game_center_enabled

        bundle_started = time.perf_counter()
        use_robust_bundle = robust_game_center_enabled()
        lo = int((window[0] * fps) if window else 0)
        hi = int(min((window[1] * fps) if window else frame_count, frame_count or 0)) - 1
        if use_robust_bundle and (hi - lo) >= 60:
            trim = max(1, int(0.08 * (hi - lo)))
            sample_indices = _sample_frame_indices(lo + trim, max(lo + trim, hi - trim), bundle_frames)
        else:
            sample_indices = _sample_frame_indices(lo, max(lo, hi), bundle_frames)
        samples = []
        sample_dets: list[list[dict]] | None = [] if (use_robust_bundle and cached_boxes is not None) else None
        cached_frame_set: set[int] | None = None
        if sample_dets is not None and cached_boxes is not None:
            cached_frame_set = {
                int(r["frame_index"])
                for r in (cached_boxes.get("frames") or ())
                if r.get("frame_index") is not None
            }
        for idx in sample_indices:
            read_idx = idx
            if cached_frame_set and read_idx not in cached_frame_set:
                for delta in (1, -1, 2, -2):
                    if (idx + delta) in cached_frame_set:
                        read_idx = idx + delta
                        break
            cap.set(cv2.CAP_PROP_POS_FRAMES, read_idx)
            ok, img = cap.read()
            if ok:
                samples.append(img)
                if sample_dets is not None and cached_boxes is not None:
                    try:
                        row = rows_for(cached_boxes, [read_idx], width=img.shape[1], height=img.shape[0])[0]
                        sample_dets.append(list(row.get("detections") or []))
                    except Exception:  # noqa: BLE001
                        sample_dets.append([])
        if len(samples) >= 2:
            if use_robust_bundle:
                solved = pipe.solve_shared_center(
                    samples,
                    center_init=clip_center,
                    timings_ms=bundle_timing,
                    detections_per_frame=sample_dets,
                    center_is_prior=bool(center_init),
                    robust=True,
                )
            else:
                solved = pipe.solve_shared_center(
                    samples,
                    center_init=clip_center,
                    timings_ms=bundle_timing,
                    robust=False,
                )
        else:
            solved = None
        if solved is not None:
            clip_center = solved
            bundle_status = "clip_bundle"
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        bundle_timing["worker_wall"] = (time.perf_counter() - bundle_started) * 1000.0
        bundle_timing["decode_and_other"] = max(
            0.0, bundle_timing["worker_wall"] - bundle_timing.get("total", 0.0)
        )
    pipe.center_inches = clip_center

    t0 = time.perf_counter()
    frames_out: list[dict] = []
    frame_size: list[int] | None = None
    prev_solution = None
    prev_prev_solution = None  # velocity source for the chunk extrapolation
    solve_ms_sum = 0.0
    timing_sums_ms = {name.removesuffix("_ms"): 0.0 for name in _FRAME_TIMING_FIELDS}
    gate_pass = 0
    processed = 0
    index = 0
    chunk_buf: list[tuple[int, Any]] = []
    def boxes_for(items):
        if cached_boxes is None:
            return None
        return [r["detections"] for r in rows_for(cached_boxes, [i for i, _ in items],
                width=items[0][1].shape[1], height=items[0][1].shape[0])]


    def _emit(idx: int, result) -> None:
        nonlocal frame_size, solve_ms_sum, gate_pass, processed
        if frame_size is None:
            frame_size = [int(result.width), int(result.height)]
        frames_out.append(
            _frame_record(
                idx,
                idx / fps,
                result,
                preserve_xy_inputs=bool(_WORKER_CFG.get("two_phase_xy")),
            )
        )
        solve_ms_sum += result.timings.solve_ms
        timing_dict = result.timings.to_dict()
        for field in _FRAME_TIMING_FIELDS:
            timing_sums_ms[field.removesuffix("_ms")] += float(timing_dict.get(field, 0.0))
        gate_pass += int(result.passed_gate)
        processed += 1

    def _flush_chunk() -> None:
        nonlocal prev_solution, prev_prev_solution
        if not chunk_buf:
            return
        results = pipe.process_chunk(
            [f for _, f in chunk_buf], warm_from=prev_solution, warm_from_prev=prev_prev_solution,
            **({"detections_per_frame": boxes_for(chunk_buf)} if cached_boxes is not None else {})
        )
        for (idx, _f), result in zip(chunk_buf, results):
            _emit(idx, result)
            # A cold solve marks a shot boundary: never extrapolate velocity across it.
            if "cold" in result.timings.solve_mode:
                prev_prev_solution = None
            else:
                prev_prev_solution = prev_solution
            prev_solution = result.solution
        chunk_buf.clear()

    try:
        while True:
            if frame_count and index >= frame_count:
                break
            if max_frames is not None and processed + len(chunk_buf) >= max_frames:
                break
            if window is not None and index / fps > window[1]:
                break  # past the solve window
            skip_before_window = window is not None and index / fps < window[0]
            if skip_before_window or index % stride != 0:
                if not cap.grab():  # skip cheaply, no decode
                    break
                index += 1
                continue
            ok, frame = cap.read()
            if not ok:
                break
            if chunk_frames > 1:
                chunk_buf.append((index, frame))
                if len(chunk_buf) >= chunk_frames:
                    _flush_chunk()
            else:
                # Sequential video -> warm-start from the previous solved frame; the
                # pipeline auto-falls back to a cold solve on a poor warm fit (scene cut).
                result = pipe.process(frame, warm_from=prev_solution,
                    **({"detections": boxes_for([(index, frame)])[0]} if cached_boxes is not None else {}))
                prev_solution = result.solution
                _emit(index, result)
            index += 1
        _flush_chunk()
    finally:
        cap.release()
        pipe.center_inches = prev_center   # worker pipelines are reused across clips
        pipe.viewport = prev_viewport

    pipeline_wall_ms = (time.perf_counter() - t0) * 1000.0
    clip_timing = {
        "contract": "rink_clip_timing_v1",
        "bundle": {name: round(float(value), 3) for name, value in bundle_timing.items()},
        "main": {
            **{name: round(float(value), 3) for name, value in timing_sums_ms.items()},
            "pipeline_wall": round(pipeline_wall_ms, 3),
        },
    }
    evidence_metadata = pipe.evidence_provider.metadata()
    payload = {
        "clip_id": clip_id,
        "camera_center_inches": [round(float(c), 1) for c in clip_center],
        "camera_center_source": bundle_status,
        "video_path": video_path,
        "model": pipe.model_path,
        "camera_provenance": _WORKER_CFG.get("output_camera_provenance", _WORKER_CFG["camera_provenance"]),
        # Per-component fingerprints (SIBLING of the combined stamp so the
        # combined fingerprint is bit-identical to pre-component builds):
        # consumers pin the component they actually read, and an xy-only
        # change becomes an in-place enrichment instead of a re-solve.
        "camera_provenance_components": _WORKER_CFG.get(
            "output_camera_provenance_components", _WORKER_CFG["camera_provenance_components"]
        ),
        "evidence_provider": {
            "contract": EVIDENCE_PROVIDER_CONTRACT,
            "topology": pipe.evidence_topology,
            "config_fingerprint": pipe.evidence_config_fingerprint,
            "sub_batch": int(evidence_metadata["sub_batch"]),
            "actor_index": int(evidence_metadata.get("actor_index", 0)),
            "actor_count": int(evidence_metadata.get("actor_count", 1)),
            "team_backend": pipe.team_backend,
        },
        "device": pipe.device,
        "yolo_model": pipe.yolo_model_name,
        "person_detection_cache_fingerprint": cached_boxes["fingerprint"] if cached_boxes else None,
        "team_classify": pipe.team_classify,
        "source_fps": fps,
        "frame_count": frame_count,
        "frame_size": frame_size,
        "stride": stride,
        "chunk_frames": chunk_frames,
        "bundle_frames": bundle_frames,
        "solve_window_sec": list(window) if window is not None else None,
        # How the window above was chosen: live_play | window_file | full_video.
        # Camera metrics from a full_video payload are NOT comparable to windowed
        # ones -- goal clips are mostly replays. Always read this before pooling.
        "window_mode": window_mode,
        "processed_frames": processed,
        "timing_ms": clip_timing,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "frames": frames_out,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    write_started = time.perf_counter()
    _atomic_write_json(out, payload)
    artifact_write_ms = (time.perf_counter() - write_started) * 1000.0
    elapsed = time.perf_counter() - t0
    row_timing = {
        "bundle": dict(bundle_timing),
        "main": {
            **timing_sums_ms,
            "pipeline_wall": pipeline_wall_ms,
            "artifact_write": artifact_write_ms,
            "worker_wall": elapsed * 1000.0,
        },
        "task_wall": (time.perf_counter() - task_started) * 1000.0,
    }
    row = {
        "clip_id": clip_id,
        "status": "ok",
        "processed_frames": processed,
        "gate_pass_frac": round(gate_pass / processed, 3) if processed else None,
        "mean_solve_ms": round(solve_ms_sum / processed, 1) if processed else None,
        "elapsed_sec": round(elapsed, 1),
        "fps": round(processed / elapsed, 2) if elapsed > 0 else None,
        "out_path": str(out),
        "evidence_actor_index": int(evidence_metadata.get("actor_index", 0)),
        "timing_ms": row_timing,
    }
    if regen_reason:
        row["regenerated"] = regen_reason
    return row


def _build_timing_report(
    rows: list[dict],
    *,
    observed_camera_wall_sec: float,
    workers: int,
    evidence_topology: str,
    total_frames: int,
    fixed_serial_timing_ms: dict[str, float] | None = None,
    evidence_actors: int = 1,
) -> dict[str, Any]:
    """Aggregate rebuilt-clip timers without double-counting parallel work.

    Stage totals and queue wait are *worker-seconds*: several workers can accrue
    them at the same time.  Only the shared actor's service total is serialized.
    The critical-path floor is therefore ``max(actor, worker_work/workers,
    largest_indivisible_task)``, not the sum of every timing bucket.
    """
    ok_rows = [row for row in rows if row.get("status") == "ok" and row.get("timing_ms")]
    fixed = fixed_serial_timing_ms or {}

    def total(section: str, name: str) -> float:
        return sum(float(row["timing_ms"].get(section, {}).get(name, 0.0)) for row in ok_rows)

    bundle_wall_ms = total("bundle", "worker_wall") + float(fixed.get("worker_wall", 0.0))
    main_wall_ms = total("main", "worker_wall")
    task_wall_ms = sum(float(row["timing_ms"].get("task_wall", 0.0)) for row in ok_rows)
    artifact_write_ms = total("main", "artifact_write")
    row_evidence_roundtrip_ms = total("bundle", "roundtrip") + total("main", "evidence")
    actor_lane_service_ms: dict[int, float] = {}
    for row in ok_rows:
        actor_index = int(row.get("evidence_actor_index", 0))
        actor_lane_service_ms[actor_index] = actor_lane_service_ms.get(actor_index, 0.0) + sum(
            float(row["timing_ms"].get(section, {}).get("actor_service", 0.0))
            for section in ("bundle", "main")
        )
    row_actor_service_ms = sum(actor_lane_service_ms.values())
    evidence_roundtrip_ms = row_evidence_roundtrip_ms + float(fixed.get("roundtrip", 0.0))
    actor_service_ms = row_actor_service_ms + float(fixed.get("actor_service", 0.0))
    queue_wait_ms = (
        total("bundle", "queue_wait") + total("main", "queue_wait")
        + float(fixed.get("queue_wait", 0.0))
    )
    transport_ms = (
        total("bundle", "transport") + total("main", "transport")
        + float(fixed.get("transport", 0.0))
    )
    fixed_serial_ms = float(fixed.get("worker_wall", 0.0))

    # In shared mode the actor time is one serialized service lane and the
    # remainder is parallel worker work. In local mode model inference itself
    # lives in each worker, so the whole task belongs to the parallel lane.
    if evidence_topology == SHARED_EVIDENCE_TOPOLOGY:
        # Independent actors overlap.  The slowest lane, not their aggregate
        # service, bounds wall time.  Rows carry the actor chosen by their
        # process initializer, so uneven clip lengths remain visible.
        concurrent_actor_ms = max(actor_lane_service_ms.values(), default=0.0)
        parallel_worker_ms = max(0.0, task_wall_ms - row_evidence_roundtrip_ms)
    else:
        concurrent_actor_ms = 0.0
        parallel_worker_ms = task_wall_ms
    worker_floor_ms = parallel_worker_ms / max(1, workers)
    largest_task_ms = max(
        (float(row["timing_ms"].get("task_wall", 0.0)) for row in ok_rows),
        default=0.0,
    )
    concurrent_floor_ms = max(concurrent_actor_ms, worker_floor_ms, largest_task_ms)
    critical_floor_ms = fixed_serial_ms + concurrent_floor_ms
    observed_ms = max(0.0, float(observed_camera_wall_sec) * 1000.0)

    stage_totals_ms = {
        "bundle_wall": bundle_wall_ms,
        "bundle_decode_and_other": total("bundle", "decode_and_other") + float(fixed.get("decode_and_other", 0.0)),
        "bundle_build": total("bundle", "build") + float(fixed.get("build", 0.0)),
        "bundle_solve": total("bundle", "solve") + float(fixed.get("solve", 0.0)),
        "evidence_roundtrip": evidence_roundtrip_ms,
        "evidence_actor_service": actor_service_ms,
        "evidence_queue_wait": queue_wait_ms,
        "evidence_transport": transport_ms,
        "evidence_detect": total("bundle", "detect") + total("main", "detect") + float(fixed.get("detect", 0.0)),
        "evidence_team": total("bundle", "team") + total("main", "team") + float(fixed.get("team", 0.0)),
        "evidence_seg": total("bundle", "seg") + total("main", "seg") + float(fixed.get("seg", 0.0)),
        "frame_build": total("main", "build"),
        "solve_total": total("main", "solve"),
        "solve_warm": total("main", "warm_solve"),
        "solve_retry": total("main", "retry_solve"),
        "solve_cold": total("main", "cold_solve"),
        "solve_overhead": total("main", "solve_overhead"),
        "xy": total("main", "xy"),
        "project": total("main", "project"),
        "artifact_write": artifact_write_ms,
        "main_worker_wall": main_wall_ms,
        "clip_task_worker_wall": task_wall_ms,
    }

    def rounded_seconds(ms: float) -> float:
        return round(ms / 1000.0, 3)

    per_frame = {
        name: round(value / total_frames, 3) if total_frames else None
        for name, value in stage_totals_ms.items()
        if name not in {"clip_task_worker_wall"}
    }
    return {
        "contract": "rink_batch_timing_v2",
        "scope": {
            "rebuilt_clips": len(ok_rows),
            "output_frames": int(total_frames),
            "workers": int(workers),
            "evidence_actors": int(evidence_actors),
            "evidence_topology": evidence_topology,
            "resume_skips_included": False,
            "has_fixed_serial_setup": bool(fixed_serial_ms),
        },
        "critical_path": {
            "observed_camera_wall_sec": round(observed_camera_wall_sec, 3),
            "fixed_serial_setup_sec": rounded_seconds(fixed_serial_ms),
            "serialized_actor_service_sec": rounded_seconds(actor_service_ms),
            "concurrent_actor_service_sec": rounded_seconds(concurrent_actor_ms),
            "actor_lane_service_sec": {
                str(index): rounded_seconds(value)
                for index, value in sorted(actor_lane_service_ms.items())
            },
            "parallel_worker_work_sec": rounded_seconds(parallel_worker_ms),
            "parallel_worker_floor_sec": rounded_seconds(worker_floor_ms),
            "largest_indivisible_worker_task_sec": rounded_seconds(largest_task_ms),
            "idealized_lower_bound_sec": rounded_seconds(critical_floor_ms),
            "observed_minus_lower_bound_sec": rounded_seconds(max(0.0, observed_ms - critical_floor_ms)),
            "floor_bottleneck": (
                "largest_indivisible_clip"
                if largest_task_ms > max(concurrent_actor_ms, worker_floor_ms)
                else (
                    ("shared_evidence_actor_pool" if evidence_actors > 1 else "shared_evidence_actor")
                    if concurrent_actor_ms >= worker_floor_ms
                    else "parallel_workers"
                )
            ),
            "actor_busy_fraction_of_observed": (
                round(actor_service_ms / (observed_ms * max(1, evidence_actors)), 3)
                if observed_ms else None
            ),
        },
        "worker_totals_sec": {name: rounded_seconds(value) for name, value in stage_totals_ms.items()},
        "per_output_frame_ms": per_frame,
        "notes": [
            "Worker totals are summed work and can overlap; do not add them to estimate elapsed time.",
            "Queue wait is summed blocked-worker time, not a serialized critical-path stage.",
            "The lower bound is max(the busiest shared-actor lane, parallel non-evidence work / workers, the largest indivisible clip task).",
            "A fixed parent-side setup stage, when present, is added before the concurrent-stage lower bound.",
            "Only clips rebuilt by this invocation are timed; resume-skipped clips are excluded.",
        ],
    }
